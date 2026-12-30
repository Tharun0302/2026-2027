"""Compare fusion rules on B and score only the selected rule on A."""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import itertools
import json
from pathlib import Path
from shutil import copy2

import numpy as np

from backend.signal_processing import VERSION

from .calibrate import threshold_for_recall
from .contrast import predict as predict_contrast
from .fusion import BASE, REFINED, fusion_score, recurrence
from .predict import load_network
from .train import metrics

PHASE_CANDIDATES = {
    "hybrid": {
        **dict.fromkeys((*BASE, *REFINED[:2]), 1),
        "specialist": 3,
        "contrast": 4,
    },
    "compact": {
        "refined-spectrum": 1,
        "refined-dynamic": 1,
        "specialist": 2,
        "contrast": 2,
    },
    "phase-focused": {
        "refined-spectrum": 1,
        "refined-dynamic": 1,
        "specialist": 4,
        "contrast": 4,
    },
    "neural": {
        **dict.fromkeys((*BASE, *REFINED[:2]), 1),
        "specialist": 3,
        "contrast": 1,
    },
}
MIXED_CANDIDATES = {
    "equal-vote": dict.fromkeys((*BASE, *REFINED, "contrast"), 1),
    "spectral-vote": {**dict.fromkeys((*BASE, *REFINED), 1), "contrast": 2},
}
ADJUSTED_CANDIDATES = {
    "adjusted": MIXED_CANDIDATES["spectral-vote"],
    "adjusted-plus": {**MIXED_CANDIDATES["spectral-vote"], "specialist": 2},
}


def score_clips(dest, data, mask, parts):
    keep = mask[data["ids"]]
    counts = np.bincount(data["ids"][keep], minlength=len(mask))[mask]
    offsets = np.r_[0, counts.cumsum()]
    crops = data["windows"][keep]
    with np.load(dest / "acoustic.npz") as scaler:
        x = np.clip((crops - scaler["mean"]) / scaler["std"], -5, 5)
    outputs = {}
    for name in parts:
        if name == "contrast":
            continue
        m = load_network(dest / (name + ".keras"))
        outputs[name] = m.predict(
            x[:, :, : m.input_shape[-1]], batch_size=128, verbose=0
        ).ravel()
    with np.load(dest / "contrast.npz") as params:
        head = dict(params)
    return [
        (
            {name: p[a:b] for name, p in outputs.items()},
            predict_contrast(crops[a:b], head),
            recurrence(crops[a:b]),
        )
        for a, b in itertools.pairwise(offsets)
    ]


def predict_all(clips, weights, method):
    return np.array([fusion_score(w, c, weights, method,q) for w, c,q in clips])


def choose(y, clips, candidates, target, method):
    runs = {}
    for name, weights in candidates.items():
        pred = predict_all(clips, weights, method)
        threshold = threshold_for_recall(y, pred, target)
        valid = metrics(y, pred, threshold)
        runs[name] = {"validation": valid, "threshold": threshold}
        print(name, valid, threshold, flush=True)

    # Require both good ranking and specificity at the chosen recall.
    def quality(key):
        val = runs[key]["validation"]
        return val["auc"] + 0.5 * val["balanced_accuracy"]

    return max(runs, key=quality), runs


def evaluate(dest, validation_only=False, phase_only=False, mixed=False):
    candidates, target, method = (
        (PHASE_CANDIDATES, 0.82, "logit")
        if phase_only
        else (MIXED_CANDIDATES, 0.89, "mean")
    )
    if not (phase_only or mixed):
        candidates,target,method=ADJUSTED_CANDIDATES,0.90,"adjusted"
    with np.load("data/phase-dev.npz") as cache:
        data = {
            k: cache[k]
            for k in ("ids", "keys", "sites", "splits", "windows", "y", "ok")
        }
    base = json.loads(Path("models/evaluation.json").read_text())
    val = data["splits"] == "val"
    test = data["splits"] == "test"
    if not (
        np.array_equal(val, data["sites"] == "b")
        and np.array_equal(test, data["sites"] == "a")
        and val.sum() == 368
        and test.sum() == 392
        and base["preprocessing"] == VERSION
    ):
        raise ValueError("Expected original source-level split and SQI exclusions")
    for filename in ["acoustic.npz", *(p + ".keras" for p in BASE)]:
        copy2(Path("models") / filename, dest / filename)
    copy2("data/contrast.npz", dest / "contrast.npz")
    clips = score_clips(dest, data, val, PHASE_CANDIDATES["hybrid"])
    selected, runs = choose(data["y"][val], clips, candidates, target, method)
    report = {
        k: base[k]
        for k in ("preprocessing", "fs", "band", "classes", "records", "sources")
    }
    report.update(
        version="pcg-v5",
        selected=selected,
        components={k: list(v) for k, v in candidates.items()},
        weights=candidates,
        runs=runs,
        validation_sensitivity_target=target,
        method=method,
        checkpoints={
            key: json.loads((dest / (key + ".json")).read_text()) for key in REFINED
        },
    )
    print("Locked selection", selected, runs[selected]["threshold"], flush=True)
    (dest / "selection.json").write_text(json.dumps(report, indent=2))
    if validation_only:
        return
    weights = candidates[selected]
    pred = predict_all(score_clips(dest, data, test, weights), weights, method)
    y = data["y"][test]
    ok = data["ok"][test]
    current = runs[selected]
    current["test"] = metrics(y, pred, current["threshold"])
    current["eligible_test"] = metrics(y[ok], pred[ok], current["threshold"])
    print(current, flush=True)
    np.save(dest / "eligible.npy", data["keys"][test][ok])
    (dest / "evaluation.tmp").write_text(json.dumps(report, indent=2))
    (dest / "evaluation.tmp").replace(dest / "evaluation.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--phase-only", action="store_true")
    parser.add_argument("--mixed",action="store_true")
    args = parser.parse_args()
    evaluate(Path("data/refined"), args.validation_only, args.phase_only,args.mixed)
