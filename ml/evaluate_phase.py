"""Choose a neural ensemble on B, then score the frozen selection on A."""

import argparse
import json
from pathlib import Path

import numpy as np

from .calibrate import threshold_for_recall
from .predict import load_network
from .train import metrics

TARGET = 0.90
CANDIDATES = {
    "phase-mix": ["cnn", "cnn-gru", "phase-spectrum", "phase-dynamic", "adapted"],
    "phase-pair": ["phase-spectrum", "phase-dynamic"],
    "transfer-mix": ["adapted", "cnn-gru", "phase-spectrum"],
    "spectrum-mix": ["cnn", "cnn-gru", "phase-spectrum"],
    "dynamic-mix": ["cnn", "cnn-gru", "phase-dynamic"],
}


def score_partition(data, mask, dest, parts):
    ids = data["ids"]
    keep = mask[ids]
    indices = ids[keep]
    with np.load(dest / "acoustic.npz") as scaler:
        x = np.clip((data["windows"][keep] - scaler["mean"]) / scaler["std"], -5, 5)
    counts = np.bincount(indices, minlength=len(mask))[mask]
    outputs = {}
    for part in parts:
        m = load_network(dest / (part + ".keras"))
        p = m.predict(x[:, :, : m.input_shape[-1]], batch_size=128, verbose=0).ravel()
        outputs[part] = (
            np.bincount(indices, weights=p, minlength=len(mask))[mask] / counts
        )
    return outputs


def choose(y, outputs):
    runs = {}
    for name, parts in CANDIDATES.items():
        scores = np.mean([outputs[k] for k in parts], axis=0)
        threshold = threshold_for_recall(y, scores, TARGET)
        runs[name] = {
            "validation": metrics(y, scores, threshold),
            "threshold": threshold,
        }
    # Use validation AUC, favoring model diversity when differences are small.
    best = max(r["validation"]["auc"] for r in runs.values())
    eligible = [
        name for name, r in runs.items() if r["validation"]["auc"] >= best - 0.01
    ]
    selected = max(
        eligible,
        key=lambda name: (len(CANDIDATES[name]), runs[name]["validation"]["auc"]),
    )
    return selected, runs


def evaluate(dest):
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
    ):
        raise ValueError("Expected original source-level split and SQI exclusions")
    outputs = score_partition(data, val, dest, CANDIDATES["phase-mix"])
    selected, runs = choose(data["y"][val], outputs)
    for name, run in runs.items():
        print(name, run["validation"], flush=True)
    report = {
        k: base[k]
        for k in ("preprocessing", "fs", "band", "classes", "records", "sources")
    }
    report.update(
        version="pcg-v4",
        selected=selected,
        components=CANDIDATES,
        runs=runs,
        validation_sensitivity_target=TARGET,
        checkpoints={
            key: json.loads((dest / (key + ".json")).read_text())
            for key in ("phase-spectrum", "phase-dynamic", "adapted")
        },
    )
    print("Locked selection", selected, runs[selected]["threshold"], flush=True)
    (dest / "selection.json").write_text(json.dumps(report, indent=2))
    parts = CANDIDATES[selected]
    p = score_partition(data, test, dest, parts)
    pred = np.mean([p[k] for k in parts], axis=0)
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
    parser.add_argument("--dest", type=Path, default=Path("data/phase-models"))
    evaluate(parser.parse_args().dest)
