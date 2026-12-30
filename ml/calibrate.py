"""Set an exploratory sensitivity target on validation data for the neural ensemble."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from backend.signal_processing import VERSION, preprocess

from .acoustics import extract
from .predict import load_network
from .train import metrics


def threshold_for_recall(y, scores, target=0.85):
    positives = np.sort(scores[y == 1])
    if not len(positives) or not (0 < target <= 1):
        raise ValueError("A positive validation cohort and valid target are required")
    return float(positives[-int(np.ceil(target * len(positives)))])


def score(rows, dest, parts):
    windows = []
    for r in rows:
        x, fs = sf.read(r["path"])
        windows.append(extract(preprocess(x, fs)[1])[0])
    ids = np.repeat(np.arange(len(rows)), list(map(len, windows)))
    y = np.array([int(r["label"] == 1) for r in rows])
    with np.load(dest / "acoustic.npz") as scaler:
        x = np.clip((np.concatenate(windows) - scaler["mean"]) / scaler["std"], -5, 5)
    outputs = []
    for part in parts:
        model = load_network(dest / (part + ".keras"))
        scores = model.predict(
            x[:, :, : model.input_shape[-1]], batch_size=128, verbose=0
        ).ravel()
        outputs.append(np.bincount(ids, weights=scores) / np.bincount(ids))
    return y, np.mean(outputs, axis=0)


def calibrate(dest=Path("models")):
    report = json.loads((dest / "evaluation.json").read_text())
    chosen = report["selected"]
    parts = report["components"][chosen]
    if report["preprocessing"] != VERSION or not set(parts) <= {"cnn", "cnn-gru"}:
        raise ValueError("Expected a compatible neural model")
    rows = json.loads(Path("data/manifest.json").read_text())
    val = [r for r in rows if r["sqi"] and r["split"] == "val"]
    test = [r for r in rows if r["sqi"] and r["split"] == "test"]
    run = report["runs"][chosen]
    if len(val) != run["validation"]["count"] or len(test) != run["test"]["count"]:
        raise ValueError("Use the same complete manifest as training")
    y, scores = score(val, dest, parts)
    threshold = threshold_for_recall(y, scores)
    updated = {
        "threshold": threshold,
        "validation": metrics(y, scores, threshold),
        "validation_sensitivity_target": 0.85,
    }
    print("Validation", updated, flush=True)
    y, scores = score(test, dest, parts)
    keys = set(np.load(dest / "eligible.npy"))
    eligible = np.array([r["key"] in keys for r in test])
    updated["test"] = metrics(y, scores, threshold)
    updated["eligible_test"] = metrics(y[eligible], scores[eligible], threshold)
    report.setdefault("initial_operating_point", run)
    report["runs"][chosen] = updated
    print(updated, flush=True)
    (dest / "evaluation.tmp").write_text(json.dumps(report, indent=2))
    (dest / "evaluation.tmp").replace(dest / "evaluation.json")


if __name__ == "__main__":
    calibrate()
