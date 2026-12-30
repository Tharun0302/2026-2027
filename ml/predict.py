"""Predict study labels using only the saved numerical parameters and waveform."""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.special import expit

from backend.signal_processing import VERSION, assess, preprocess

from .acoustics import extract
from .contrast import predict as contrast_score
from .fusion import BASE, REFINED, fusion_score, recurrence


@lru_cache(maxsize=8)
def load_network(path):
    import tensorflow as tf

    return tf.keras.models.load_model(path, compile=False)


def neural_scores(dest, name, scaled):
    if name not in (*BASE, *REFINED):
        raise ValueError("Unknown network")
    network = load_network(dest / (name + ".keras"))
    return network.predict_on_batch(scaled[:, :, : network.input_shape[-1]]).ravel()


def fused_prediction(dest, weights, crops, method):
    with np.load(dest / "acoustic.npz") as scaler:
        x = np.clip((crops - scaler["mean"]) / scaler["std"], -5, 5)
    outputs = {
        name: neural_scores(dest, name, x) for name in weights if name != "contrast"
    }
    with np.load(dest / "contrast.npz") as params:
        contrast = contrast_score(crops, params)
    return fusion_score(outputs, contrast, weights, method,recurrence(crops))


def score_component(dest, name, crops, stats):
    if name == "trees":
        with np.load(dest / "trees.npz") as forest:
            offset, left, right, feature, threshold, scores = (
                forest[k]
                for k in ("offset", "left", "right", "feature", "threshold", "score")
            )
        node = offset.copy()
        while np.any(active := left[node] >= 0):
            i = node[active]
            node[active] = offset[active] + np.where(
                stats[feature[i]] <= threshold[i], left[i], right[i]
            )
        return float(scores[node].mean())
    if name == "svm":
        with np.load(dest / "svm.npz") as m:
            z = np.clip((stats - m["mean"]) / m["std"], -5, 5)
            kernel = np.exp(-m["gamma"] * np.square(m["vectors"] - z).sum(1))
            return float(expit(kernel @ m["dual"] + m["intercept"]))
    with np.load(dest / "acoustic.npz") as scaler:
        x = np.clip((crops - scaler["mean"]) / scaler["std"], -5, 5)
    return float(neural_scores(dest, name, x).mean())


def classify(pcg, dest=Path("models")):
    report = json.loads((dest / "evaluation.json").read_text())
    if report["preprocessing"] != VERSION or report["version"] not in (
        "pcg-v3",
        "pcg-v4",
        "pcg-v5",
    ):
        raise ValueError("Incompatible model version")
    chosen = report["selected"]
    crops, stats = extract(pcg)
    if report["version"] == "pcg-v5":
        score = fused_prediction(
            dest, report["weights"][chosen], crops, report["method"]
        )
    else:
        score = np.mean(
            [
                score_component(dest, name, crops, stats)
                for name in report["components"][chosen]
            ]
        )
    if not np.isfinite(score):
        raise ValueError("Invalid score")
    return {
        "model": chosen,
        "prediction": "abnormal"
        if score >= report["runs"][chosen]["threshold"]
        else "normal",
    }


def predict(key):
    row = next(
        r
        for r in json.loads(Path("data/manifest.json").read_text())
        if r["split"] == "test" and r["key"] == key
    )
    x, fs = sf.read(row["path"])
    if not row["sqi"] or not assess(x, fs, False)["identifiable"]:
        return {
            "prediction": None,
            "reason": "Quality check failed. Choose another sample.",
        }
    return classify(preprocess(x, fs)[1])


if __name__ == "__main__":
    if sys.argv[1:] == ["--study"]:
        pcg = np.frombuffer(sys.stdin.buffer.read(), dtype="<f4")
        if not 12000 <= len(pcg) <= 120002 or not np.isfinite(pcg).all():
            raise ValueError("Invalid study recording")
        print(json.dumps(classify(pcg)))
    else:
        key = (
            sys.argv[1] if len(sys.argv) > 1 else str(np.load("models/eligible.npy")[0])
        )
        print(json.dumps(dict(key=key, **predict(key))))
