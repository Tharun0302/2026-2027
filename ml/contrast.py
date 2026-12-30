"""Estimate cycle phase from local multiband context and compare spectral contrast."""

import os

if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "2"

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit, softmax


def log_bands(crops):
    power = np.exp(crops[:, :, 13:])
    bands = np.stack(
        [
            power[:, :, i:j].sum(-1)
            for i, j in (
                (0, 2),
                (2, 5),
                (5, 8),
                (8, 10),
                (10, 13),
                (0, 5),
                (5, 13),
                (7, 13),
            )
        ],
        axis=2,
    )
    return np.log(bands)


def context(bands):
    smooth = gaussian_filter1d(bands[:, :, [0, 1, 2, 7]], 1.1, axis=1)
    z = (smooth - smooth.mean(1, keepdims=True)) / np.maximum(
        smooth.std(1, keepdims=True), 0.1
    )
    lags = [0, 2, 4, 6, 9, 12, 15, 18, 22, 26]
    return np.concatenate(
        [np.roll(z, j, axis=1) for j in lags + [-i for i in lags[1:]]], axis=2
    )


def fit_phase(data, train_indices):
    from sklearn.neural_network import MLPClassifier

    rng = np.random.default_rng(257)
    inputs, labels = [], []
    ids = data["ids"]
    eligible = np.flatnonzero(train_indices[ids])
    for batch in np.array_split(eligible, 80):
        phases = data["phase"][batch]
        x = context(log_bands(data["windows"][batch]))
        keep = (phases > 0) & (rng.random(phases.shape) < 0.04)
        inputs.append(x[keep])
        labels.append(phases[keep])
    model = MLPClassifier(
        hidden_layer_sizes=(48,),
        early_stopping=True,
        n_iter_no_change=3,
        learning_rate_init=0.003,
        max_iter=20,
        random_state=257,
        batch_size=1024,
    )
    model.fit(np.concatenate(inputs), np.concatenate(labels))
    print("frame fit", model.best_validation_score_, flush=True)
    return {
        "w1": model.coefs_[0],
        "w2": model.coefs_[1],
        "b1": model.intercepts_[0],
        "b2": model.intercepts_[1],
    }


def frame_weights(bands, params):
    hidden = np.maximum(context(bands) @ params["w1"] + params["b1"], 0)
    return softmax(hidden @ params["w2"] + params["b2"], axis=-1)


def features(crops, params):
    bands = log_bands(crops)
    prob = frame_weights(bands, params)
    weights = prob**3
    weights /= np.maximum(weights.sum(1, keepdims=True), 1e-8)
    means = np.swapaxes(weights, 1, 2) @ bands
    sd = np.sqrt(np.maximum(np.swapaxes(weights, 1, 2) @ (bands**2) - means**2, 0))
    # Systole minus diastole envelope contrast and S1 minus S2 contrast.
    gap = means[:, 1] - means[:, 3]
    sounds = means[:, 0] - means[:, 2]
    sound_level = (means[:, 0] + means[:, 2]) / 2
    sys = means[:, 1] - sound_level
    dia = means[:, 3] - sound_level
    timing = np.concatenate([prob.mean(1), prob.std(1), prob.max(1)], axis=1)
    # Differences relative to low-frequency energy.
    shape = means - means[:, :, [5]]
    depth = gap - gap[:, [5]]
    local = sys - sys[:, [5]]
    return np.concatenate(
        [
            gap,
            depth,
            sys,
            local,
            dia,
            sounds,
            sd.reshape(len(crops), -1),
            shape.reshape(len(crops), -1),
            timing,
        ],
        axis=1,
    )


def predict(crops, params):
    """One score per recording, using the unscaled output of acoustics.extract."""
    x = np.median(features(crops, params), axis=0)
    z = np.clip((x - params["mean"]) / params["std"], -4, 4)
    return float(expit(z @ params["coef"] + params["bias"]))


def fit_contrast():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    with np.load("data/contrast-features.npz") as d:
        x, y, sites, train = [d[k] for k in ("x", "y", "sites", "train")]
    use = train & (sites == "circor")
    mean = x[use].mean(0)
    std = np.maximum(x[use].std(0), 1e-4)
    z = np.clip((x - mean) / std, -4, 4)
    head = LogisticRegression(C=0.001, class_weight="balanced").fit(z[use], y[use])
    scores = expit(z[~train] @ head.coef_[0] + head.intercept_[0])
    print("Validation AUC", roc_auc_score(y[~train], scores), flush=True)
    with np.load("data/contrast-phase.npz") as phase:
        np.savez(
            "data/contrast.npz",
            **phase,
            mean=mean,
            std=std,
            coef=head.coef_[0],
            bias=head.intercept_[0],
        )
    np.save("data/contrast-validation.npy", scores)


def develop():
    with np.load("data/phase-dev.npz") as cache:
        data = {
            k: cache[k] for k in ("phase", "windows", "ids", "sites", "splits", "y")
        }
    use = data["splits"] != "test"
    train = data["splits"] == "train"
    dest = Path("data/contrast-phase.npz")
    params = fit_phase(data, train)
    np.savez(dest, **params)
    records = np.flatnonzero(use)
    keep = np.flatnonzero(use[data["ids"]])
    windows = np.concatenate(
        [features(data["windows"][idx], params) for idx in np.array_split(keep, 100)]
    )
    print("shape", windows.shape, flush=True)
    splits = np.split(windows, np.cumsum(np.bincount(data["ids"][keep])[records])[:-1])
    np.savez(
        "data/contrast-features.npz",
        x=np.stack([np.median(s, axis=0) for s in splits]),
        y=data["y"][use],
        sites=data["sites"][use],
        train=train[use],
    )


if __name__ == "__main__":
    develop()
    fit_contrast()
