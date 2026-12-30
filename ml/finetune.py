"""Train auxiliary phase-aware classifiers and choose checkpoints on validation only."""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .train import weights


def adapt_cnn(data, dest, epochs=10):
    """Fine-tune the v3 convolutional backbone under synthetic microphone variation."""
    import tensorflow as tf

    tf.keras.utils.set_random_seed(101)
    rng = np.random.default_rng(101)
    ids, split, y, sites = (data[k] for k in ("ids", "splits", "y", "sites"))
    fit, valid = (split == s for s in ("train", "val"))
    with np.load(dest / "acoustic.npz") as scaler:
        mean, std = scaler["mean"], scaler["std"]
    x = data["windows"]
    counts = np.bincount(ids)
    val_ids = ids[valid[ids]]
    vx = np.clip((x[valid[ids]] - mean) / std, -5, 5)
    model = tf.keras.models.load_model(dest / "cnn.keras", compile=False)
    # Freeze early time-frequency filters and keep normalization statistics fixed.
    for i, layer in enumerate(model.layers):
        layer.trainable = i >= 10 and not isinstance(
            layer, tf.keras.layers.BatchNormalization
        )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(0.00018, clipnorm=1.0),
        loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.04),
    )
    w = weights(sites[fit], y[fit])
    first = counts.cumsum() - counts
    best = -1
    for epoch in range(epochs):
        # Two views per clip. In one view add a stationary spectral noise floor
        # and vary the frequency response, then recompute both feature channels.
        start = rng.integers(0, counts[fit])
        offset = (start + np.maximum(1, counts[fit] // 2)) % counts[fit]
        idx = np.r_[first[fit] + start, first[fit] + offset]
        batch = x[idx].copy()
        noisy = batch[len(w) :, :, 13:]
        freq = np.linspace(-1, 1, 13)
        floor = (
            rng.uniform(-14, -7, (len(w), 1, 1))
            + rng.normal(0, 1.5, (len(w), 1, 1)) * freq
        )
        noisy[:] = (
            np.logaddexp(noisy, floor) + rng.normal(0, 1.0, (len(w), 1, 1)) * freq
        )
        batch[len(w) :, :, :13] = np.clip(
            noisy - np.median(noisy, axis=1, keepdims=True), -6, 7
        )
        model.fit(
            np.clip((batch - mean) / std, -5, 5),
            y[ids[idx]],
            sample_weight=np.tile(w, 2),
            batch_size=96,
            epochs=1,
            verbose=0,
        )
        scores = model.predict(vx, batch_size=128, verbose=0).ravel()
        pred = (
            np.bincount(val_ids, weights=scores, minlength=len(y))[valid]
            / counts[valid]
        )
        auc = float(roc_auc_score(y[valid], pred))
        print("adapted", epoch + 1, "validation AUC", round(auc, 4), flush=True)
        if auc > best:
            best = auc
            model.save(dest / "adapted.keras")
            (dest / "adapted.json").write_text(
                json.dumps({"seed": 101, "epoch": epoch + 1, "validation_auc": best})
            )


def network(channels):
    from tensorflow import keras as k

    L = k.layers
    x = L.Input((250, channels))
    h = L.GaussianNoise(0.075)(x)
    h = L.Conv1D(32, 5, padding="same", activation="swish")(h)
    h = L.AveragePooling1D(2)(h)
    for dilation in [1, 2, 4, 8]:
        z = L.BatchNormalization()(h)
        z = L.Conv1D(32, 5, dilation_rate=dilation, padding="same", activation="swish")(
            z
        )
        z = L.SpatialDropout1D(0.12)(z)
        z = L.Conv1D(32, 1, padding="same")(z)
        h = L.Add()([z, h])
    z = L.BatchNormalization()(h)
    phase = L.Conv1D(4, 1, activation="softmax", name="phase")(z)
    # Soft phase assignments let the label head associate local spectra with timing.
    z = L.Concatenate()([z, phase])
    z = L.Conv1D(48, 7, strides=2, padding="same", activation="swish")(z)
    z = L.BatchNormalization()(z)
    z = L.Conv1D(48, 5, strides=2, padding="same", activation="swish")(z)
    z = L.Concatenate()([L.GlobalAveragePooling1D()(z), L.GlobalMaxPooling1D()(z)])
    z = L.Dropout(0.35)(z)
    label = L.Dense(1, activation="sigmoid", name="label")(z)
    model = k.Model(x, [label, phase])
    model.compile(
        optimizer=k.optimizers.Adam(0.0015, clipnorm=1),
        loss=["binary_crossentropy", "sparse_categorical_crossentropy"],
        loss_weights=[1.0, 0.55],
    )
    return model, k.Model(x, label)


def train(data, dest, dynamic, seed, epochs):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    ids, split, y, sites = (data[k] for k in ("ids", "splits", "y", "sites"))
    fit, valid = (split == s for s in ("train", "val"))
    if np.any(data["phase"][~fit[ids]]):
        raise ValueError("Phase information outside training set")
    # Reuse the frozen training-only scaler from the v3 cohort.
    with np.load(dest / "acoustic.npz") as scaler:
        mean, std = scaler["mean"], scaler["std"]
    n = 13 if dynamic else 26
    x = data["windows"]
    if not np.allclose(x[fit[ids]].mean(axis=(0, 1)), mean, atol=1e-4):
        raise ValueError("Rebuild the v3 scaler on the same cohort first")
    x = np.clip((x[:, :, :n] - mean[:n]) / std[:n], -5, 5)
    phase = data["phase"][:, 1::2]
    counts = np.bincount(ids)
    first = counts.cumsum() - counts
    train_ids = np.flatnonzero(fit)
    val_ids = ids[valid[ids]]
    vx = x[valid[ids]]
    w = weights(sites[fit], y[fit])
    model, classifier = network(n)
    best = -1
    best_epoch = 0
    name = "phase-dynamic" if dynamic else "phase-spectrum"
    for epoch in range(epochs):
        # Draw two crops per recording per epoch, irrespective of recording length.
        offsets = (rng.random(len(train_ids)) * counts[fit]).astype(int)
        second = (offsets + np.maximum(1, counts[fit] // 2)) % counts[fit]
        idx = np.r_[first[fit] + offsets, first[fit] + second]
        batch = x[idx].copy()
        if not dynamic:
            # Random smooth gain and tilt simulate changes in microphone response.
            tilt = rng.normal(0, 0.45, (len(idx), 1, 1)) * np.linspace(-1, 1, 13)
            batch[:, :, 13:] += tilt + rng.normal(0, 0.12, (len(idx), 1, 1))
        target = phase[idx]
        if epoch == 10:
            model.optimizer.learning_rate.assign(0.0005)
        model.fit(
            batch,
            [y[ids[idx]], np.maximum(target - 1, 0)],
            sample_weight=[np.tile(w, 2), (target > 0).astype("float32")],
            batch_size=96,
            epochs=1,
            verbose=0,
        )
        scores = classifier.predict(vx, batch_size=128, verbose=0).ravel()
        pred = (
            np.bincount(val_ids, weights=scores, minlength=len(y))[valid]
            / counts[valid]
        )
        auc = float(roc_auc_score(y[valid], pred))
        print(name, epoch + 1, "validation AUC", round(auc, 4), flush=True)
        if auc > best:
            best, best_epoch = auc, epoch + 1
            classifier.save(dest / (name + ".keras"))
            (dest / (name + ".json")).write_text(
                json.dumps({"seed": seed, "epoch": best_epoch, "validation_auc": best})
            )
        if epoch + 1 - best_epoch >= 7 and epoch >= 11:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, default=Path("data/phase-models"))
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument(
        "--variant", choices=["dynamic", "spectrum", "adapted", "all"], default="all"
    )
    args = parser.parse_args()
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(5)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    import shutil

    args.dest.mkdir(exist_ok=True, parents=True)
    for artifact in ("acoustic.npz", "cnn.keras", "cnn-gru.keras"):
        shutil.copy2(Path("models") / artifact, args.dest / artifact)
    with np.load("data/phase-dev.npz") as saved:
        data = dict(saved)
    if args.variant in ("adapted", "all"):
        adapt_cnn(data, args.dest)
    if args.variant in ("spectrum", "all"):
        train(data, args.dest, False, 73, args.epochs)
    if args.variant in ("dynamic", "all"):
        train(data, args.dest, True, 79, args.epochs)
