"""Fine-tune cardiac phase CNNs using high-coverage crops and channel augmentation."""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .train import weights


def training_pairs(ids, phase, fit):
    """Padded index table for uniform sampling without upweighting long clips."""
    coverage = (phase > 0).mean(axis=1)
    valid = fit[ids] & (coverage >= 0.5)
    counts = np.bincount(ids[valid], minlength=len(fit))
    records = np.flatnonzero(counts)
    table = np.zeros((len(fit), counts.max()), dtype=int)
    pos = np.arange(valid.sum()) - np.repeat(counts.cumsum() - counts, counts)
    table[ids[valid], pos] = np.flatnonzero(valid)
    return records, table[records], counts[records]


def select_pairs(table, counts, rng):
    offset = rng.integers(0, counts)
    second = (offset + np.maximum(1, counts // 2)) % counts
    index = np.arange(len(offset))
    return np.r_[table[index, offset], table[index, second]]


def adapt(data, dest, dynamic):
    import tensorflow as tf

    seed = 207 if dynamic else 203
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    name = "refined-dynamic" if dynamic else "refined-spectrum"
    parent = "phase-dynamic" if dynamic else "phase-spectrum"
    model = tf.keras.models.load_model("models/" + parent + ".keras", compile=False)
    k = tf.keras
    for i, layer in enumerate(model.layers):
        layer.trainable = i >= 9 and not isinstance(layer, k.layers.BatchNormalization)
    joint = k.Model(model.input, [model.output, model.get_layer("phase").output])
    joint.compile(
        optimizer=k.optimizers.Adam(0.00028, clipnorm=1),
        loss=[
            k.losses.BinaryCrossentropy(label_smoothing=0.035),
            "sparse_categorical_crossentropy",
        ],
        loss_weights=[1.0, 0.45],
    )
    ids, split, y, sites, phase = (
        data[k] for k in ("ids", "splits", "y", "sites", "phase")
    )
    train, valid = split == "train", split == "val"
    rec, table, counts = training_pairs(ids, phase, train)
    print(name, len(rec), "records", counts.sum(), "windows", flush=True)
    w = weights(sites[rec], y[rec])
    n = model.input_shape[-1]
    x = data["windows"][:, :, :n]
    with np.load("models/acoustic.npz") as scaler:
        mean, std = scaler["mean"][:n], scaler["std"][:n]
    vx = np.clip((x[valid[ids]] - mean) / std, -5, 5)
    vid = ids[valid[ids]]
    count = np.bincount(vid, minlength=len(y))[valid]
    if not dynamic:
        # Randomly transfer the median frequency response of other training sites.
        site_list, site_ids = np.unique(sites[rec], return_inverse=True)
        profiles = np.stack(
            [
                np.median(x[train[ids] & (sites[ids] == s), :, 13:], axis=(0, 1))
                for s in site_list
            ]
        )
    best = -1
    for epoch in range(14):
        idx = select_pairs(table, counts, rng)
        target = phase[idx, 1::2]
        b = x[idx].copy()
        if not dynamic:
            chosen = rng.integers(0, len(profiles), len(rec))
            shift = profiles[chosen] - profiles[site_ids]
            b[len(rec) :, :, 13:] += shift[:, None, :] * rng.uniform(
                0.35, 1.0, (len(rec), 1, 1)
            )
        else:
            # Invariance to changes in the within-band dynamic range.
            b[len(rec) :] *= rng.uniform(0.70, 1.30, (len(rec), 1, n))
        b = np.clip((b - mean) / std, -5, 5)
        start = rng.integers(0, 10, len(rec))
        channels = np.arange(13)[None, :]
        mask = (channels >= start[:, None]) & (channels < start[:, None] + 2)
        b[len(rec) :] *= np.tile(~mask, (1, n // 13))[:, None, :]
        joint.fit(
            b,
            [y[ids[idx]], np.maximum(0, target - 1)],
            sample_weight=[np.tile(w, 2), (target > 0).astype("float32")],
            epochs=1,
            batch_size=96,
            verbose=0,
        )
        pred = model.predict(vx, batch_size=128, verbose=0).ravel()
        score = np.bincount(vid, weights=pred, minlength=len(y))[valid] / count
        auc = float(roc_auc_score(y[valid], score))
        print(name, epoch + 1, round(auc, 4), flush=True)
        if auc > best:
            best = auc
            model.save(dest / (name + ".keras"))
            (dest / (name + ".json")).write_text(
                json.dumps(
                    {
                        "parent": parent,
                        "seed": seed,
                        "epoch": epoch + 1,
                        "validation_auc": best,
                        "records": len(rec),
                        "windows": int(counts.sum()),
                    }
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, default=Path("data/refined"))
    parser.add_argument(
        "--variant", choices=["dynamic", "spectrum", "both"], default="both"
    )
    args = parser.parse_args()
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(5)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    args.dest.mkdir(exist_ok=True, parents=True)
    with np.load("data/phase-dev.npz") as saved:
        data = dict(saved)
    if args.variant != "dynamic":
        adapt(data, args.dest, False)
    if args.variant != "spectrum":
        adapt(data, args.dest, True)
