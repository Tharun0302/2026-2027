"""Train a CirCor-specific temporal model with masked supervision of cardiac phases."""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .refine import select_pairs, training_pairs


def network():
    from tensorflow import keras as k

    L = k.layers
    x = L.Input((250, 13))
    h = L.GaussianNoise(0.09)(x)
    for filters, width in [(32, 5), (48, 5)]:
        h = L.Conv1D(filters, width, padding="same")(h)
        h = L.LayerNormalization()(h)
        h = L.Activation("swish")(h)
        h = L.SpatialDropout1D(0.12)(h)
    h = L.AveragePooling1D(2)(h)
    seq = L.Bidirectional(L.GRU(24, return_sequences=True))(h)
    phase = L.Dense(4, activation="softmax", name="phase")(seq)
    # Pool the learned acoustic features by predicted phase over an entire crop.
    embedding = L.Concatenate()([h, seq])
    phase_mass = L.GlobalAveragePooling1D()(phase)
    pooled = L.Dot(axes=(1, 1))([phase, embedding])
    pooled = L.LayerNormalization()(pooled)
    pooled = L.Concatenate()([L.Flatten()(pooled), phase_mass])
    pooled = L.Dense(48, activation="swish")(pooled)
    pooled = L.Dropout(0.4)(pooled)
    label = L.Dense(1, activation="sigmoid", name="label")(pooled)
    joint = k.Model(x, [label, phase])
    joint.compile(
        optimizer=k.optimizers.Adam(0.0015, clipnorm=1),
        loss=["binary_crossentropy", "sparse_categorical_crossentropy"],
        loss_weights=[1.0, 0.65],
    )
    return joint, k.Model(x, label)


def train(data, dest):
    import tensorflow as tf

    seed = 311
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    ids, split, y, sites, phase = (
        data[k] for k in ("ids", "splits", "y", "sites", "phase")
    )
    fit = (split == "train") & (sites == "circor")
    valid = split == "val"
    rec, table, counts = training_pairs(ids, phase, fit)
    print("specialist", len(rec), counts.sum(), flush=True)
    w = len(rec) / (2 * np.bincount(y[rec])[y[rec]])
    with np.load("models/acoustic.npz") as scaler:
        x = np.clip(
            (data["windows"][:, :, :13] - scaler["mean"][:13]) / scaler["std"][:13],
            -5,
            5,
        )
    vx = x[valid[ids]]
    vid = ids[valid[ids]]
    count = np.bincount(vid, minlength=len(y))[valid]
    joint, model = network()
    best = -1
    for epoch in range(20):
        idx = select_pairs(table, counts, rng)
        b = x[idx].copy()
        b *= rng.uniform(0.78, 1.22, (len(b), 1, 13))
        target = phase[idx, 1::2]
        if epoch == 10:
            joint.optimizer.learning_rate.assign(0.0005)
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
        print("specialist", epoch + 1, round(auc, 4), flush=True)
        if auc > best:
            best = auc
            model.save(dest / "specialist.keras")
            (dest / "specialist.json").write_text(
                json.dumps(
                    {
                        "seed": seed,
                        "epoch": epoch + 1,
                        "validation_auc": best,
                        "records": len(rec),
                        "windows": int(counts.sum()),
                    }
                )
            )


if __name__ == "__main__":
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    output = Path("data/refined")
    output.mkdir(exist_ok=True, parents=True)
    with np.load("data/phase-dev.npz") as saved:
        train(dict(saved), output)
