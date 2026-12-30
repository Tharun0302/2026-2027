"""Fit and select on validation recordings before evaluating the fixed test split."""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.svm import SVC

from backend.signal_processing import BAND, FS, VERSION

from .cohort import prepare


def metrics(y, scores, threshold):
    matrix = confusion_matrix(y, scores >= threshold, labels=[0, 1])
    (tn, fp), (fn, tp) = matrix
    sensitivity = float(tp / max(tp + fn, 1))
    specificity = float(tn / max(tn + fp, 1))
    return {
        "count": len(y),
        "confusion": matrix.tolist(),
        "accuracy": float((tn + tp) / max(1, len(y))),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": float(tp / max(tp + fp, 1)),
        "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "auc": float(roc_auc_score(y, scores)) if len(set(y)) == 2 else None,
    }


def weights(sites, y):
    w = np.zeros(len(y))
    for site in np.unique(sites):
        group = sites == site
        for label in (0, 1):
            mask = group & (y == label)
            w[mask] = np.sqrt(group.sum()) / max(1, mask.sum())
    return w / w.mean()


def network(shape, recurrent):
    from tensorflow import keras as k

    L = k.layers
    x = L.Input(shape)
    z = L.GaussianNoise(0.08)(x)
    for filters, width in [(24, 7), (40, 5), (48, 3)]:
        skip = L.Conv1D(filters, 1, padding="same")(z)
        z = L.Conv1D(filters, width, padding="same", use_bias=False)(z)
        z = L.BatchNormalization()(z)
        z = L.Activation("swish")(z)
        z = L.Conv1D(filters, 3, padding="same")(z)
        z = L.Add()([skip, z])
        z = L.BatchNormalization()(z)
        z = L.Activation("swish")(z)
        z = L.MaxPool1D(2)(z)
        z = L.SpatialDropout1D(0.12)(z)
    if recurrent:
        z = L.Bidirectional(L.GRU(16, return_sequences=True))(z)
    z = L.Concatenate()([L.GlobalAveragePooling1D()(z), L.GlobalMaxPooling1D()(z)])
    z = L.Dropout(0.35)(z)
    m = k.Model(x, L.Dense(1, activation="sigmoid")(z))
    m.compile(
        optimizer=k.optimizers.Adam(0.001, clipnorm=1.0), loss="binary_crossentropy"
    )
    return m


def train(dest, extra, epochs):
    data = prepare(extra)
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(5)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(42)
    dest.mkdir(exist_ok=True, parents=True)
    y, ids, sites, split = (data[k] for k in ("y", "ids", "sites", "splits"))
    train, val, test = (split == s for s in ("train", "val", "test"))
    if not all(len(np.unique(y[m])) == 2 for m in (train, val, test)):
        raise ValueError("Each split needs both classes")
    w = weights(sites[train], y[train])
    report = {
        "version": "pcg-v3",
        "preprocessing": VERSION,
        "fs": FS,
        "band": BAND,
        "classes": {"0": "normal", "1": "abnormal"},
        "records": len(y),
        "sources": {},
        "runs": {},
        "components": {},
        "epochs": {},
        "seed": 42,
    }
    for site in np.unique(sites):
        mask = sites == site
        report["sources"][site] = {
            "count": int(mask.sum()),
            "abnormal": int(y[mask].sum()),
            "splits": {
                s: int((mask & (split == s)).sum()) for s in ("train", "val", "test")
            },
        }
    print(report["sources"], flush=True)
    np.save(dest / "eligible.npy", data["keys"][test & data["ok"]])
    scores = {}
    stats = data["stats"]
    mean = stats[train].mean(0)
    std = np.maximum(stats[train].std(0), 1e-5)
    features = np.clip((stats - mean) / std, -5, 5)
    svm = SVC(C=2, gamma="scale").fit(features[train], y[train], sample_weight=w)
    from scipy.special import expit

    scores["svm"] = expit(svm.decision_function(features))
    np.savez_compressed(
        dest / "svm.npz",
        mean=mean,
        std=std,
        vectors=svm.support_vectors_,
        dual=svm.dual_coef_[0],
        intercept=svm.intercept_[0],
        gamma=svm._gamma,
    )
    forest = ExtraTreesClassifier(
        n_estimators=250, min_samples_leaf=4, random_state=42, n_jobs=4
    ).fit(stats[train], y[train], sample_weight=w)
    scores["trees"] = forest.predict_proba(stats)[:, 1]
    # Portable numerical artifacts avoid loading pickled estimators in the web service.
    trees = [e.tree_ for e in forest.estimators_]
    np.savez_compressed(
        dest / "trees.npz",
        offset=np.cumsum([0] + [t.node_count for t in trees[:-1]]),
        left=np.concatenate([t.children_left for t in trees]),
        right=np.concatenate([t.children_right for t in trees]),
        feature=np.concatenate([t.feature for t in trees]),
        threshold=np.concatenate([t.threshold for t in trees]),
        score=np.concatenate([t.value[:, 0, 1] for t in trees]),
    )

    x = data["windows"]
    fit, valid = train[ids], val[ids]
    mean = x[fit].mean(axis=(0, 1))
    std = np.maximum(x[fit].std(axis=(0, 1)), 1e-5)
    np.savez(dest / "acoustic.npz", mean=mean, std=std)
    x = np.clip((x - mean) / std, -5, 5)
    # Each recording has equal total weight within its source/class even if longer.
    counts = np.bincount(ids)
    rw = np.zeros(len(y))
    rw[train] = w / counts[train]
    ww = rw[ids[fit]]

    def fit_network(name, channels):
        inputs = np.ascontiguousarray(x[:, :, :channels])
        model = network(inputs.shape[1:], name == "cnn-gru")

        def inference(arr):
            return np.concatenate(
                [
                    model(chunk, training=False).numpy().ravel()
                    for chunk in np.array_split(arr, int(np.ceil(len(arr) / 128)))
                ]
            )

        class Monitor(tf.keras.callbacks.Callback):
            best = -1
            epoch = 0

            def on_epoch_end(self, epoch, logs=None):
                pred = (
                    np.bincount(
                        ids[valid], weights=inference(inputs[valid]), minlength=len(y)
                    )
                    / counts
                )
                auc = roc_auc_score(y[val], pred[val])
                print(name, epoch + 1, "validation AUC", round(auc, 4), flush=True)
                if auc > self.best:
                    self.best = auc
                    self.epoch = epoch
                    self.params_best = self.model.get_weights()
                elif epoch - self.epoch >= 5:
                    self.model.stop_training = True

        monitor = Monitor()
        model.fit(
            inputs[fit],
            y[ids[fit]],
            sample_weight=ww / ww.mean(),
            batch_size=96,
            epochs=epochs,
            verbose=0,
            callbacks=[monitor],
        )
        report["epochs"][name] = monitor.epoch + 1
        model.set_weights(monitor.params_best)
        model.save(dest / (name + ".keras"))
        scores[name] = np.bincount(ids, weights=inference(inputs)) / counts

    fit_network("cnn", x.shape[-1])
    fit_network("cnn-gru", x.shape[-1] // 2)
    base = list(scores)
    for name in base:
        report["components"][name] = [name]
    report["components"].update(
        {"ensemble": base, "neural": ["cnn", "cnn-gru"], "classical": ["svm", "trees"]}
    )
    for name, parts in report["components"].items():
        scores[name] = np.mean([scores[p] for p in parts], axis=0)
        fpr, tpr, thresholds = roc_curve(
            y[val], scores[name][val], drop_intermediate=False
        )
        # Reward balanced performance and penalize very asymmetric operating points.
        utility = (tpr + 1 - fpr) / 2 - 0.1 * np.abs(tpr - (1 - fpr))
        threshold = float(thresholds[1 + np.argmax(utility[1:])])
        report["runs"][name] = {
            "threshold": threshold,
            "validation": metrics(y[val], scores[name][val], threshold),
        }
    report["selected"] = max(
        scores, key=lambda k: report["runs"][k]["validation"]["auc"]
    )
    print("Selected", report["selected"], flush=True)
    for name, run in report["runs"].items():
        for group, mask in [("test", test), ("eligible_test", test & data["ok"])]:
            run[group] = metrics(y[mask], scores[name][mask], run["threshold"])
        print(name, run["validation"]["auc"], run["test"], flush=True)
    (dest / "evaluation.tmp").write_text(json.dumps(report, indent=2))
    (dest / "evaluation.tmp").replace(dest / "evaluation.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=Path("models"))
    p.add_argument("--primary-only", action="store_true")
    p.add_argument("--epochs", type=int, default=18)
    args = p.parse_args()
    train(args.dest, not args.primary_only, args.epochs)
