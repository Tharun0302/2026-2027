"""Combine phase contrast with recurrent and convolutional evidence across windows."""

import numpy as np
from scipy.special import expit, logit

REFINED = ("refined-spectrum", "refined-dynamic", "specialist")
BASE = ("cnn", "cnn-gru", "phase-spectrum", "phase-dynamic", "adapted")


def recurrence(crops):
    """Peak normalized envelope autocorrelation between 0.40 and 1.38 seconds."""
    x = np.log(np.exp(crops[:, :, 13:18]).sum(-1))
    z = (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 0.1)
    return np.stack([(z[:,lag:] * z[:,:-lag]).mean(1) for lag in range(20,70)],axis=1).max(1)


def fusion_score(window_outputs, contrast, weights, method="logit", regularity=None):
    """Vote on the same time windows before pooling so isolated spikes have less influence."""
    values = []
    importance = []
    for name, weight in weights.items():
        if name == "contrast":
            continue
        x = window_outputs[name]
        values.append(logit(np.clip(x, 1e-5, 1 - 1e-5)) if method == "logit" else x)
        importance.append(weight)
    consensus = np.average(values, weights=importance, axis=0)
    if method=="adjusted":
        # Bound the correction for weak periodicity and regular backgrounds.
        offset=np.clip((regularity-0.52)/0.15,-1.75,1.75)
        consensus=expit(logit(np.clip(consensus,1e-5,1-1e-5))+0.40*offset)
    # Some abnormalities are intermittent. Average evidence from the two
    # strongest windows, with a whole-recording vote for phase contrast.
    evidence = np.sort(consensus)[-2:].mean()
    if method in ("mean","adjusted"):
        return float(
            np.average(
                [evidence, contrast],
                weights=[sum(importance), weights.get("contrast", 0)],
            )
        )
    return float(
        expit(
            np.average(
                [evidence, logit(np.clip(contrast, 1e-5, 1 - 1e-5))],
                weights=[sum(importance), weights.get("contrast", 0)],
            )
        )
    )
