"""Recording features and overlapping, gain-independent CNN inputs."""

import itertools

import numpy as np
from scipy import signal

from backend.signal_processing import FS

# Narrower bands at the low end, wider at high frequencies.
EDGES = [20, 35, 50, 65, 80, 100, 120, 145, 175, 210, 250, 300, 350, 400]
FRAMES = 250


def window_starts(frames):
    span = max(0, frames - FRAMES)
    return np.unique(
        np.linspace(0, span, min(6, 1 + int(np.ceil(span / 150))), dtype=int)
    )


def extract(pcg):
    f, _, stft = signal.stft(
        pcg, fs=FS, nperseg=100, noverlap=60, nfft=256, boundary=None, padded=False
    )
    power = abs(stft) ** 2
    bands = np.stack(
        [
            power[(f >= lo) & (f < hi)].sum(axis=0)
            for lo, hi in itertools.pairwise(EDGES)
        ],
        axis=1,
    )
    bands /= max(1e-18, np.percentile(bands.sum(axis=1), 95))
    # Relative log energy preserves spectral slope. Centered energy emphasizes
    # changes over time even when the microphone colors the spectrum.
    log = np.log(np.maximum(bands, 1e-8))
    if len(log) < FRAMES:
        log = np.pad(log, ((0, FRAMES - len(log)), (0, 0)), mode="reflect")
    starts = window_starts(len(log))
    crops = np.stack([log[i : i + FRAMES] for i in starts])
    dynamic = crops - np.median(crops, axis=1, keepdims=True)
    cnn = np.concatenate([np.clip(dynamic, -6, 7), crops], axis=2)

    broad = np.column_stack(
        [bands[:, :5].sum(1), bands[:, 5:9].sum(1), bands[:, 9:].sum(1), bands.sum(1)]
    )
    energy = np.log(np.maximum(np.column_stack([bands, broad]), 1e-8))
    low, mid, high = np.percentile(energy, [10, 50, 95], axis=0)
    # Compare the spectrum during louder low-frequency bursts and between them.
    primary = energy[:, -4] > high[-4] - 1.5
    background = energy[:, -4] <= mid[-4]
    burst = np.median(energy[primary], axis=0)
    quiet = np.median(energy[background], axis=0)
    z = (energy - energy.mean(0)) / np.maximum(energy.std(0), 1e-6)
    corr = z.T @ z / len(z)
    ac = signal.correlate(z[:, -1], z[:, -1], method="fft")[len(z) - 1 :] / len(z)
    periodicity = [np.max(ac[a:b]) for a, b in [(8, 20), (20, 40), (40, 75)]]
    stats = np.concatenate(
        [
            mid,
            high,
            high - low,
            high - mid,
            burst - quiet,
            quiet - low,
            np.abs(np.diff(energy, axis=0)).mean(0),
            corr[np.triu_indices(len(mid), 1)],
            periodicity,
        ]
    )
    return cnn.astype("float32"), stats.astype("float32")
