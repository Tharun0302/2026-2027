import numpy as np
import soundfile as sf
from functools import lru_cache
from scipy import signal
from backend.signal_processing import preprocess, FS


@lru_cache
def mel():
    from librosa.filters import mel as matrix

    return matrix(sr=FS, n_fft=256, n_mels=32, fmin=0, fmax=1000)


def windows(x):
    # Cover beginning, middle and end without over-weighting long recordings.
    n = 4 * FS
    a = np.pad(x, (0, max(n - len(x), 0)))
    out = []
    for start in np.unique(np.linspace(0, len(a) - n, 3, dtype=int)):
        w = a[start : start + n]
        w = w / max(1.0e-6, np.max(abs(w)))
        _, _, s = signal.stft(w, fs=FS, nperseg=128, noverlap=48, nfft=256)
        energy = np.einsum("mf,ft->mt", mel(), abs(s) ** 2)
        out.append(np.log(1e-9 + energy).T)
    return np.asarray(out, dtype=np.float32)[..., None]


def load(row):
    x, rate = sf.read(row["path"])
    return preprocess(x, rate)


def remove_channel_bias(x):
    # Suppress fixed microphone coloration without fitting to held-out populations.
    return x - x.mean(axis=1, keepdims=True)
