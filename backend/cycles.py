"""Independent timing checks on overlapping PCG segments. No reference inputs."""

import numpy as np
from scipy import signal


def segment(env, fs):
    # Center and limit outliers for correlation only. Keep the plotted signal intact.
    floor, high = np.percentile(env, [30, 96])
    if high < 2.1 * floor or high < 1.0e-5:
        return
    scaled = np.maximum((env - floor) / (high - floor), 0)
    decimation = fs // 200
    trace = np.minimum(scaled[::decimation], 1.35)
    trace = trace - trace.mean()
    corr = signal.correlate(trace, trace, mode="full", method="fft")[len(trace) - 1 :]
    corr = corr[: int(1.65 * 200)] / max(corr[0], 1.0e-10)
    peaks = signal.find_peaks(corr, height=0.34, prominence=0.14)[0]
    lags = peaks[(peaks >= 78) & (peaks <= 310)]
    if not len(lags):
        return
    lag = int(lags[np.argmax(corr[lags])])
    # Reject a similar second repetition at half the selected cycle length.
    half = peaks[abs(peaks - lag / 2) < lag * 0.055]
    if len(half) and corr[half].max() > 0.80 * corr[lag]:
        return
    period = lag * decimation
    p, properties = signal.find_peaks(
        scaled, height=0.14, prominence=0.11, distance=int(0.13 * fs)
    )
    if len(p) < 8:
        return
    # Match S1 -> S2 -> next S1 independently. A dropout cannot flip all later pairs.
    triples = []
    for i, a in enumerate(p[:-2]):
        end = i + 2 + np.argmin(abs(p[i + 2 :] - a - period))
        length = p[end] - a
        if abs(length - period) > 0.115 * period:
            continue
        # A full cycle should not contain two other strong pairs.
        if end - i > 3:
            continue
        mid = i + 1 + np.argmax(properties["prominences"][i + 1 : end])
        gap = p[mid] - a
        if not (0.145 * fs <= gap <= 0.46 * fs and length - 2 * gap > 0.055 * fs):
            continue
        if min(scaled[a], scaled[p[end]]) < 0.30:
            continue
        triples.append((a, p[mid], p[end]))
    if len(triples) < 3:
        return
    matches = np.array(triples)
    gaps = matches[:, 1] - matches[:, 0]
    matches = matches[abs(gaps - np.median(gaps)) < 0.06 * fs]
    if len(matches) < 3:
        return
    # Reject overlapping or conflicting assignments instead of filling in guessed events.
    if np.any(matches[1:, 0] < matches[:-1, 2]):
        return
    lengths = matches[:, 2] - matches[:, 0]
    if lengths.sum() < 0.55 * len(env):
        return
    if np.median(abs(lengths - np.median(lengths))) > 0.06 * period:
        return
    return matches, float(corr[lag])


def detect(env, pcg, fs, low_band_energy=False):
    n = len(env)
    width = min(n, 10 * fs)
    starts = np.linspace(
        0, n - width, 1 + int(np.ceil((n - width) / (5 * fs))), dtype=int
    )
    found = []
    for start in starts:
        check = segment(env[start : start + width], fs)
        if check is not None:
            matches, correlation = check
            found.append((matches + start, correlation))
    if low_band_energy:
        found = [pair for pair in found if pair[1] >= 0.49]
    if not found or len(found) < len(starts) * 0.55:
        return (
            None,
            "Too few consistent sound pairs. Hold still, avoid rubbing the microphone and record for 30 seconds.",
        )
    periods = np.array([np.median(m[:, 2] - m[:, 0]) for m, _ in found])
    if np.ptp(periods) > 0.16 * np.median(periods):
        return (
            None,
            "Different sections suggest conflicting rates. Try another recording in a quiet room.",
        )
    # Merge overlapping windows at actual peak positions, never generate a regular grid.
    matches = np.unique(np.vstack([m for m, _ in found]), axis=0)
    # When two windows see the same cycle but disagree on an interior event,
    # exclude the disputed cycle instead of reporting either event.
    overlap = np.flatnonzero(matches[1:, 0] < matches[:-1, 2])
    if len(overlap):
        matches = np.delete(matches, np.unique(np.r_[overlap, overlap + 1]), axis=0)
    if len(matches) < 4:
        return None, "Too few complete cycles. Try a longer recording."
    if np.any(matches[1:, 0] < matches[:-1, 2]):
        return (
            None,
            "The sound pairs overlap. Try another recording with less movement.",
        )
    periods = matches[:, 2] - matches[:, 0]
    if periods.sum() < 0.56 * n or np.max(
        abs(periods - np.median(periods))
    ) > 0.21 * np.median(periods):
        return (
            None,
            "Cycle timing is inconsistent. Keep the microphone steady and try again.",
        )
    a = np.unique(matches[:, [0, 2]])
    b = matches[:, 1]

    # A mechanical tone can have two apparent pulses. Check spectral concentration
    # and reject indistinguishable repeated bursts, even at changing volume.
    def spectra(points):
        width = int(0.12 * fs)
        starts = np.clip(points - width // 2, 0, n - width)
        bursts = pcg[starts[:, None] + np.arange(width)] * np.hanning(width)
        power = abs(np.fft.rfft(bursts, axis=1)) ** 2
        return np.median(
            power / np.maximum(power.sum(axis=1, keepdims=True), 1e-18), axis=0
        )

    sa, sb = spectra(a), spectra(b)
    same_band = abs(int(sa.argmax()) - int(sb.argmax())) <= 1
    similarity = float(
        np.dot(sa, sb) / max(np.linalg.norm(sa) * np.linalg.norm(sb), 1e-14)
    )
    if (same_band and min(sa.max(), sb.max()) > 0.33) or similarity > 0.992:
        return (
            None,
            "Bursts sound too similar to a repeated tone. Turn off music or nearby equipment and retry.",
        )
    strength = np.median(env[a]) / np.median(env[b])
    # Fast pairs with only a weak secondary burst can also be two primary
    # sounds with small intervening echoes. Abstain in this ambiguous case.
    if np.median(periods) < 0.55 * fs and max(strength, 1 / strength) > 2.5:
        return (
            None,
            "Possible double counting. The weaker sounds may be echoes. Record again in a quiet room.",
        )
    if max(strength, 1 / strength) > 8:
        return (
            None,
            "One sound in each pair is too faint. Adjust the phone position and try again.",
        )
    alternating = [np.median(env[a[k::2]]) for k in (0, 1)]
    if max(alternating) > 2 * min(alternating):
        return (
            None,
            "Possible half-rate ambiguity. Try another recording in a quiet room.",
        )
    events = sorted(
        [
            dict(t=float(i / fs), kind=kind)
            for points, kind in [(a, "S1"), (b, "S2")]
            for i in points
        ],
        key=lambda e: e["t"],
    )
    period = float(np.median(periods) / fs)
    return dict(
        bpm=round(60 / period, 1),
        events=events,
        cycles=len(matches),
        median_interval=round(period, 5),
        matched_seconds=round(float(periods.sum() / fs), 3),
        windows_used=len(found),
        windows_total=len(starts),
    ), None
