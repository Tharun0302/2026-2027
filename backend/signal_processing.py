"""Shared PCG pipeline. Scores describe acoustic evidence only."""

import math
import numpy as np
from scipy import signal, ndimage

VERSION = "pcg-1.1"
FS = 2000
BAND = (20, 400)


def suppress_hum(raw):
    """Subtract only a persistent, phase-coherent mains sinusoid at 50 or 60 Hz."""
    seconds = len(raw) // FS
    if seconds < 4:
        return raw, []
    blocks = raw[: seconds * FS].reshape(seconds, FS)
    # One-second blocks give exact 1 Hz bins. A burst near mains frequency
    # will generally lack a stable complex coefficient across blocks.
    spectrum = np.fft.rfft(blocks, axis=1) * (2 / FS)
    removed = []
    cleaned = raw
    for hz in (50, 60):
        line = spectrum[:, hz]
        center = np.median(line.real) + 1j * np.median(line.imag)
        neighbors = np.abs(spectrum[:, hz + np.array([-2, -1, 1, 2])])
        if abs(center) < max(1e-5, 5 * np.median(neighbors)):
            continue
        if np.mean(abs(line - center) < 0.35 * abs(center)) < 0.8:
            continue
        phase = 2 * np.pi * hz * np.arange(len(raw)) / FS
        cleaned = cleaned - (center.real * np.cos(phase) - center.imag * np.sin(phase))
        removed.append(hz)
    return cleaned, removed


def _recording_hum(raw):
    """Fit persistent mains lines without cutting a notch through nearby bursts."""
    seconds = len(raw) // FS
    if seconds < 4:
        return raw, []
    blocks = raw[: seconds * FS].reshape(seconds, FS)
    blocks = blocks - blocks.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(blocks, axis=1) * (2 / FS)
    times = np.arange(len(raw)) / FS
    cleaned, removed = raw, []
    for nominal in (50, 60):
        # Phase advances between consecutive seconds reveal small offsets
        # from the nominal frequency. Require a narrow, sustained line.
        line = spectrum[:, nominal]
        neighbors = abs(spectrum[:, nominal + np.array([-3, -2, 2, 3])])
        if np.median(abs(line)) < max(1e-5, 5 * np.median(neighbors)):
            continue
        slope = np.polyfit(np.arange(seconds), np.unwrap(np.angle(line)), 1)[0]
        offset = slope / (2 * np.pi)
        if abs(offset) > 0.2:
            continue
        width = FS // 10
        frames = raw[: len(raw) // width * width].reshape(-1, width)
        quietest = min(np.var(frames, axis=1).min(), np.var(raw[-width:]))
        for harmonic in (1, 2, 3):
            hz = (nominal + offset) * harmonic
            carrier = np.exp(2j * np.pi * hz * times)
            waves = carrier[: seconds * FS].reshape(seconds, FS)
            coeff = 2 * np.mean(blocks * waves.conj(), axis=1)
            center = np.median(coeff.real) + 1j * np.median(coeff.imag)
            nearby = abs(spectrum[:, nominal * harmonic + np.array([-3, -2, 2, 3])])
            stable = np.mean(abs(coeff - center) < 0.35 * abs(center))
            # Require support throughout, including the last partial second.
            # Subtracting a line across a dropout would add a tone to silence.
            tail = raw[-FS:]
            last = 2 * np.mean((tail - tail.mean()) * carrier[-FS:].conj())
            projection = (np.append(coeff, last) * center.conjugate()).real
            if (
                stable < 0.8
                or abs(center) < max(1e-5, 5 * np.median(nearby))
                or projection.min() < 0.5 * abs(center) ** 2
                or quietest < 0.05 * abs(center) ** 2
            ):
                if harmonic == 1:
                    break
                continue
            cleaned = cleaned - (center * carrier).real
            removed.append(round(float(hz), 3))
    return cleaned, removed


def _process(samples, rate, band, *, recording=False):
    divisor = math.gcd(rate, FS)
    raw = (
        signal.resample_poly(samples, FS // divisor, rate // divisor)
        if rate != FS
        else samples
    )
    sos = signal.butter(4, band, fs=FS, btype="bandpass", output="sos")
    # Preserve the exact preprocessing used to train the research weights.
    cleaned, removed = _recording_hum(raw) if recording else suppress_hum(raw)
    return raw, signal.sosfiltfilt(sos, cleaned), removed


def preprocess(samples, rate, band=BAND):
    return _process(samples, rate, band)[:2]


def power(x):
    return float(np.mean(x * x))


DETECTOR_VERSION = "cycles-2.0"


def trace(values, rate, max_points=10000):
    """Keep both extrema with their original sample times, including the final partial bin."""
    if len(values) <= max_points:
        indices = np.arange(len(values))
    else:
        width = math.ceil(2 * len(values) / max_points)
        full = len(values) // width
        blocks = values[: full * width].reshape(full, width)
        offset = np.arange(full) * width
        indices = [
            0,
            len(values) - 1,
            *(blocks.argmin(1) + offset),
            *(blocks.argmax(1) + offset),
        ]
        tail = values[full * width :]
        if len(tail):
            indices.extend([full * width + tail.argmin(), full * width + tail.argmax()])
        indices = np.unique(indices)
    return values[indices].round(9).tolist(), (indices / rate).round(8).tolist()


def assess(x, rate, graphs=True):
    _, pcg, removed = _process(x, rate, BAND)
    return _assess(x, rate, graphs, pcg, removed)


def assess_recording(x, rate, graphs=True):
    """Return the assessment and the full filtered signal for optional listening."""
    _, pcg, removed = _process(x, rate, BAND, recording=True)
    result = _assess(x, rate, graphs, pcg, removed)
    result["version"] = "pcg-recording-1.2"
    return result, pcg


def _assess(x, rate, graphs, pcg, removed):
    from .cycles import detect

    env = np.sqrt(np.maximum(0, ndimage.gaussian_filter1d(pcg**2, 30)))
    duration = len(x) / rate
    level = power(x)
    clipping = float(np.mean(abs(x) >= 0.995))
    # DC bias is not acoustic energy. Keep the original samples for display.
    ac_power = float(np.var(x))
    ratio = power(pcg) / max(ac_power, 1e-14)
    result = dict(
        version=VERSION,
        hum_removed_hz=removed,
        detector=DETECTOR_VERSION,
        duration=round(duration, 5),
        sample_rate=rate,
        sample_count=len(x),
        peak=round(float(abs(x).max()), 8),
        rms=round(level**0.5, 8),
        clipped=round(clipping, 6),
        band_fraction=round(ratio, 4),
        bpm=None,
        quality="retry",
        identifiable=False,
        events=[],
        model="Disabled for personal recordings",
    )
    if graphs:
        result["trace_times"] = {}
        # Legacy clients use step. New plots use independent sample timestamps.
        for name, values, frequency in [
            ("raw", x, rate),
            ("filtered", pcg, FS),
            ("envelope", env, FS),
        ]:
            result[name], result["trace_times"][name] = trace(values, frequency)
        result["step"] = duration / len(result["envelope"])

    def retry(reason):
        return dict(result, reason=reason)

    if duration < 6:
        return retry("Too short to check repeating cycles. Record for 30 seconds.")
    if ac_power < 1e-8 or power(pcg) < 1e-9:
        return retry(
            "Silent or very faint audio. Check the microphone opening and placement."
        )
    if clipping > 0.003:
        return retry("Audio is clipping. Reduce input gain or pressure and try again.")
    if ratio < 0.05:
        return retry(
            "Strong movement or background noise. Find a quieter spot and hold still."
        )
    floor, high = np.percentile(env, [30, 96])
    if high < 1.75 * floor:
        return retry(
            "No clear bursts above background sound. Keep still and avoid rubbing the microphone."
        )
    evidence, error = detect(env, pcg, FS, low_band_energy=ratio < 0.42)
    if error:
        return retry(error)
    for event in evidence["events"]:
        event["amplitude"] = float(env[round(event["t"] * FS)])
    result.update(
        **evidence,
        quality="usable",
        identifiable=True,
        reason="Repeating sound pairs detected. Timing and sound labels are estimates.",
    )
    return result
