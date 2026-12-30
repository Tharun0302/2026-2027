import io
import numpy as np
import soundfile as sf
import pytest
from fastapi import HTTPException
from backend.audio import decode
from backend.signal_processing import assess, assess_recording, preprocess


def cycles(rate=75, fs=2000):
    t = np.arange(12 * fs) / fs
    x = np.zeros_like(t)
    for i in np.arange(0.16, 11.9, 60 / rate):
        for offset, freq, amp in [(0, 55, 0.4), (0.245, 92, 0.27)]:
            x += (
                amp
                * np.sin(2 * np.pi * freq * t)
                * np.exp(-(((t - i - offset) / 0.035) ** 2))
            )
    return x


def clip(x, fs=2000):
    out = io.BytesIO()
    sf.write(out, x, fs, format="WAV")
    return out.getvalue()


@pytest.mark.parametrize("rate", [60, 75, 90, 100])
def test_synthetic_pairs(rate):
    x, fs, _ = decode(clip(cycles(rate)))
    r = assess(x, fs)
    assert r["bpm"] != 150
    assert r["bpm"] == pytest.approx(rate, abs=0.5), r["reason"]
    assert len(r["events"]) >= 10


def test_reject():
    t = np.arange(24000) / 2000
    tone = np.sin(2 * np.pi * 60 * t) * 0.5
    for x in [
        t * 0,
        tone,
        tone * (t % 0.7 < 0.08),
        np.sign(tone),
        np.random.default_rng(2).normal(0, 0.1, len(t)),
        cycles() * 0.00001,
    ]:
        r = assess(x, 2000)
        assert r["bpm"] is None and not r["events"]
    for blob in [b"RIFF0000WAVE123", b"broken", clip(np.zeros(124000))]:
        with pytest.raises(HTTPException):
            decode(blob)


def test_filter():
    t = np.arange(4000) / 2000
    for f in (7, 80, 780):
        x = np.sin(2 * np.pi * f * t)
        a, b = preprocess(x, 2000)
        assert np.allclose(a, x)
        assert (np.std(b[250:-250]) > 0.65) == (f == 80)


@pytest.mark.parametrize("hz", [50, 60])
def test_steady_mains_removal(hz):
    clean = cycles()
    t = np.arange(len(clean)) / 2000
    noisy = clean + 0.19 * np.sin(2 * np.pi * hz * t + 0.8)
    original = noisy.copy()
    raw, filtered = preprocess(noisy, 2000)
    assert np.array_equal(raw, original)
    assert np.std(filtered - preprocess(clean, 2000)[1]) < 0.02
    result = assess(noisy, 2000)
    assert result["hum_removed_hz"] == [hz]
    assert result["bpm"] == pytest.approx(75, abs=0.5)
    transient = clean + 0.19 * np.sin(2 * np.pi * hz * t) * (t < 3)
    assert not assess(transient, 2000)["hum_removed_hz"]


def test_gain_invariant_acoustic_features():
    from ml.acoustics import extract

    x = cycles()
    windows, stats = extract(x)
    quiet, quiet_stats = extract(x * 0.02)
    assert len(windows) > 1 and windows.shape[1:] == (250, 26)
    np.testing.assert_allclose(windows, quiet, atol=1e-5)
    np.testing.assert_allclose(stats, quiet_stats, atol=1e-5)
    for values in extract(np.zeros(4000)):
        assert np.isfinite(values).all()


@pytest.mark.parametrize("hz", [49.92, 50, 59.98, 60])
def test_microphone_hum_and_harmonics(hz):
    fs = 48000
    t = np.arange(12 * fs) / fs
    x = cycles(fs=fs) * 0.04
    hum = 0.01 * np.cos(2 * np.pi * hz * t) + 0.006 * np.sin(4 * np.pi * hz * t)
    noisy = x + hum + 0.004 * np.sin(2 * np.pi * 5200 * t)
    original = noisy.copy()
    result, pcg = assess_recording(noisy, fs)
    assert np.array_equal(original, noisy)
    assert result["hum_removed_hz"] == pytest.approx([hz, 2 * hz], abs=0.01)
    assert np.std(pcg - preprocess(x, fs)[1]) < 0.001
    assert result["bpm"] == pytest.approx(75, abs=0.5)
    for event in result["events"]:
        offset = 0 if event["kind"] == "S1" else 0.245
        assert min(abs(event["t"] - np.arange(0.16, 12, 0.8) - offset)) < 0.012
    assert assess_recording(hum, fs, False)[0]["bpm"] is None


def test_recording_rejects_unreliable_audio_and_preserves_bursts():
    x = cycles()
    t = np.arange(len(x)) / 2000
    transient = x + (t < 3) * 0.19 * np.sin(2 * np.pi * 50 * t)
    result, pcg = assess_recording(transient, 2000)
    assert not result["hum_removed_hz"]
    np.testing.assert_allclose(pcg, preprocess(transient, 2000)[1])
    for gap in ((t > 5.1) & (t < 5.4), t > 10):
        interrupted = 0.02 * np.sin(2 * np.pi * 49.92 * t)
        interrupted[gap] = 0
        result, filtered = assess_recording(interrupted, 2000)
        assert not result["hum_removed_hz"]
        assert abs(filtered[gap][200:-200]).max() < 1e-4
    for bad in (
        x * 0,
        x * 0.00001,
        np.clip(x * 8, -1, 1),
        np.random.default_rng(4).normal(size=len(x)) * 0.1,
    ):
        result, _ = assess_recording(bad, 2000)
        assert result["bpm"] is None and not result["events"]


def test_phase_supervision_only_on_training_audio():
    from ml.phase_data import phase_targets

    study = {
        "source": "circor",
        "blob": clip(np.zeros(4000)),
        "annotations": ["0 0.1 1", "0.1 0.3 2", "0.4 0.5 3", "0.5 2 4"],
    }
    for split in ("val", "test"):
        with pytest.raises(ValueError):
            phase_targets(dict(study, split=split))
    phases = phase_targets(dict(study, split="train"))
    assert phases.shape == (1, 250)
    # Neither the gap in the annotation nor reflected padding contributes loss.
    assert phases[0, [0, 6, 16, 20, 40, 150]].tolist() == [1, 2, 0, 3, 4, 0]


@pytest.mark.parametrize(
    "suffix,codec,mime",
    [("webm", "libopus", "audio/webm"), ("m4a", "aac", "audio/mp4")],
)
def test_browser_formats(tmp_path, suffix, codec, mime):
    import subprocess

    path = tmp_path / ("test." + suffix)
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-c:a", codec, str(path)],
        input=clip(cycles(75, 48000), 48000),
        check=True,
    )
    x, fs, kind = decode(path.read_bytes())
    assert kind == mime and assess(x, fs)["bpm"] == pytest.approx(75, abs=0.5)


def test_missing_decoder(monkeypatch):
    monkeypatch.setenv("FFMPEG", "unavailable-ffmpeg-test")
    with pytest.raises(HTTPException) as error:
        decode(clip(cycles()))
    assert error.value.status_code == 503


def test_dropouts_noise_and_dc():
    x = cycles()
    x[8200:9350] = 0
    x += np.random.default_rng(15).normal(0, 0.012, len(x)) + 0.17
    r = assess(x, 2000)
    assert r["bpm"] == pytest.approx(75, abs=1), r["reason"]
    assert r["cycles"] >= 8
    assert all(not 4.15 < e["t"] < 4.6 for e in r["events"])
    assert r["matched_seconds"] < r["duration"]


def test_alternating_tone_and_conflicts():
    t = np.arange(24000) / 2000
    bursts = np.exp(-(((t % 0.8 - 0.16) / 0.035) ** 2)) + 0.6 * np.exp(
        -(((t % 0.8 - 0.405) / 0.035) ** 2)
    )
    signals = [
        0.4 * np.sin(2 * np.pi * 55 * t) * bursts,
        np.concatenate((cycles(60), cycles(95))),
        np.ones_like(t) * 0.12,
    ]
    for x in signals:
        result = assess(x, 2000)
        assert result["bpm"] is None and not result["events"]


def test_signed_peak_timestamps_and_native_band():
    fs = 48000
    x = np.zeros(8 * fs)
    x[144009:144011] = [-0.8, 0.55]
    x[288000:312000] = 0.3 * np.sin(2 * np.pi * 5000 * np.arange(24000) / fs)
    result = assess(x, fs)
    raw = np.array(result["raw"])
    times = np.array(result["trace_times"]["raw"])
    assert np.all(np.diff(times) > 0)
    assert np.array_equal(x[np.rint(times * fs).astype(int)].round(9), raw)
    assert raw.min() == -0.8 and raw.max() == 0.55
    assert np.max(np.abs(raw[(times > 6.1) & (times < 6.4)])) > 0.29
    for key in ["filtered", "envelope"]:
        times = np.array(result["trace_times"][key])
        assert (
            np.max(np.abs(np.array(result[key])[(times > 6.1) & (times < 6.4)])) < 0.001
        )
    assert result["bpm"] is None
