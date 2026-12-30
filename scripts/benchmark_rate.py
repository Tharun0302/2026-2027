"""Measure acoustic cycle rate against hand-corrected PhysioNet S1 starts.
Reference annotations are read here only, never by the app or the detector.
"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json
import numpy as np
import soundfile as sf
from scipy.io import loadmat
from backend.signal_processing import assess, assess_recording


def reference(row):
    folder = Path("data/annotations/hand_corrected") / (
        "training-" + row["source"] + "_StateAns"
    )
    states = loadmat(folder / (row["key"] + "_StateAns.mat"), squeeze_me=True)[
        "state_ans"
    ]
    intervals = []
    # Compare complete annotated cycles only. Do not bridge a noise annotation.
    for i in range(len(states) - 4):
        if list(states[i : i + 5, 1]) == ["S1", "systole", "S2", "diastole", "S1"]:
            intervals.append((int(states[i + 4, 0]) - int(states[i, 0])) / 2000)
    if len(intervals) >= 4 and min(intervals) > 0:
        return float(60 / np.median(intervals))


def run(row, recording=False, add_hum=False):
    audio, rate = sf.read(row["path"])
    if not 6 <= len(audio) / rate <= 60:
        return
    ref = reference(row)
    if ref is None:
        return
    if add_hum:
        # Paired stress test. Both pipelines see the same contaminated samples.
        hz = 49.92 if int(row["key"][-1]) % 2 else 59.98
        phase = 2 * np.pi * hz * np.arange(len(audio)) / rate
        audio = audio * (0.006 / max(np.std(audio), 1e-9))
        audio += 0.014 * np.cos(phase) + 0.006 * np.sin(2 * phase)
    r = (
        assess_recording(audio, rate, False)[0]
        if recording
        else assess(audio, rate, False)
    )
    return dict(
        key=row["key"],
        source=row["source"],
        reference=ref,
        bpm=r["bpm"],
        reason=r["reason"],
        sqi=row["sqi"],
    )


def summary(rows):
    err = np.array(
        [abs(r["reference"] - r["bpm"]) for r in rows if r["bpm"] is not None]
    )
    return dict(
        eligible=len(rows),
        estimated=len(err),
        within5=int(sum(err <= 5)),
        over10=int(sum(err > 10)),
        mae=round(float(err.mean()), 2) if len(err) else None,
        median_error=round(float(np.median(err)), 2) if len(err) else None,
    )


if __name__ == "__main__":
    import argparse
    from functools import partial

    parser = argparse.ArgumentParser()
    parser.add_argument("name", nargs="?")
    parser.add_argument("--recording", action="store_true")
    parser.add_argument("--add-hum", action="store_true")
    args = parser.parse_args()
    name = args.name or ("recording" if args.recording else "current")
    if args.add_hum:
        name += "-added-hum"
    rows = json.loads(Path("data/manifest.json").read_text())
    with ThreadPoolExecutor(5) as pool:
        check = partial(run, recording=args.recording, add_hum=args.add_hum)
        results = [r for r in pool.map(check, rows) if r]
    out = dict(
        overall=summary(results),
        sources={
            s: summary([r for r in results if r["source"] == s]) for s in "abcdef"
        },
    )
    print(out, flush=True)
    print(Counter(r["reason"] for r in results).most_common(12))
    Path(f"data/rate-{name}.json").write_text(json.dumps(results))
    Path(f"docs/rate-{name}.json").write_text(json.dumps(out, indent=2))
