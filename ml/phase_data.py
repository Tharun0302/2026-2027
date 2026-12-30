"""Time-align supervision for the auxiliary cardiac-phase task on training clips only."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.io import loadmat

from backend.signal_processing import FS

from .acoustics import FRAMES, window_starts
from .cohort import circor, transform


def phase_targets(row):
    if row["split"] != "train":
        raise ValueError("Phase targets are restricted to training recordings")
    if row["source"] == "circor":
        from io import BytesIO

        info = sf.info(BytesIO(row["blob"]))
        intervals = [s.split() for s in row["annotations"] if s.strip()]
        starts = np.array([float(a) for a, _, _ in intervals])
        ends = np.array([float(b) for _, b, _ in intervals])
        states = np.array([int(c) for _, _, c in intervals])
    else:
        info = sf.info(row["path"])
        folder = Path("data/annotations/hand_corrected") / (
            "training-" + row["source"] + "_StateAns"
        )
        events = loadmat(folder / (row["key"] + "_StateAns.mat"), squeeze_me=True)[
            "state_ans"
        ]
        starts = (events[:, 0].astype(float) - 1) / FS
        ends = np.r_[starts[1:], info.duration]
        mapping = {"S1": 1, "systole": 2, "S2": 3, "diastole": 4}
        states = np.array([mapping.get(str(s), 0) for s in events[:, 1]])
    # Align phase labels to STFT frame centers, leaving padding and noise unlabelled.
    count = 1 + (int(np.ceil(info.frames * FS / info.samplerate)) - 100) // 40
    indices = window_starts(count)[:, None] + np.arange(FRAMES)
    t = (indices * 40 + 50) / FS
    event = np.searchsorted(starts, t, side="right") - 1
    valid = (indices < count) & (event >= 0) & (t < ends[event])
    return np.where(valid, states[event], 0).astype("int8")


def process(row):
    digest, usable, (windows, _) = transform(row)
    targets = (
        phase_targets(row)
        if row["split"] == "train"
        else np.zeros(windows.shape[:2], dtype="int8")
    )
    if windows.shape[:2] != targets.shape:
        raise ValueError(row["key"])
    return digest, usable, windows, targets


def build():
    rows = [r for r in json.loads(Path("data/manifest.json").read_text()) if r["sqi"]]
    if {r["split"] for r in rows} != {"train", "val", "test"}:
        raise ValueError("Import the full CinC 2016 archive before training")
    rows.extend(circor(Path("data/circor-1.0.3.zip")))
    records = []
    seen = set()
    with ThreadPoolExecutor(5) as pool:
        for row, (digest, ok, x, target) in zip(rows, pool.map(process, rows)):
            if digest in seen:
                if row["source"] == "circor":
                    continue
                raise ValueError("Duplicate recording " + row["key"])
            seen.add(digest)
            records.append(
                (
                    row["key"],
                    row["source"],
                    row["split"],
                    int(row["label"] == 1),
                    ok,
                    x,
                    target,
                )
            )
            if len(records) % 500 == 0:
                print(len(records), flush=True)
    keys, sites, splits, y, ok, windows, phases = zip(*records)
    return {
        "keys": np.asarray(keys),
        "sites": np.asarray(sites),
        "splits": np.asarray(splits),
        "y": np.asarray(y),
        "ok": np.asarray(ok),
        "windows": np.concatenate(windows),
        "phase": np.concatenate(phases),
        "ids": np.repeat(np.arange(len(records)), list(map(len, windows))),
    }


if __name__ == "__main__":
    data = build()
    print(data["windows"].shape, np.bincount(data["phase"].ravel()))
    np.savez("data/phase-dev.npz", **data)
