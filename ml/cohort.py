"""Training-only CirCor supplement and recording-level feature extraction."""

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from backend.signal_processing import VERSION, assess, preprocess

from .acoustics import extract

ROOT = "the-circor-digiscope-phonocardiogram-dataset-1.0.3/"


def circor(archive):
    """Require agreement between the outcome and the site-level murmur annotation."""
    with ZipFile(archive) as z:
        hashes = {
            name: digest
            for digest, name in (
                line.split()
                for line in z.read(ROOT + "SHA256SUMS.txt").decode().splitlines()
            )
        }

        def read(name):
            blob = z.read(ROOT + name)
            if sha256(blob).hexdigest() != hashes[name]:
                raise ValueError("Corrupt archive member " + name)
            return blob

        subjects = {
            r["Patient ID"]: r
            for r in csv.DictReader(StringIO(read("training_data.csv").decode()))
        }
        for name in sorted(hashes):
            if not name.endswith(".wav"):
                continue
            key = Path(name).stem
            pid, site = key.split("_")[:2]
            row = subjects[pid]
            if row["Outcome"] == "Normal" and row["Murmur"] == "Absent":
                label = -1
            elif (
                row["Outcome"] == "Abnormal"
                and row["Murmur"] == "Present"
                and site in row["Murmur locations"].split("+")
            ):
                label = 1
            else:
                continue
            annotations = read(name[:-3] + "tsv").decode().splitlines()
            seconds = sum(
                float(b) - float(a)
                for a, b, state in (
                    line.split() for line in annotations if line.strip()
                )
                if int(state) in (1, 2, 3, 4)
            )
            if seconds < 5:
                continue
            yield {
                "key": "circor-" + key,
                "source": "circor",
                "label": label,
                "split": "train",
                "blob": read(name),
                "annotations": annotations,
            }


def transform(row):
    x, fs = sf.read(BytesIO(row["blob"]) if "blob" in row else row["path"])
    if x.ndim != 1 or fs < 2000 or not np.isfinite(x).all():
        raise ValueError(row["key"])
    raw, pcg = preprocess(x, fs)
    digest = sha256(np.rint(raw * 32768).astype("<i4").tobytes()).hexdigest()
    usable = row["split"] == "test" and assess(x, fs, False)["identifiable"]
    return digest, usable, extract(pcg)


def prepare(extra):
    rows = json.loads(Path("data/manifest.json").read_text())
    original = [row for row in rows if row["sqi"]]
    if {r["split"] for r in original} != {"train", "val", "test"}:
        raise ValueError("Import the complete 2016 training archive first")
    seen, dataset = set(), []

    def add(records):
        with ThreadPoolExecutor(5) as pool:
            for row, (digest, usable, (windows, stats)) in zip(
                records, pool.map(transform, records)
            ):
                if digest in seen:
                    if row["source"] == "circor":
                        continue
                    raise ValueError("Duplicate waveform in primary data")
                seen.add(digest)
                dataset.append(
                    (
                        row["key"],
                        row["source"],
                        row["split"],
                        int(row["label"] == 1),
                        usable,
                        windows,
                        stats,
                    )
                )
                if len(dataset) % 500 == 0:
                    print("Extracted", len(dataset), flush=True)

    add(original)
    if extra:
        add(list(circor(Path("data/circor-1.0.3.zip"))))
    keys, sites, splits, labels, ok, windows, stats = zip(*dataset)
    print("Total", len(dataset), flush=True)
    return {
        "keys": np.asarray(keys),
        "sites": np.asarray(sites),
        "splits": np.asarray(splits),
        "y": np.asarray(labels),
        "ok": np.asarray(ok),
        "windows": np.concatenate(windows),
        "ids": np.repeat(np.arange(len(dataset)), list(map(len, windows))),
        "stats": np.stack(stats),
        "preprocessing": VERSION,
    }
