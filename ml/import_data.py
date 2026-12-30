"""Build an audited recording-level manifest from the official 2016 archives."""

from pathlib import Path
from collections import Counter
import json, csv, hashlib, re
import soundfile as sf

root = Path("data")


def labels(path):
    result = {}
    with path.open(encoding="utf-8-sig") as fp:
        for row in csv.reader(fp):
            if not row:
                continue
            key = row[0].strip()
            assert key not in result and re.fullmatch("[a-f][0-9]+", key), row
            entry = list(map(int, row[1:]))
            assert entry[0] in (-1, 1) and (len(entry) == 1 or entry[1] in (0, 1)), row
            result[key] = entry
    return result


def prepare():
    rows = []
    hashes = {}
    excluded = []
    discrepancies = []
    for source in "abcdef":
        name = "training-" + source
        folder = next(
            (d for d in (root / name, root / "training" / name) if d.is_dir()), None
        )
        if not folder:
            raise RuntimeError("Missing " + name)
        old = labels(folder / "REFERENCE.csv")
        new = labels(root / "annotations" / "updated" / name / "REFERENCE_withSQI.csv")
        waves = {p.stem: p for p in folder.glob("*.wav")}
        print(
            name,
            len(waves),
            len(old),
            len(new),
            Counter(tuple(x) for x in new.values()),
        )
        assert waves.keys() == old.keys(), set(waves) ^ set(old)
        if new.keys() != waves.keys():
            discrepancies.append(
                dict(
                    source=source,
                    missing=sorted(waves.keys() - new.keys()),
                    extra=sorted(new.keys() - waves.keys()),
                )
            )
        for key, path in sorted(waves.items()):
            original = old[key][0]
            if key not in new:
                excluded.append([key, "missing updated annotation"])
                continue
            label, sqi = new[key]
            sound = sf.info(path)
            assert (
                sound.channels == 1 and sound.samplerate == 2000 and sound.frames > 0
            ), key
            checksum = hashlib.sha256(
                sf.read(path, dtype="int16")[0].tobytes()
            ).hexdigest()
            if checksum in hashes:
                excluded.append([key, "duplicate of " + hashes[checksum]])
                continue
            hashes[checksum] = key
            rows.append(
                dict(
                    key=key,
                    path=path.as_posix(),
                    source=source,
                    original=original,
                    label=label,
                    sqi=sqi,
                    split={"a": "test", "b": "val"}.get(source, "train"),
                )
            )
    print(
        "Excluded", len(excluded), excluded[:6], "Label gaps", str(discrepancies)[:300]
    )
    print("Total", len(rows), Counter((r["split"], r["label"]) for r in rows))
    patient_file = root / "patients.csv"
    if patient_file.exists():
        from sklearn.model_selection import GroupShuffleSplit

        with patient_file.open() as fp:
            patients = {r["key"]: r["patient"] for r in csv.DictReader(fp)}

        def split(items, proportion):
            groups = [patients[r["key"]] for r in items]
            assert all(groups)
            a, b = next(
                GroupShuffleSplit(
                    n_splits=1, test_size=proportion, random_state=42
                ).split(items, groups=groups)
            )
            return [[items[i] for i in ids] for ids in (a, b)]

        train, other = split(rows, 0.30)
        val, test = split(other, 0.50)
        for name, items in [("train", train), ("val", val), ("test", test)]:
            for r in items:
                r["split"] = name
    for part in ("train", "val", "test"):
        assert {r["label"] for r in rows if r["split"] == part and r["sqi"]} == {-1, 1}
    (root / "audit.json").write_text(
        json.dumps(
            dict(
                excluded=excluded,
                discrepancies=discrepancies,
                patient_map=patient_file.exists(),
            ),
            indent=2,
        )
    )
    (root / "manifest.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    prepare()
