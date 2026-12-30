"""Recompute held-out confusion matrices using the shipped inference path."""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from backend.signal_processing import assess, preprocess
from ml.predict import classify

dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("models")
report = json.loads((dest / "evaluation.json").read_text())
run = report["runs"][report["selected"]]
rows = json.loads(Path("data/manifest.json").read_text())
matrices = {key: np.zeros((2, 2), dtype=int) for key in ("test", "eligible_test")}
for row in rows:
    if row["split"] != "test" or not row["sqi"]:
        continue
    x, rate = sf.read(row["path"])
    answer = classify(preprocess(x, rate)[1], dest)
    index = (int(row["label"] == 1), int(answer["prediction"] == "abnormal"))
    matrices["test"][index] += 1
    if assess(x, rate, False)["identifiable"]:
        matrices["eligible_test"][index] += 1
for group, matrix in matrices.items():
    print(group, matrix.tolist())
    np.testing.assert_array_equal(matrix, run[group]["confusion"])
