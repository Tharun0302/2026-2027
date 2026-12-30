"""Bundle an explicit allowlist, never private databases or recordings."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import numpy as np
import soundfile as sf
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.signal_processing import assess

dest = Path("CardioSense.zip")
include = [
    "README.md",
    "PROGRESS.md",
    ".gitignore",
    ".env.example",
    "alembic.ini",
    "package.json",
    "package-lock.json",
    "Start-CardioSense.cmd",
    "playwright.config.ts",
    "docs/*.md",
    "docs/*.json",
    "backend/**/*.py",
    "backend/requirements.*",
    "backend/runtime.in",
    "tests/*.ts",
    "tests/*.py",
    "frontend/src/*.ts",
    "frontend/src/*.tsx",
    "frontend/src/style.css",
    "frontend/public/pcm.js",
    "frontend/index.html",
    "frontend/tsconfig.json",
    "frontend/vite.config.ts",
    "frontend/dist/index.html",
    "frontend/dist/pcm.js",
    "frontend/dist/assets/*",
    "ml/*.py",
    "ml/requirements.*",
    "ml/CardioSense.ipynb",
    "scripts/*.py",
    "scripts/fetch.ps1",
    "models/cnn.keras",
    "models/cnn-gru.keras",
    "models/acoustic.npz",
    "models/svm.npz",
    "models/trees.npz",
    "models/eligible.npy",
    "models/evaluation.json",
]
version=json.loads(Path("models/evaluation.json").read_text())["version"]
if version in ("pcg-v4","pcg-v5"):
    include.extend(["models/phase-spectrum.keras", "models/phase-dynamic.keras", "models/adapted.keras"])
if version=="pcg-v5":
    include.extend(["models/refined-spectrum.keras","models/refined-dynamic.keras","models/specialist.keras","models/contrast.npz"])


def eligible(row):
    if row["split"] != "test" or not row["sqi"]:
        return False
    x, rate = sf.read(row["path"])
    return assess(x, rate, graphs=False)["identifiable"]


rows = [r for r in json.loads(Path("data/manifest.json").read_text()) if eligible(r)]
assert rows
np.save("models/eligible.npy", np.array([row["key"] for row in rows]))
rows = rows[:32]
assert rows and all(
    r["path"] == "data/training-a/" + r["key"] + ".wav" and r["key"][1:].isdigit()
    for r in rows
)
with ZipFile(dest, "w", ZIP_DEFLATED) as z:
    for pattern in include:
        matches = list(Path(".").glob(pattern))
        if not matches:
            raise FileNotFoundError(pattern)
        for path in matches:
            if path.is_file():
                z.write(path)
    z.writestr("data/manifest.json", json.dumps(rows))
    for r in rows:
        z.write(r["path"])
with ZipFile(dest) as z:
    assert z.testzip() is None
    assert not [n for n in z.namelist() if n.endswith((".db", ".env", ".pem", ".log"))]
    print(
        len(rows),
        "public samples;",
        len(z.namelist()),
        "files;",
        dest.stat().st_size,
        "bytes",
    )
