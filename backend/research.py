import json
import os
import subprocess
from pathlib import Path
from threading import BoundedSemaphore

import numpy as np
import soundfile as sf
from fastapi import APIRouter, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from scipy.signal import spectrogram

from .audio import decode, read_audio
from .signal_processing import VERSION, assess, preprocess

router = APIRouter(prefix="/research")
model = Path("models/evaluation.json")
manifest = Path("data/manifest.json")
python = Path(os.getenv("ML_PYTHON", ".venv-ml/Scripts/python.exe"))
slot = BoundedSemaphore(1)


def samples():
    if not manifest.exists():
        return {}
    return {
        r["key"]: r for r in json.loads(manifest.read_text()) if r["split"] == "test"
    }


def sample(key):
    row = samples().get(key)
    if not row or not Path(row["path"]).is_file():
        raise HTTPException(404, "Unknown held-out recording.")
    return row


def configured():
    if not (model.exists() and python.exists()):
        return None
    required = {
        "cnn": ("cnn.keras", "acoustic.npz"),
        "cnn-gru": ("cnn-gru.keras", "acoustic.npz"),
        "adapted": ("adapted.keras", "acoustic.npz"),
        "phase-spectrum": ("phase-spectrum.keras", "acoustic.npz"),
        "phase-dynamic": ("phase-dynamic.keras", "acoustic.npz"),
        "refined-spectrum": ("refined-spectrum.keras", "acoustic.npz"),
        "refined-dynamic": ("refined-dynamic.keras", "acoustic.npz"),
        "specialist": ("specialist.keras", "acoustic.npz"),
        "contrast": ("contrast.npz",),
        "trees": ("trees.npz",),
        "svm": ("svm.npz",),
    }
    try:
        info = json.loads(model.read_text())
        if (
            info["version"] not in ("pcg-v3", "pcg-v4","pcg-v5")
            or info["preprocessing"] != VERSION
        ):
            return None
        parts = info["components"][info["selected"]]
        if info["version"]=="pcg-v5":
            weights=info["weights"][info["selected"]]
            if (info["method"] not in ("adjusted","mean","logit")
                or set(weights)!=set(parts) or "contrast" not in parts or len(parts)<2
                or not all(0 < v < 100 for v in weights.values())):
                return None
        if not parts or not all(
            (model.parent / path).is_file() for name in parts for path in required[name]
        ):
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return info


@router.get("")
def catalogue():
    info = configured()
    eligible = Path("models/eligible.npy")
    keys = set(np.load(eligible)) if eligible.exists() else set()
    return {
        "samples": sorted(samples(), key=lambda k: (k not in keys, k)),
        "evaluation": info,
    }


@router.get("/{key}/audio")
def listen(key: str):
    return FileResponse(sample(key)["path"], media_type="audio/wav")


@router.get("/{key}")
def details(key: str):
    row = sample(key)
    x, fs = sf.read(row["path"])
    result = assess(x, fs)
    frequencies, _, energy = spectrogram(x, fs, nperseg=256, noverlap=192)
    db = 10 * np.log10(energy[frequencies <= 500] + 1e-14)
    thin = max(1, int(np.ceil(db.shape[1] / 600)))
    result["spectrum"] = (
        np.clip(255 + (db[:, ::thin] - db.max()) * 4, 0, 255).astype("uint8").tolist()
    )
    result.update(
        reference="abnormal" if row["label"] == 1 else "normal",
        sqi=row["sqi"],
        model="Research sample only",
    )
    return result


@router.post("/{key}/predict")
def predict(key: str):
    """Run a held-out reference sample by ID."""
    sample(key)
    return run_model(key)


@router.post("/study")
async def study(file: UploadFile, consent: bool = Form(...)):
    """Temporary, explicitly consented research audio. Never save or train on it."""
    if not consent:
        raise HTTPException(403, "Confirm permission to process this study recording.")
    return await run_in_threadpool(analyse_study, await read_audio(file))


def analyse_study(blob):
    x, fs, _ = decode(blob)
    result = assess(x, fs)
    result.update(model="Study audio only", prediction=None)
    if result["identifiable"]:
        pcg = preprocess(x, fs)[1].astype("<f4")
        answer = run_model("--study", pcg.tobytes())
        result["prediction"] = answer["prediction"]
    return result


def run_model(key, audio=None):
    if not configured():
        raise HTTPException(503, "Model not configured")
    if not slot.acquire(False):
        raise HTTPException(429, "Model busy. Retry in a moment.")
    try:
        run = subprocess.run(
            [str(python), "-m", "ml.predict", key],
            capture_output=True,
            input=audio,
            check=True,
            timeout=90,
        )
        return json.loads(run.stdout.splitlines()[-1])
    except (subprocess.SubprocessError, OSError, ValueError, IndexError):
        raise HTTPException(
            503, "Model unavailable. Verify the ML environment and artifacts."
        )
    finally:
        slot.release()
