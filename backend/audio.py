import base64
import io
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import HTTPException, UploadFile
from scipy import signal

from .signal_processing import FS

LIMIT = 15 * 1024 * 1024


def listening_wav(pcg, usable):
    """Make a temporary copy from all samples, never the downsampled chart."""
    # Use a common playback rate. A single gain preserves relative levels
    # and timing. Avoid boosting rejected recordings or peaks above -6 dBFS.
    audio = signal.resample_poly(pcg, 8000, FS)
    gain = min(64 if usable else 1, 0.5 / max(float(abs(audio).max()), 1e-9))
    output = io.BytesIO()
    sf.write(output, audio * gain, 8000, format="WAV", subtype="PCM_16")
    return base64.b64encode(output.getvalue()).decode("ascii")


async def read_audio(file: UploadFile):
    blob = await file.read(LIMIT + 1)
    if len(blob) > LIMIT:
        raise HTTPException(413, "Choose a file smaller than 15 MB.")
    return blob


def decode(blob):
    if blob[:4] == b"RIFF" and blob[8:12] == b"WAVE":
        mime = "audio/wav"
    elif blob[:4] == bytes.fromhex("1a45dfa3"):
        mime = "audio/webm"
    elif blob[4:8] == b"ftyp":
        mime = "audio/mp4"
    else:
        raise HTTPException(422, "Choose a WAV, WebM/Opus or MP4/AAC audio file.")
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "input", Path(tmp) / "mono.wav"
        src.write_bytes(blob)
        try:
            subprocess.run(
                [
                    os.getenv("FFMPEG", "ffmpeg"),
                    "-nostdin",
                    "-v",
                    "error",
                    "-xerror",
                    "-protocol_whitelist",
                    "file",
                    "-format_whitelist",
                    "wav,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2",
                    "-threads",
                    "1",
                    "-i",
                    str(src),
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-t",
                    "60.2",
                    "-fs",
                    "48000000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_f32le",
                    str(out),
                ],
                timeout=14,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            info = sf.info(out)
            if not (
                2000 <= info.samplerate <= 192000
                and 0.1 <= info.duration <= 60.001
                and info.channels == 1
            ):
                raise HTTPException(422, "Use 0.1 to 60 seconds of audio at 2–192 kHz.")
            x, rate = sf.read(out)
            if not np.isfinite(x).all() or abs(x).max() > 10:
                raise ValueError()
            return x, rate, mime
        except FileNotFoundError:
            raise HTTPException(
                503, "Decoder missing. Install FFmpeg on the server and retry."
            )
        except subprocess.TimeoutExpired:
            raise HTTPException(422, "Decoding timed out. Try a shorter WAV file.")
        except (ValueError, RuntimeError, subprocess.CalledProcessError):
            raise HTTPException(
                422, "Cannot decode this audio. Check the file or export a PCM WAV."
            )
