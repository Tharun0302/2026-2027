"""Verify two temporary synthetic uploads against a running local instance."""

import hashlib
import secrets
import requests
import numpy as np
from tests.test_signal import clip

for t in (1.0, 4.5):
    x = np.zeros(7 * 48000)
    x[int(t * 48000) : int(t * 48000) + 2] = [-0.75, 0.5]
    blob = clip(x, 48000)
    r = requests.post(
        "http://127.0.0.1:8000/api/v1/analysis",
        headers={"X-CardioSense": "1"},
        data=dict(request_id=secrets.token_hex(16), consent="true", save="false"),
        files={"file": ("same-name.wav", blob, "audio/wav")},
        timeout=20,
    )
    if not r.ok:
        raise RuntimeError(r.status_code,r.text[:300])
    data = r.json()
    assert data["audio_sha256"] == hashlib.sha256(blob).hexdigest()
    assert data["bpm"] is None
    index = int(np.argmin(data["raw"]))
    assert data["trace_times"]["raw"][index] == t
    print(
        data["detector"],
        data["audio_sha256"][:12],
        data["sample_rate"],
        data["trace_times"]["raw"][index],
        data["raw"][index],
    )
