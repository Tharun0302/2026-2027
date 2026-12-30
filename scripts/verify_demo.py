"""Verify the development proxy and the packaged frontend without creating an account."""

import requests
from pathlib import Path
import json
from zipfile import ZipFile

for origin in ("http://127.0.0.1:8000",):
    r = requests.get(origin + "/api/v1/health", timeout=10)
    assert r.json()["ok"]
    assert "CardioSense" in requests.get(origin + "/history", timeout=10).text
    print(origin, "available")
with ZipFile("CardioSense.zip") as z:
    samples = json.loads(z.read("data/manifest.json"))
    first = samples[0]
    assert z.read(first["path"]) == Path(first["path"]).read_bytes()
    assert all(r["split"] == "test" for r in samples)
    print("Example:", first["key"], first["label"])
