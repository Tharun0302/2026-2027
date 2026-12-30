import base64
import os, tempfile
from pathlib import Path
from datetime import datetime
from unittest.mock import patch
import io
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from pypdf import PdfReader

tmp = tempfile.TemporaryDirectory()
os.environ["DATABASE_URL"] = "sqlite:///" + Path(tmp.name, "test.db").as_posix()
from backend.db import engine, schema, records, analyses, consents, notes
from backend.main import app
from backend.insights import answer
from .test_signal import clip, cycles

schema.create_all(engine)


def teardown_module():
    engine.dispose()
    tmp.cleanup()


prefix = "/api/v1"


def account(name):
    c = TestClient(app, headers={"X-CardioSense": "1"})
    body = dict(email=name + "@example.org", password="test-only-long-pass")
    r = c.post(prefix + "/auth/register", json=body)
    assert r.status_code == 200, r.text
    assert "httponly" in r.headers["set-cookie"].lower()
    c.headers["X-CSRF"] = r.json()["csrf"]
    return c


def test_history_and_ownership():
    a, b = account("one"), account("two")
    assert a.get(prefix + "/recordings").json() == []
    assert a.post(prefix + "/auth/logout", headers={"X-CSRF": "bad"}).status_code == 403

    def send(n, x, retain=True, consent=True):
        return a.post(
            prefix + "/analysis",
            files={"file": ("clip", clip(x))},
            data=dict(
                save=True,
                consent=consent,
                retain=retain,
                request_id=str(n) * 32,
                note="Private note",
            ),
        )

    assert send(1, cycles(), consent=False).status_code == 403
    first = send(1, cycles())
    assert first.status_code == 200, first.text[:200]
    rid = first.json()["id"]
    assert first.json()["bpm"] == 75 and send(1, cycles()).json()["id"] == rid
    assert send(1, cycles(90)).status_code == 409
    assert (
        a.get(prefix + "/recordings/" + str(rid)).json()["trace_times"]
        == first.json()["trace_times"]
    )
    r2 = send(2, np.zeros(24000), False).json()
    assert r2["bpm"] is None and r2["quality"] == "retry"
    assert a.get(prefix + "/recordings/" + str(r2["id"]) + "/audio").status_code == 404
    assert len(a.get(prefix + "/recordings").json()) == 2
    path = prefix + "/recordings/" + str(rid)
    assert a.get(path + "/audio").content == clip(cycles())
    for p in [
        path,
        path + "/audio",
        prefix + f"/reports?rid={rid}",
        prefix + f"/compare?first={rid}&second={rid}",
    ]:
        assert b.get(p).status_code == 404
    assert b.delete(path).status_code == 404
    assert (
        "No saved"
        in b.post(prefix + "/chat", json={"question": "latest"}).json()["answer"]
    )
    for q, expected in [
        ("last usable", "75"),
        ("7 day average", "75"),
        ("compare today with yesterday", "75"),
        ("why rejected", "faint"),
        ("Do I need a doctor?", "professional"),
        ("chest pain", "emergency"),
        ("how many", "2 saved"),
    ]:
        assert (
            expected in a.post(prefix + "/chat", json={"question": q}).json()["answer"]
        )
    pdf = a.get(prefix + "/reports?notes=true")
    text = PdfReader(io.BytesIO(pdf.content)).pages[0].extract_text()
    assert "Private note" in text and "75.0 BPM" in text and "BPM unavailable" in text
    assert a.delete(path).status_code == 200
    assert a.get(path).status_code == 404
    assert a.delete(prefix + "/profile").status_code == 200
    with engine.connect() as db:
        for table in (records, analyses, consents, notes):
            assert db.execute(table.select()).first() is None
    assert b.post(prefix + "/research/unlisted/predict").status_code == 404


def test_kolkata():
    with patch("backend.insights.now", return_value=datetime(2026, 6, 1, 18, 40)):
        rows = [
            dict(id=1, created=datetime(2026, 6, 1, 18, 30), bpm=70),
            dict(id=2, created=datetime(2026, 6, 1, 18, 29), bpm=80),
        ]
        text = answer("compare today", rows, 330)["answer"]
        assert "Today: 70" in text and "Yesterday: 80" in text


def test_listening_copy_is_temporary_and_aligned():
    client = account("listen")
    x = cycles() * 0.05
    t = np.arange(len(x)) / 2000
    original = clip(x + 0.012 * np.sin(2 * np.pi * 49.94 * t))

    def send():
        return client.post(
            prefix + "/analysis",
            files={"file": ("clip.wav", original)},
            data={"save": True, "consent": True, "listen": True, "request_id": "c" * 32},
        ).json()

    row = send()
    assert row["bpm"] == 75 and row["hum_removed_hz"] == pytest.approx(
        [49.94], abs=0.01
    )
    audio, fs = sf.read(io.BytesIO(base64.b64decode(row["listening_wav"])))
    assert fs == 8000 and len(audio) == 12 * fs
    assert 0.48 < abs(audio).max() <= 0.501
    assert np.corrcoef(x, audio[::4])[0, 1] > 0.98
    assert send()["listening_wav"] == row["listening_wav"]
    path = prefix + "/recordings/" + str(row["id"])
    assert client.get(path).json()["listening_wav"] is None
    assert client.get(path + "/audio").status_code == 404
    with engine.connect() as db:
        graph = (
            db.execute(analyses.select().where(analyses.c.record_id == row["id"]))
            .one()
            .graph
        )
        assert "listening_wav" not in graph
    assert client.delete(path).status_code == 200
    assert client.delete(prefix + "/profile").status_code == 200


def test_study_requires_consent_and_usable_sound():
    client = TestClient(app, headers={"X-CardioSense": "1"})

    def study(x, consent):
        return client.post(
            prefix + "/research/study",
            files={"file": ("study", clip(x))},
            data={"consent": consent},
        )

    with patch(
        "backend.research.run_model", return_value={"prediction": "abnormal"}
    ) as model:
        assert study(cycles(), False).status_code == 403
        assert study(np.zeros(24000), True).json()["prediction"] is None
        model.assert_not_called()
        assert study(cycles(), True).json()["prediction"] == "abnormal"
        assert model.call_args.args[0] == "--study"
        assert len(model.call_args.args[1]) == 24000 * 4


def test_absent_weights(tmp_path, monkeypatch):
    import backend.research as demo

    monkeypatch.setattr(demo, "model", tmp_path / "absent.json")
    assert demo.catalogue()["evaluation"] is None
    response = TestClient(app).get(prefix + "/health")
    assert response.json()["ok"]


def test_missing_ensemble_component_disables_prediction(tmp_path, monkeypatch):
    import json
    import backend.research as demo

    report = tmp_path / "evaluation.json"
    report.write_text(
        json.dumps(
            {
                "preprocessing": demo.VERSION,
                "version": "pcg-v4",
                "selected": "pair",
                "components": {"pair": ["cnn", "phase-spectrum"]},
            }
        )
    )
    monkeypatch.setattr(demo, "model", report)
    monkeypatch.setattr(demo, "python", Path(__file__))
    (tmp_path / "cnn.keras").touch()
    (tmp_path / "acoustic.npz").touch()
    assert demo.configured() is None
    (tmp_path / "phase-spectrum.keras").touch()
    assert demo.configured()["version"] == "pcg-v4"


def test_long_report():
    from backend.insights import pdf

    row = dict(
        created=datetime(2026, 12, 10),
        filtered=[0.1, 0.2, 0.1],
        duration=8,
        bpm=None,
        reason="Too faint",
        model="Disabled",
        quality="retry",
        note="Notes " * 96,
    )
    report = PdfReader(
        io.BytesIO(pdf([dict(row, id=i) for i in range(26)], 330, True, "December"))
    )
    assert len(report.pages) > 2
    assert "#25 " in report.pages[-1].extract_text()
    assert all("Research prototype" in p.extract_text() for p in report.pages)
