import os, tempfile
from pathlib import Path
import uvicorn
from .test_signal import clip, cycles

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
    os.environ["DATABASE_URL"] = "sqlite:///" + Path(td, "browser.db").as_posix()
    from backend.db import engine, schema
    from backend.main import app

    schema.create_all(engine)
    Path("data/synthetic.wav").write_bytes(clip(cycles(75, 48000), 48000))
    try:
        uvicorn.run(app, host="127.0.0.1", port=8109)
    finally:
        engine.dispose()
