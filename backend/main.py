from collections import defaultdict, deque
from datetime import date, timedelta, timezone
import datetime as dt
from hashlib import sha256
import time
from pathlib import Path
from urllib.parse import urlsplit
from fastapi import (
    FastAPI,
    Depends,
    Request,
    Response,
    UploadFile,
    Form,
    HTTPException,
    Query,
)
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from pydantic import BaseModel, Field
from .db import engine, records as R, analyses as A, notes as N, consents, chats
from .auth import router as accounts, current
from .audio import read_audio, decode, listening_wav, LIMIT
from .signal_processing import assess_recording
from .insights import answer, pdf
from .research import router as research

prefix = "/api/v1"
app = FastAPI(
    title="CardioSense",
    version="1.0",
    openapi_url=prefix + "/openapi.json",
    description="Every POST and DELETE requires X-CardioSense: 1. Private mutations also require X-CSRF from login or GET /profile and the HttpOnly session cookie. Errors return detail.",
    responses={
        401: {"description": "Sign in required"},
        403: {"description": "CSRF or consent missing"},
        404: {"description": "No matching private resource"},
        413: {"description": "File too large"},
        429: {"description": "Retry after a minute"},
    },
)
app.include_router(accounts, prefix=prefix)
app.include_router(research, prefix=prefix)
limits = defaultdict(deque)


@app.middleware("http")
async def guard(req: Request, call_next):
    if req.method not in ("GET", "HEAD"):
        origin = req.headers.get("origin")
        if req.headers.get("x-cardiosense") != "1" or (
            origin and urlsplit(origin).netloc != req.headers.get("host")
        ):
            return JSONResponse(
                {"detail": "Use the CardioSense site to submit this request."}, 403
            )
        if (
            req.headers.get("transfer-encoding")
            or int(req.headers.get("content-length", "0")) > LIMIT + 32000
        ):
            return JSONResponse({"detail": "Upload limit is 15 MB."}, 413)
        kind = (
            req.url.path.split("/")[3]
            if req.url.path.startswith(prefix + "/")
            else "other"
        )
        hits = limits[(req.client.host, kind)]
        while hits and hits[0] < time.monotonic() - 60:
            hits.popleft()
        if len(hits) >= (10 if kind in ("auth", "analysis", "research") else 60):
            return JSONResponse(
                {"detail": "Too many requests. Wait a minute and retry."}, 429
            )
        hits.append(time.monotonic())
    response = await call_next(req)
    if req.url.path.startswith(prefix):
        response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response


@app.get(prefix + "/health")
def health():
    with engine.connect() as db:
        db.execute(select(1))
    return {"ok": True, "database": engine.dialect.name}


def lookup(uid, rid=None, nonce=None, start=None, end=None, offset=0, quality=None):
    columns = [
        R.c.id,
        R.c.created,
        R.c.audio.is_not(None).label("retained"),
        N.c.note,
        A.c.bpm,
        A.c.reason,
        A.c.duration,
        A.c.quality,
        A.c.model,
    ]
    if rid or nonce:
        columns.append(A.c.graph)
    query = select(*columns).select_from(R.join(A).join(N)).where(R.c.user_id == uid)
    if rid is not None:
        query = query.where(R.c.id == rid)
    if nonce:
        query = query.where(R.c.nonce == nonce)
    if quality:
        query = query.where(A.c.quality == quality)
    if start:
        query = query.where(
            R.c.created
            >= dt.datetime.combine(start, dt.time()) - timedelta(minutes=offset)
        )
    if end:
        query = query.where(
            R.c.created
            < dt.datetime.combine(end, dt.time()) + timedelta(days=1, minutes=-offset)
        )
    with engine.connect() as db:
        rows = (
            db.execute(query.order_by(R.c.created.desc(), R.c.id.desc()))
            .mappings()
            .all()
        )
    result = []
    for row in rows:
        d = dict(row)
        d.update(d.pop("graph", {}))
        d["created"] = row.created.replace(tzinfo=timezone.utc)
        result.append(d)
    if rid is not None and not rows:
        raise HTTPException(404, "Session not found.")
    return result


def analyse(blob, user, nonce, retain, note, listen=False):
    fingerprint = sha256(blob).hexdigest()

    def previous():
        rows = lookup(user.id, nonce=nonce)
        if rows and rows[0].get("audio_sha256") != fingerprint:
            raise HTTPException(
                409,
                "This request ID belongs to another clip. Select the recording again.",
            )
        return rows

    prior = previous() if user else []
    if prior and not listen:
        return prior[0]
    x, rate, mime = decode(blob)
    res, pcg = assess_recording(x, rate)
    res["audio_sha256"] = fingerprint

    def response(row):
        # Attach only after persistence. A graph-only save must never store audio.
        if listen and row["version"] == res["version"]:
            row["listening_wav"] = listening_wav(pcg, row["identifiable"])
        return row

    if prior:
        return response(prior[0])
    if not user:
        return response(res)
    try:
        with engine.begin() as db:
            rid = db.execute(
                R.insert().values(
                    user_id=user.id,
                    nonce=nonce,
                    audio=blob if retain else None,
                    mime=mime,
                )
            ).inserted_primary_key[0]
            summary = {
                key: res.pop(key)
                for key in ("bpm", "reason", "quality", "model", "duration")
            }
            db.execute(A.insert().values(record_id=rid, graph=res, **summary))
            db.execute(N.insert().values(record_id=rid, note=note))
            db.execute(
                consents.insert().values(
                    record_id=rid, analysis=True, retain_audio=retain
                )
            )
    except IntegrityError:
        prior = previous()
        if prior:
            return response(prior[0])
        raise
    return response(lookup(user.id, rid)[0])


class Summary(BaseModel):
    id: int | None = None
    created: dt.datetime | None = None
    bpm: float | None
    reason: str
    duration: float
    quality: str
    model: str
    retained: bool = False
    note: str = ""


class Analysis(Summary):
    hum_removed_hz: list[float] | None = None
    listening_wav: str | None = None
    audio_sha256: str | None = None
    detector: str | None = None
    sample_rate: int | None = None
    sample_count: int | None = None
    peak: float | None = None
    trace_times: dict[str, list[float]] | None = None
    cycles: int | None = None
    median_interval: float | None = None
    matched_seconds: float | None = None
    windows_used: int | None = None
    windows_total: int | None = None
    raw: list[float]
    filtered: list[float]
    envelope: list[float]
    step: float
    events: list[dict]
    identifiable: bool
    version: str
    rms: float
    clipped: float
    band_fraction: float


@app.post(prefix + "/analysis", response_model=Analysis)
async def upload(
    request: Request,
    file: UploadFile,
    consent: bool = Form(...),
    save: bool = Form(False),
    retain: bool = Form(False),
    listen: bool = Form(False),
    request_id: str = Form(..., pattern="^[a-f0-9]{32}$"),
    note: str = Form("", max_length=600),
):
    """Upload for temporary analysis, or save once per authenticated request_id. No personal classification."""
    if not consent or (retain and not save):
        raise HTTPException(403, "Check upload and retention choices.")
    owner = await run_in_threadpool(current, request) if save else None
    return await run_in_threadpool(
        analyse, await read_audio(file), owner, request_id, retain, note, listen
    )


@app.get(prefix + "/recordings", response_model=list[Summary])
def history(user=Depends(current)):
    return lookup(user.id)


@app.get(prefix + "/recordings/{rid}", response_model=Analysis)
def recording(rid: int, user=Depends(current)):
    return lookup(user.id, rid)[0]


@app.get(prefix + "/recordings/{rid}/audio")
def audio(rid: int, user=Depends(current)):
    with engine.connect() as db:
        row = db.execute(
            select(R.c.audio, R.c.mime).where(R.c.id == rid, R.c.user_id == user.id)
        ).first()
    if not row or not row.audio:
        raise HTTPException(404, "Audio not retained.")
    return Response(row.audio, media_type=row.mime)


@app.delete(prefix + "/recordings/{rid}")
def delete(rid: int, user=Depends(current)):
    with engine.begin() as db:
        if not db.execute(
            R.delete().where(R.c.user_id == user.id, R.c.id == rid)
        ).rowcount:
            raise HTTPException(404, "Session not found.")
    return {"ok": True}


@app.get(prefix + "/compare", response_model=list[Analysis])
def compare(first: int, second: int, user=Depends(current)):
    return [lookup(user.id, rid)[0] for rid in (first, second)]


@app.get(prefix + "/reports")
def report(
    rid: int | None = None,
    start: date | None = None,
    end: date | None = None,
    offset: int = Query(0, ge=-840, le=840),
    notes: bool = False,
    quality: str | None = None,
    user=Depends(current),
):
    """Inclusive date range in local time. Offset in minutes east of UTC."""
    rows = lookup(user.id, rid, start=start, end=end, offset=offset, quality=quality)
    if not rows:
        raise HTTPException(404, "No saved sessions for this period.")
    rows[0] = lookup(user.id, rows[0]["id"])[0]
    title = (
        f"Session {rid}"
        if rid
        else f"{start or 'First session'} to {end or 'Latest session'}"
    )
    return Response(
        pdf(rows, offset, notes, title),
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="CardioSense.pdf"'},
    )


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=400)
    offset: int = Field(default=0, ge=-840, le=840)


@app.post(prefix + "/chat")
def chat(data: Question, user=Depends(current)):
    """Session-only responses. No notes or chat content is sent to a provider."""
    return answer(data.question, lookup(user.id), data.offset)


@app.delete(prefix + "/chat")
def clear_chat(user=Depends(current)):
    with engine.begin() as db:
        db.execute(chats.delete().where(chats.c.user_id == user.id))
    return {"ok": True}


dist = Path("frontend/dist")
if (dist / "assets").exists():
    app.mount("/assets", StaticFiles(directory=dist / "assets"))


@app.get("/{route:path}", include_in_schema=False)
def frontend(route: str):
    if route.startswith("api/") or not (dist / "index.html").exists():
        raise HTTPException(404)
    return FileResponse(
        dist / (route if route in ("pcm.js", "logo.svg") else "index.html")
    )
