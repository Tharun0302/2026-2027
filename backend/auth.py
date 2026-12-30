from datetime import timedelta
import secrets
import hashlib
import os
from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from fastapi import APIRouter, Request, Response, Depends, HTTPException
from pydantic import BaseModel, EmailStr, Field
from .db import engine, users, sessions, now

router = APIRouter()
hasher = PasswordHasher()


class Credentials(BaseModel):
    email: EmailStr
    password: str = Field(min_length=10, max_length=128)


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def current(request: Request):
    key = digest(request.cookies.get("cs_session", ""))
    with engine.connect() as conn:
        row = (
            conn.execute(
                select(users.c.id, users.c.email, sessions.c.csrf)
                .join(sessions)
                .where(sessions.c.id == key, sessions.c.expires > now())
            )
            .mappings()
            .first()
        )
    if not row:
        raise HTTPException(401, "Sign in to access your recordings.")
    if request.method != "GET" and not secrets.compare_digest(
        row.csrf, request.headers.get("x-csrf", "")
    ):
        raise HTTPException(403, "Session changed. Refresh this page.")
    return row


def sign_in(req, res, data, register):
    email = data.email.lower()
    if len(email) > 254:
        raise HTTPException(422, "Email too long.")
    with engine.begin() as db:
        if register:
            try:
                uid = db.execute(
                    users.insert().values(
                        email=email, password=hasher.hash(data.password)
                    )
                ).inserted_primary_key[0]
            except IntegrityError:
                raise HTTPException(
                    409, "This email cannot be registered. Try signing in."
                )
        else:
            user = db.execute(users.select().where(users.c.email == email)).first()
            try:
                if not user or not hasher.verify(user.password, data.password):
                    raise HTTPException(401, "Incorrect email or password.")
            except VerificationError:
                raise HTTPException(401, "Incorrect email or password.")
            uid = user.id
        token = secrets.token_urlsafe(32)
        csrf = secrets.token_hex(24)
        db.execute(
            sessions.delete().where(
                (sessions.c.expires <= now())
                | (sessions.c.id == digest(req.cookies.get("cs_session", "")))
            )
        )
        db.execute(
            sessions.insert().values(
                id=digest(token),
                csrf=csrf,
                user_id=uid,
                expires=now() + timedelta(hours=12),
            )
        )
    res.set_cookie(
        "cs_session",
        token,
        max_age=43200,
        httponly=True,
        samesite="strict",
        secure=req.url.scheme == "https" or os.getenv("SECURE_COOKIE") == "1",
    )
    return dict(email=email, csrf=csrf)


@router.post("/auth/register")
def register(request: Request, response: Response, data: Credentials):
    return sign_in(request, response, data, True)


@router.post("/auth/login")
def login(request: Request, response: Response, data: Credentials):
    return sign_in(request, response, data, False)


@router.get("/profile")
def profile(user=Depends(current)):
    return dict(email=user.email, csrf=user.csrf)


@router.post("/auth/logout")
def logout(request: Request, response: Response, user=Depends(current)):
    with engine.begin() as db:
        db.execute(
            sessions.delete().where(
                sessions.c.id == digest(request.cookies["cs_session"])
            )
        )
    response.delete_cookie("cs_session")
    return {"ok": True}


@router.delete("/profile")
def remove(response: Response, user=Depends(current)):
    with engine.begin() as db:
        db.execute(users.delete().where(users.c.id == user.id))
    response.delete_cookie("cs_session")
    return {"ok": True}
