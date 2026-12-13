import argparse
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import time
from contextlib import closing
from getpass import getpass
from typing import Annotated, Literal

from anyio.to_thread import run_sync
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, SecretStr, ValidationError

if __package__:
    from .audit import AUTH_DATABASE_ENV as DATABASE_ENV, accounts_path, record
else:
    from audit import AUTH_DATABASE_ENV as DATABASE_ENV, accounts_path, record

Role = Literal["reader", "technician"]
COOKIE_NAME = "maintidoc_session"
SESSION_SECONDS = 8 * 60 * 60
ATTEMPT_WINDOW = 60
USERNAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
SESSION_TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")
router = APIRouter(prefix="/auth")


class Credentials(BaseModel):
    username: str
    password: SecretStr


class Account(BaseModel):
    username: str
    role: Role


class Session(Account):
    csrf_token: str


def database() -> sqlite3.Connection:
    path = accounts_path()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    try:
        db.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS accounts (
                username TEXT PRIMARY KEY,
                role TEXT NOT NULL CHECK (role IN ('reader', 'technician')),
                salt BLOB NOT NULL,
                password_hash BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash BLOB PRIMARY KEY,
                username TEXT NOT NULL REFERENCES accounts(username) ON DELETE CASCADE,
                expires_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS login_attempts (
                key TEXT PRIMARY KEY,
                expires_at INTEGER NOT NULL,
                attempts INTEGER NOT NULL
            );
        """)
    except sqlite3.Error:
        db.close()
        raise
    return db


def password_hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**17, r=8, p=1, maxmem=192 * 1024 * 1024)


def create_user(username: str, password: str, role: Role) -> None:
    username = username.strip().lower()
    if not USERNAME.fullmatch(username):
        raise ValueError("Utilise un identifiant de 1 à 64 caractères (lettres, chiffres, point, tiret ou soulignement).")
    if not 15 <= len(password) <= 256:
        raise ValueError("Choisis un mot de passe de 15 à 256 caractères.")
    salt = secrets.token_bytes(16)
    with closing(database()) as db, db:
        db.execute("INSERT INTO accounts VALUES (?, ?, ?, ?)", (username, role, salt, password_hash(password, salt)))


def token_hash(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


def csrf_token(token: str) -> str:
    return hmac.digest(token.encode(), b"maintidoc:csrf", "sha256").hex()


def session_token(request: Request) -> str | None:
    token = request.cookies.get(COOKIE_NAME, "")
    return token if SESSION_TOKEN.fullmatch(token) else None


def authenticate(credentials: Credentials, client: str, previous_token: str | None) -> tuple[Session, str]:
    username = credentials.username.strip().lower()
    password = credentials.password.get_secret_value()
    if not USERNAME.fullmatch(username) or not 1 <= len(password) <= 256:
        raise HTTPException(status_code=401, detail="Identifiant ou mot de passe incorrect.")
    now = int(time.time())
    with closing(database()) as db:
        with db:
            db.execute("DELETE FROM login_attempts WHERE expires_at <= ?", (now,))
            for key, limit in ((f"account:{username}", 5), (f"client:{client}", 30)):
                count = db.execute("""
                    INSERT INTO login_attempts VALUES (?, ?, 1)
                    ON CONFLICT(key) DO UPDATE SET attempts = attempts + 1
                    RETURNING attempts
                """, (key, now + ATTEMPT_WINDOW)).fetchone()["attempts"]
                if count > limit:
                    raise HTTPException(status_code=429, detail="Trop de tentatives. Réessaie dans une minute.",
                                        headers={"Retry-After": str(ATTEMPT_WINDOW)})
        account = db.execute("SELECT role, salt, password_hash FROM accounts WHERE username = ?", (username,)).fetchone()
        salt = account["salt"] if account else b"\0" * 16
        digest = password_hash(password, salt)
        if not account or not hmac.compare_digest(account["password_hash"], digest):
            raise HTTPException(status_code=401, detail="Identifiant ou mot de passe incorrect.")

        token = secrets.token_urlsafe(32)
        with db:
            db.execute("DELETE FROM login_attempts WHERE key = ?", (f"account:{username}",))
            db.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
            if previous_token:
                db.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash(previous_token),))
            db.execute("INSERT INTO sessions VALUES (?, ?, ?)", (token_hash(token), username, now + SESSION_SECONDS))
    return Session(username=username, role=account["role"], csrf_token=csrf_token(token)), token


def lookup_session(token: str) -> Session | None:
    with closing(database()) as db:
        account = db.execute("""
            SELECT accounts.username, accounts.role FROM sessions JOIN accounts USING (username)
            WHERE token_hash = ? AND expires_at > ?
        """, (token_hash(token), int(time.time()))).fetchone()
    return Session(**dict(account), csrf_token=csrf_token(token)) if account else None


async def require_session(request: Request) -> Session:
    token = session_token(request)
    session = await run_sync(lookup_session, token) if token else None
    if session is None:
        raise HTTPException(status_code=401, detail="Connecte-toi pour accéder à MaintiDoc.",
                            headers={"Cache-Control": "no-store"})
    return session


async def require_csrf(request: Request, session: Annotated[Session, Depends(require_session)]) -> Session:
    supplied = request.headers.get("X-CSRF-Token", "").encode()
    if not hmac.compare_digest(supplied, session.csrf_token.encode()):
        raise HTTPException(status_code=403, detail="La session ne permet pas cette action.")
    return session


async def require_technician(session: Annotated[Session, Depends(require_csrf)]) -> Session:
    if session.role != "technician":
        await run_sync(record, "role_denied", 403, session.username)
        raise HTTPException(status_code=403, detail="Cette action est réservée aux techniciens.")
    return session


def secure_cookie(request: Request) -> bool:
    return request.url.scheme == "https" or os.environ.get("MAINTIDOC_SECURE_COOKIES") == "1"


@router.post("/login")
async def login(request: Request, response: Response) -> Session:
    if request.headers.get("X-MaintiDoc-Login") != "1":
        raise HTTPException(status_code=403, detail="La requête de connexion est invalide.")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 4096:
            raise HTTPException(status_code=413, detail="La requête de connexion est trop longue.")
        body.extend(chunk)
    try:
        credentials = Credentials.model_validate_json(body)
    except ValidationError as error:
        raise HTTPException(status_code=400, detail="La requête de connexion est invalide.") from error

    client = request.client.host if request.client else "local"
    try:
        session, token = await run_sync(
            authenticate, credentials, client, session_token(request), limiter=request.app.state.login_limit,
        )
    except HTTPException as error:
        await run_sync(record, "login", error.status_code)
        raise
    await run_sync(record, "login", 200, session.username)
    response.headers["Cache-Control"] = "no-store"
    response.set_cookie(COOKIE_NAME, token, httponly=True, samesite="strict",
                        secure=secure_cookie(request), max_age=SESSION_SECONDS)
    return session


@router.get("/session")
async def get_session(response: Response, session: Annotated[Session, Depends(require_session)]) -> Session:
    response.headers["Cache-Control"] = "no-store"
    return session


def delete_session(token: str) -> None:
    with closing(database()) as db, db:
        db.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash(token),))


@router.post("/logout", status_code=204)
async def logout(request: Request, session: Annotated[Session, Depends(require_csrf)]) -> Response:
    await run_sync(delete_session, request.cookies[COOKIE_NAME])
    await run_sync(record, "logout", 204, session.username)
    response = Response(status_code=204)
    response.delete_cookie(COOKIE_NAME, httponly=True, samesite="strict", secure=secure_cookie(request))
    return response


def main() -> None:
    parser = argparse.ArgumentParser(description="Crée un compte local MaintiDoc.")
    parser.add_argument("username")
    parser.add_argument("--role", required=True, choices=("reader", "technician"))
    arguments = parser.parse_args()
    password = getpass("Mot de passe : ")
    if password != getpass("Confirmer le mot de passe : "):
        parser.error("Les mots de passe ne correspondent pas.")
    try:
        create_user(arguments.username, password, arguments.role)
    except ValueError as error:
        parser.error(str(error))
    except sqlite3.IntegrityError:
        parser.error("Cet identifiant existe déjà.")
    print("Compte créé.")


if __name__ == "__main__":
    main()
