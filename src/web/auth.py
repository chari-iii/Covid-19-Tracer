"""Authentication, password hashing, signed session tokens, and strict RBAC guards."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import HTTPException, Request, status

from src.config import BASE_DIR

SECRET_FILE = BASE_DIR / "data" / ".session_secret"
SESSION_COOKIE_NAME = "covid_tracer_session"
SESSION_TTL_SECONDS = 60 * 60 * 24  # 24 hours


def _get_secret_key() -> bytes:
    """Return signing key from environment or a persisted local secret file."""
    env_key = os.environ.get("COVID_TRACER_SECRET_KEY")
    if env_key:
        return env_key.encode("utf-8")
    SECRET_FILE.parent.mkdir(parents=True, exist_ok=True)
    if SECRET_FILE.exists():
        return SECRET_FILE.read_text(encoding="utf-8").strip().encode("utf-8")
    generated = secrets.token_hex(32)
    SECRET_FILE.write_text(generated, encoding="utf-8")
    return generated.encode("utf-8")


def hash_password(password: str) -> str:
    """Hash password with PBKDF2-HMAC-SHA256 and a random 16-byte salt."""
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 200_000)
    return f"pbkdf2_sha256$200000${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify password against stored PBKDF2 hash in constant time."""
    try:
        algo, iters_str, salt, hex_digest = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        iters = int(iters_str)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), iters)
        return hmac.compare_digest(dk.hex(), hex_digest)
    except Exception:
        return False


def create_session_token(user_id: int, email: str, role: str) -> str:
    """Create an HMAC-SHA256 signed session token."""
    payload = {
        "uid": int(user_id),
        "email": email,
        "role": role,
        "exp": int(time.time()) + SESSION_TTL_SECONDS,
    }
    payload_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    payload_b64 = base64.urlsafe_b64encode(payload_bytes).decode("ascii")
    sig = hmac.new(_get_secret_key(), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload_b64}.{sig}"


def verify_session_token(token: Optional[str]) -> Optional[Dict[str, Any]]:
    """Verify signed session token and return payload if valid and unexpired."""
    if not token or "." not in token:
        return None
    try:
        payload_b64, sig = token.rsplit(".", 1)
        expected_sig = hmac.new(
            _get_secret_key(), payload_b64.encode("ascii"), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return None
        payload = json.loads(base64.urlsafe_b64decode(payload_b64.encode("ascii")).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


def verify_admin_invite_code(code: str) -> bool:
    """Verify restricted admin registration invite code if configured via environment."""
    configured = os.environ.get("COVID_TRACER_ADMIN_INVITE_CODE", "").strip()
    if not configured:
        return False
    return hmac.compare_digest(code.strip(), configured)


def get_current_session(request: Request) -> Optional[Dict[str, Any]]:
    """Extract and verify session payload from HTTP-only cookie."""
    token = request.cookies.get(SESSION_COOKIE_NAME)
    return verify_session_token(token)


def require_authenticated_user(request: Request) -> Dict[str, Any]:
    """Dependency requiring any valid logged-in user."""
    session = get_current_session(request)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please sign in.",
        )
    return session


def require_admin_user(request: Request) -> Dict[str, Any]:
    """Strict RBAC guard ensuring only authenticated admins can access admin routes."""
    session = require_authenticated_user(request)
    if session.get("role") != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Restricted area: Administrator privileges required.",
        )
    return session
