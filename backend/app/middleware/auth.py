"""Authentication middleware and JWT helpers."""

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from fastapi import HTTPException
from jose import JWTError, jwt
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from backend.app.config import settings

PUBLIC_PATHS = {
    "/",
    "/api/health",
    "/api/ready",
    "/api/live",
    "/api/auth/token",
    "/api/auth/google",
    "/api/auth/google/login",
    "/api/auth/google/callback",
    "/docs",
    "/redoc",
    "/openapi.json",
}


def create_access_token(
    subject: str,
    expires_delta: Optional[timedelta] = None,
    extra_claims: Optional[Dict[str, Any]] = None,
) -> str:
    """Create a signed JWT access token."""
    now = datetime.now(timezone.utc)
    expire = now + (expires_delta or timedelta(minutes=settings.jwt_expiration_minutes))
    payload: Dict[str, Any] = {
        "sub": subject,
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp()),
    }
    if extra_claims:
        payload.update(extra_claims)
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def verify_access_token(token: str) -> Dict[str, Any]:
    """Verify and decode a JWT access token."""
    return jwt.decode(
        token,
        settings.jwt_secret,
        algorithms=[settings.jwt_algorithm],
    )


def get_current_user_id(request: Request) -> Optional[uuid.UUID]:
    """Return authenticated user UUID when auth is enabled, or None when disabled."""
    if not settings.enable_auth:
        return None
    raw_uid = getattr(request.state, "user_id", None)
    if not raw_uid:
        raise HTTPException(status_code=401, detail="Authentication required")
    try:
        return uuid.UUID(str(raw_uid))
    except ValueError as exc:
        raise HTTPException(status_code=401, detail="Invalid authenticated user ID") from exc


class AuthMiddleware(BaseHTTPMiddleware):
    """JWT authentication middleware."""

    async def dispatch(self, request: Request, call_next):
        if request.method == "OPTIONS" or request.url.path in PUBLIC_PATHS:
            return await call_next(request)

        if not settings.enable_auth:
            return await call_next(request)

        auth_header = request.headers.get("Authorization")
        if not auth_header or not auth_header.startswith("Bearer "):
            return JSONResponse(
                status_code=401,
                content={"detail": "Missing or invalid authorization header"},
            )

        token = auth_header[7:].strip()
        if not token:
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid token"},
            )

        try:
            payload = verify_access_token(token)
        except JWTError:
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid or expired token"},
            )

        subject = payload.get("sub")
        if not subject:
            return JSONResponse(
                status_code=401,
                content={"detail": "Token missing subject"},
            )

        request.state.user = payload
        request.state.user_id = subject
        request.state.user_role = payload.get("role", "user")
        return await call_next(request)
