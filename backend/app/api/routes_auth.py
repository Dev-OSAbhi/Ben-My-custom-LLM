"""Authentication routes for Google OAuth, JWT issuance, and session inspection."""

import secrets
import urllib.parse
from datetime import datetime, timedelta
from typing import Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse
from jose import JWTError
from pydantic import BaseModel

from backend.app.config import settings
from backend.app.db import User, UserRepository, get_session
from backend.app.middleware.auth import create_access_token, verify_access_token

router = APIRouter(prefix="/api/auth", tags=["auth"])

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"
GOOGLE_TOKENINFO_URL = "https://oauth2.googleapis.com/tokeninfo"


class TokenRequest(BaseModel):
    username: str
    password: str


class GoogleTokenRequest(BaseModel):
    id_token: str


class AuthUserSummary(BaseModel):
    id: str
    email: str
    name: Optional[str] = None
    picture: Optional[str] = None
    role: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int
    user: Optional[AuthUserSummary] = None


def _require_google_oauth_config(require_secret: bool = True) -> None:
    if not settings.google_client_id or (require_secret and not settings.google_client_secret):
        raise HTTPException(
            status_code=503,
            detail="Google OAuth is not configured (set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET)",
        )


def _frontend_redirect_with_error(message: str) -> RedirectResponse:
    base = settings.frontend_url.rstrip("/")
    encoded = urllib.parse.quote(message)
    return RedirectResponse(url=f"{base}/#auth_error={encoded}", status_code=302)


async def _upsert_google_user(
    session,
    *,
    google_sub: str,
    email: str,
    name: Optional[str],
    picture: Optional[str],
) -> User:
    repo = UserRepository(session)
    user = await repo.get_by_google_sub(google_sub)
    if user is None:
        user = await repo.get_by_email(email)

    now = datetime.utcnow()
    if user is not None:
        if not user.is_active:
            raise HTTPException(status_code=403, detail="User account is disabled")
        updated = await repo.update(
            user.id,
            google_sub=google_sub,
            email=email,
            name=name or user.name,
            picture=picture or user.picture,
            last_login_at=now,
        )
        assert updated is not None
        user = updated
    else:
        user = await repo.create(
            User(
                google_sub=google_sub,
                email=email,
                name=name,
                picture=picture,
                last_login_at=now,
            )
        )
    await session.commit()
    return user


def _issue_user_jwt(user: User) -> str:
    return create_access_token(
        subject=str(user.id),
        extra_claims={
            "email": user.email,
            "name": user.name,
            "picture": user.picture,
            "role": user.role,
            "google_sub": user.google_sub,
        },
    )


@router.get("/google/login")
async def google_login():
    """Initiate Google OAuth 2.0 authorization code redirect flow."""
    _require_google_oauth_config(require_secret=True)
    state_token = create_access_token(
        subject="google_oauth",
        expires_delta=timedelta(minutes=5),
        extra_claims={"purpose": "google_oauth_state", "nonce": secrets.token_urlsafe(16)},
    )
    params = urllib.parse.urlencode(
        {
            "client_id": settings.google_client_id,
            "redirect_uri": settings.google_redirect_uri,
            "response_type": "code",
            "scope": "openid email profile",
            "state": state_token,
            "access_type": "online",
            "prompt": "select_account",
        }
    )
    return RedirectResponse(url=f"{GOOGLE_AUTH_URL}?{params}", status_code=302)


@router.get("/google/callback")
async def google_callback(
    code: Optional[str] = None,
    state: Optional[str] = None,
    error: Optional[str] = None,
    session=Depends(get_session),
):
    """Handle Google OAuth callback, upsert user, issue JWT, and redirect back to frontend."""
    if error:
        return _frontend_redirect_with_error(f"Google sign-in failed: {error}")
    if not code or not state:
        return _frontend_redirect_with_error("Missing Google OAuth authorization code or state")

    try:
        state_payload = verify_access_token(state)
    except JWTError:
        return _frontend_redirect_with_error("Invalid or expired OAuth state")
    if state_payload.get("purpose") != "google_oauth_state":
        return _frontend_redirect_with_error("Invalid OAuth state purpose")

    if not settings.google_client_id or not settings.google_client_secret:
        return _frontend_redirect_with_error("Google OAuth is not configured on the server")

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            token_resp = await client.post(
                GOOGLE_TOKEN_URL,
                data={
                    "code": code,
                    "client_id": settings.google_client_id,
                    "client_secret": settings.google_client_secret,
                    "redirect_uri": settings.google_redirect_uri,
                    "grant_type": "authorization_code",
                },
            )
            if token_resp.status_code != 200:
                return _frontend_redirect_with_error("Failed to exchange Google authorization code")
            token_data = token_resp.json()
            google_access_token = token_data.get("access_token")
            if not google_access_token:
                return _frontend_redirect_with_error("Google token response missing access token")

            userinfo_resp = await client.get(
                GOOGLE_USERINFO_URL,
                headers={"Authorization": f"Bearer {google_access_token}"},
            )
            if userinfo_resp.status_code != 200:
                return _frontend_redirect_with_error("Failed to fetch Google user profile")
            profile = userinfo_resp.json()
    except httpx.HTTPError:
        return _frontend_redirect_with_error("Unable to communicate with Google OAuth servers")

    google_sub = profile.get("sub")
    email = profile.get("email")
    if not google_sub or not email or profile.get("email_verified") is False:
        return _frontend_redirect_with_error("Google account did not return a verified email")

    try:
        user = await _upsert_google_user(
            session,
            google_sub=str(google_sub),
            email=str(email),
            name=profile.get("name"),
            picture=profile.get("picture"),
        )
    except HTTPException as exc:
        return _frontend_redirect_with_error(str(exc.detail))

    jwt_token = _issue_user_jwt(user)
    base = settings.frontend_url.rstrip("/")
    return RedirectResponse(url=f"{base}/#token={urllib.parse.quote(jwt_token)}", status_code=302)


@router.post("/google", response_model=TokenResponse)
async def google_id_token_exchange(
    request: GoogleTokenRequest,
    session=Depends(get_session),
):
    """Verify a Google ID token directly and issue an application JWT."""
    _require_google_oauth_config(require_secret=False)
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(GOOGLE_TOKENINFO_URL, params={"id_token": request.id_token})
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="Failed to verify Google ID token") from exc

    if resp.status_code != 200:
        raise HTTPException(status_code=401, detail="Invalid Google ID token")

    info = resp.json()
    if info.get("aud") != settings.google_client_id:
        raise HTTPException(status_code=401, detail="Google ID token audience mismatch")
    google_sub = info.get("sub")
    email = info.get("email")
    email_verified = str(info.get("email_verified", "true")).lower() != "false"
    if not google_sub or not email or not email_verified:
        raise HTTPException(status_code=401, detail="Google account missing verified email")

    user = await _upsert_google_user(
        session,
        google_sub=str(google_sub),
        email=str(email),
        name=info.get("name"),
        picture=info.get("picture"),
    )
    jwt_token = _issue_user_jwt(user)
    return TokenResponse(
        access_token=jwt_token,
        expires_in_minutes=settings.jwt_expiration_minutes,
        user=AuthUserSummary(
            id=str(user.id),
            email=user.email,
            name=user.name,
            picture=user.picture,
            role=user.role,
        ),
    )


@router.post("/token", response_model=TokenResponse)
async def issue_token(request: TokenRequest):
    """Issue a JWT access token when credentials match configured demo user."""
    if (
        request.username != settings.auth_demo_username
        or request.password != settings.auth_demo_password
    ):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    token = create_access_token(subject=request.username)
    return TokenResponse(
        access_token=token,
        expires_in_minutes=settings.jwt_expiration_minutes,
    )


@router.get("/me")
async def get_current_user(request: Request):
    """Return authenticated user info from JWT middleware state."""
    user = getattr(request.state, "user", None)
    if not user:
        return {"authenticated": False, "auth_enabled": settings.enable_auth}
    return {"authenticated": True, "auth_enabled": settings.enable_auth, "user": user}
