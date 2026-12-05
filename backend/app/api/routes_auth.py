"""Authentication routes for issuing and inspecting JWT tokens."""

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from backend.app.config import settings
from backend.app.middleware.auth import create_access_token

router = APIRouter(prefix="/api/auth", tags=["auth"])


class TokenRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int


@router.post("/token", response_model=TokenResponse)
async def issue_token(request: TokenRequest):
    """Issue a JWT access token when credentials match configured user."""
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
    return {"authenticated": True, "user": user}
