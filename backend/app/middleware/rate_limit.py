"""Persistent sliding-window rate limiting middleware."""

import logging
import time
from collections import defaultdict
from typing import Dict, List

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from backend.app.config import settings
from backend.app.db.connection import get_db_manager
from backend.app.db.repositories import RateLimitRepository

logger = logging.getLogger(__name__)

SKIP_PATHS = {"/api/health", "/api/ready", "/api/live"}


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Sliding-window rate limiter backed by database persistence with in-memory fallback."""

    def __init__(self, app, requests_per_window: int = 60, window_seconds: int = 60):
        super().__init__(app)
        self.requests_per_window = requests_per_window
        self.window_seconds = window_seconds
        self._memory_requests: Dict[str, List[float]] = defaultdict(list)

    async def _check_persistent(self, identifier: str, now: float, window_start: float) -> tuple[bool, int]:
        db = get_db_manager()
        async with db.session() as session:
            repo = RateLimitRepository(session)
            return await repo.check_and_record(
                client_key=identifier,
                now=now,
                window_start=window_start,
                limit=self.requests_per_window,
            )

    def _check_memory(self, identifier: str, now: float, window_start: float) -> tuple[bool, int]:
        recent = [t for t in self._memory_requests[identifier] if t > window_start]
        self._memory_requests[identifier] = recent
        if len(recent) >= self.requests_per_window:
            return False, 0
        self._memory_requests[identifier].append(now)
        remaining = max(0, self.requests_per_window - len(self._memory_requests[identifier]))
        return True, remaining

    async def dispatch(self, request: Request, call_next):
        if request.url.path in SKIP_PATHS:
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        user_id = getattr(request.state, "user_id", None)
        identifier = f"user:{user_id}" if user_id else f"ip:{client_ip}"

        now = time.time()
        window_start = now - self.window_seconds

        allowed = True
        remaining = self.requests_per_window
        if settings.rate_limit_persistent:
            try:
                allowed, remaining = await self._check_persistent(identifier, now, window_start)
            except Exception as exc:
                logger.debug(f"Persistent rate limit fallback to memory: {exc}")
                allowed, remaining = self._check_memory(identifier, now, window_start)
        else:
            allowed, remaining = self._check_memory(identifier, now, window_start)

        if not allowed:
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "Rate limit exceeded",
                    "retry_after": self.window_seconds,
                },
                headers={
                    "Retry-After": str(self.window_seconds),
                    "X-RateLimit-Limit": str(self.requests_per_window),
                    "X-RateLimit-Remaining": "0",
                },
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(self.requests_per_window)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        return response
