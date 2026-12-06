"""Request tracking middleware for metrics and correlation IDs."""

import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from backend.app.api.routes_health import record_request_end, record_request_start

SKIP_PATHS = {"/api/health", "/api/ready", "/api/live", "/api/metrics"}


class RequestTrackingMiddleware(BaseHTTPMiddleware):
    """Middleware to attach X-Request-ID and track request metrics."""

    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())[:8]
        request.state.request_id = request_id

        if request.url.path in SKIP_PATHS:
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            return response

        start_time = time.time()
        record_request_start()

        try:
            response = await call_next(request)
            duration_ms = int((time.time() - start_time) * 1000)

            record_request_end(
                success=response.status_code < 400,
                tokens=0,
                generation_time_ms=duration_ms,
            )

            response.headers["X-Request-ID"] = request_id
            response.headers["X-Response-Time"] = f"{duration_ms}ms"
            return response
        except Exception:
            record_request_end(success=False)
            raise
