"""Main FastAPI application."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api import (
    routes_auth,
    routes_chat,
    routes_conversations,
    routes_health,
    routes_models,
)
from backend.app.config import settings
from backend.app.db import close_db, init_db
from backend.app.middleware import AuthMiddleware, RateLimitMiddleware, RequestTrackingMiddleware
from backend.app.model_manager import init_model_manager

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    logger.info("Starting LLM Studio backend...")
    await init_db()
    logger.info("Database initialized")
    await init_model_manager()
    logger.info("Model manager initialized")
    yield
    logger.info("Shutting down LLM Studio backend...")
    await close_db()
    logger.info("Database closed")


app = FastAPI(
    title="LLM Studio API",
    description=(
        "Multi-model chat and inference serving API for custom decoder-only Transformer models "
        "(gpt-base & gpt-instruct). Supports SSE streaming, generation cancellation, conversation "
        "persistence, single-GPU LRU model management, JWT authentication, and persistent rate limiting."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

# Middleware stack (Starlette executes outer-to-inner in reverse add order)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(AuthMiddleware)
app.add_middleware(
    RateLimitMiddleware,
    requests_per_window=settings.rate_limit_requests,
    window_seconds=settings.rate_limit_window,
)
app.add_middleware(RequestTrackingMiddleware)


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.exception(f"Unhandled exception on {request.url.path}: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


app.include_router(routes_health.router)
app.include_router(routes_auth.router)
app.include_router(routes_models.router)
app.include_router(routes_chat.router)
app.include_router(routes_conversations.router)


@app.get("/")
async def root():
    return {
        "name": "LLM Studio API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
        "openapi": "/openapi.json",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.reload,
        log_level=settings.log_level.lower(),
    )
