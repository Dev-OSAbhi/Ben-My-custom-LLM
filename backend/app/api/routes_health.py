"""API routes for health checks, readiness, liveness, and metrics."""

import os
import time

import psutil
import torch
from fastapi import APIRouter, Depends
from sqlalchemy import text

from backend.app.config import settings
from backend.app.db import get_session
from backend.app.model_manager import get_model_manager
from backend.app.model_manager.registry import get_registry
from backend.app.schemas.health import (
    HealthResponse,
    LivenessResponse,
    MetricsResponse,
    ModelMetrics,
    ReadinessResponse,
    RequestMetrics,
    SystemMetrics,
)

router = APIRouter(prefix="/api", tags=["health"])

_request_stats = {
    "total": 0,
    "success": 0,
    "failed": 0,
    "active": 0,
    "total_tokens": 0,
    "total_generation_time_ms": 0,
}


@router.get("/health", response_model=HealthResponse)
async def health_check(session=Depends(get_session)):
    """Comprehensive health check distinguishing DB, artifacts, GPU, and model manager."""
    checks = {}

    try:
        await session.execute(text("SELECT 1"))
        checks["database"] = {"status": "healthy", "message": "Connected"}
    except Exception:
        checks["database"] = {"status": "unhealthy", "message": "Database connection failed"}

    artifacts_exist = os.path.exists(settings.artifacts_dir)
    checks["artifacts"] = {
        "status": "healthy" if artifacts_exist else "warning",
        "message": (
            "Artifacts directory available"
            if artifacts_exist
            else (
                "Artifacts directory missing (demo fallback mode active)"
                if settings.enable_fallback_models
                else "Artifacts directory missing"
            )
        ),
    }

    gpu_available = torch.cuda.is_available()
    checks["gpu"] = {
        "status": "healthy" if gpu_available else "warning",
        "message": f"CUDA {'available' if gpu_available else 'not available'}",
        "device_count": torch.cuda.device_count() if gpu_available else 0,
    }

    manager = get_model_manager()
    loaded_models = manager.list_loaded_models()
    fallback_loaded = [
        mid for mid in loaded_models if getattr(manager._loaded_models.get(mid), "is_fallback", False)
    ]
    checks["model_manager"] = {
        "status": "healthy",
        "loaded_models": loaded_models,
        "max_loaded": manager.max_loaded_models,
        "max_concurrent": settings.max_concurrent_requests,
        "fallback_enabled": settings.enable_fallback_models,
        "fallback_active": len(fallback_loaded) > 0,
    }

    if checks["database"]["status"] == "unhealthy":
        status = "unhealthy"
    elif any(c["status"] != "healthy" for c in checks.values()):
        status = "degraded"
    else:
        status = "healthy"

    return HealthResponse(
        status=status,
        timestamp=time.time(),
        version="1.0.0",
        checks=checks,
    )


@router.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    """Get system, GPU, model, and request metrics."""
    cpu_percent = psutil.cpu_percent(interval=0.05)
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage("/")

    system = SystemMetrics(
        cpu_percent=cpu_percent,
        memory={
            "total_gb": memory.total / 1e9,
            "available_gb": memory.available / 1e9,
            "used_percent": memory.percent,
        },
        disk={
            "total_gb": disk.total / 1e9,
            "free_gb": disk.free / 1e9,
            "used_percent": (disk.used / disk.total) * 100,
        },
    )

    gpu: dict = {}
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            gpu[f"gpu_{i}"] = {
                "name": torch.cuda.get_device_name(i),
                "memory_allocated_gb": torch.cuda.memory_allocated(i) / 1e9,
                "memory_reserved_gb": torch.cuda.memory_reserved(i) / 1e9,
                "memory_total_gb": torch.cuda.get_device_properties(i).total_memory / 1e9,
            }
    else:
        gpu = {"status": "not_available"}

    manager = get_model_manager()
    models = ModelMetrics(
        loaded=manager.list_loaded_models(),
        max_loaded=manager.max_loaded_models,
    )

    request = RequestMetrics(
        total=_request_stats["total"],
        success=_request_stats["success"],
        failed=_request_stats["failed"],
        active=max(0, _request_stats["active"]),
        total_tokens=_request_stats["total_tokens"],
        total_generation_time_ms=_request_stats["total_generation_time_ms"],
        success_rate=(
            _request_stats["success"] / _request_stats["total"]
            if _request_stats["total"] > 0
            else 0.0
        ),
        avg_generation_time_ms=(
            _request_stats["total_generation_time_ms"] / _request_stats["success"]
            if _request_stats["success"] > 0
            else 0.0
        ),
    )

    return MetricsResponse(
        timestamp=time.time(),
        system=system,
        gpu=gpu,
        models=models,
        requests=request,
    )


def record_request_start():
    _request_stats["total"] += 1
    _request_stats["active"] += 1


def record_request_end(success: bool, tokens: int = 0, generation_time_ms: int = 0):
    _request_stats["active"] = max(0, _request_stats["active"] - 1)
    if success:
        _request_stats["success"] += 1
        _request_stats["total_tokens"] += tokens
        _request_stats["total_generation_time_ms"] += generation_time_ms
    else:
        _request_stats["failed"] += 1


def reset_request_stats():
    for k in _request_stats:
        _request_stats[k] = 0


@router.get("/ready", response_model=ReadinessResponse)
async def readiness_check(session=Depends(get_session)):
    """Readiness check verifying DB connectivity and registered models."""
    try:
        await session.execute(text("SELECT 1"))
    except Exception:
        return ReadinessResponse(ready=False, reason="Database unavailable")

    registry = get_registry()
    models = registry.list_models(active_only=True)
    if not models:
        return ReadinessResponse(ready=False, reason="No active models registered")

    return ReadinessResponse(ready=True, reason=f"Models available: {len(models)}")


@router.get("/live", response_model=LivenessResponse)
async def liveness_check():
    """Liveness check."""
    return LivenessResponse(alive=True)
