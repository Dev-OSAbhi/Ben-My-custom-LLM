"""Health and metrics schemas."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    timestamp: float
    version: str
    checks: Dict[str, Any]


class ReadinessResponse(BaseModel):
    """Readiness check response."""
    ready: bool
    reason: Optional[str] = None


class LivenessResponse(BaseModel):
    """Liveness check response."""
    alive: bool


class SystemMetrics(BaseModel):
    """System metrics."""
    cpu_percent: float
    memory: Dict[str, float]
    disk: Dict[str, float]


class GPUMetrics(BaseModel):
    """GPU metrics."""
    device: str
    memory_allocated_gb: float
    memory_reserved_gb: float
    memory_free_gb: float
    utilization_percent: float
    temperature_c: Optional[float] = None


class ModelMetrics(BaseModel):
    """Model metrics."""
    loaded: List[str]
    max_loaded: int


class RequestMetrics(BaseModel):
    """Request metrics."""
    total: int
    success: int
    failed: int
    active: int
    total_tokens: int
    total_generation_time_ms: int
    success_rate: float
    avg_generation_time_ms: float


class MetricsResponse(BaseModel):
    """Full metrics response."""
    timestamp: float
    system: SystemMetrics
    gpu: Dict[str, Any]
    models: ModelMetrics
    requests: RequestMetrics
