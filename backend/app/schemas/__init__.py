"""Schema package exports."""

from backend.app.schemas.chat import (
    CancelGenerationRequest,
    ChatRequest,
    ChatResponse,
    ChatStreamChunk,
    GenerationConfig,
    StreamEvent,
)
from backend.app.schemas.conversation import (
    ConversationCreate,
    ConversationListResponse,
    ConversationResponse,
    ConversationUpdate,
    MessageListResponse,
    MessageResponse,
)
from backend.app.schemas.health import (
    GPUMetrics,
    HealthResponse,
    LivenessResponse,
    MetricsResponse,
    ModelMetrics,
    ReadinessResponse,
    RequestMetrics,
    SystemMetrics,
)
from backend.app.schemas.model import (
    ModelDetailResponse,
    ModelListResponse,
    ModelLoadRequest,
    ModelLoadResponse,
    ModelMetadata,
    ModelStatusResponse,
)

__all__ = [
    # Model schemas
    "ModelMetadata",
    "ModelListResponse",
    "ModelDetailResponse",
    "ModelLoadRequest",
    "ModelLoadResponse",
    "ModelStatusResponse",
    # Chat schemas
    "ChatRequest",
    "ChatResponse",
    "ChatStreamChunk",
    "GenerationConfig",
    "StreamEvent",
    "CancelGenerationRequest",
    # Conversation schemas
    "ConversationCreate",
    "ConversationUpdate",
    "ConversationResponse",
    "ConversationListResponse",
    "MessageResponse",
    "MessageListResponse",
    # Health schemas
    "HealthResponse",
    "ReadinessResponse",
    "LivenessResponse",
    "MetricsResponse",
    "SystemMetrics",
    "GPUMetrics",
    "ModelMetrics",
    "RequestMetrics",
]
