"""Chat schemas."""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class GenerationConfig(BaseModel):
    """Generation configuration."""
    max_new_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_k: int = Field(default=50, ge=0, le=100)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, gt=0.0, le=2.0)
    stop_tokens: Optional[List[str]] = None
    stop_sequences: Optional[List[List[int]]] = None


class ChatRequest(BaseModel):
    """Chat request."""
    model: str
    conversation_id: Optional[str] = None
    message: str = Field(..., min_length=1, max_length=32000)
    generation: Optional[GenerationConfig] = None
    stream: bool = True


class ChatResponse(BaseModel):
    """Non-streaming chat response."""
    generation_id: str
    conversation_id: str
    message: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    generation_time_ms: int


class ChatStreamChunk(BaseModel):
    """Streaming chat chunk."""
    text: str
    generation_id: str
    is_final: bool
    finish_reason: Optional[Literal["stop", "length", "cancelled", "error"]] = None


class StreamEvent(BaseModel):
    """Server-sent event."""
    event: Literal["token", "done", "error"]
    data: dict


class CancelGenerationRequest(BaseModel):
    """Request to cancel generation."""
    generation_id: str
