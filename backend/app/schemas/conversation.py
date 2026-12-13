"""Conversation schemas."""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel


class ConversationCreate(BaseModel):
    """Request to create a conversation."""
    title: Optional[str] = None
    model_key: str


class ConversationUpdate(BaseModel):
    """Request to update a conversation."""
    title: Optional[str] = None


class MessageResponse(BaseModel):
    """Message response."""
    id: str
    conversation_id: str
    role: str
    content: str
    status: str
    model_key: Optional[str] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    generation_time_ms: Optional[int] = None
    error_message: Optional[str] = None
    metadata: Optional[dict] = None
    created_at: datetime


class ConversationResponse(BaseModel):
    """Conversation response."""
    id: str
    user_id: Optional[str] = None
    title: Optional[str] = None
    model_key: str
    model_id: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    message_count: int = 0
    messages: Optional[List[MessageResponse]] = None


class ConversationListResponse(BaseModel):
    """List conversations response."""
    conversations: List[ConversationResponse]
    total: int
    limit: int
    offset: int


class MessageListResponse(BaseModel):
    """List messages response."""
    messages: List[MessageResponse]


ConversationResponse.model_rebuild()
