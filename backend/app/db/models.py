"""Database models using cross-database SQLAlchemy 2.0 types."""

import uuid
from datetime import datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel
from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()

JSONType = JSON().with_variant(JSONB, "postgresql")


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class MessageStatus(str, Enum):
    COMPLETE = "complete"
    STREAMING = "streaming"
    CANCELLED = "cancelled"
    FAILED = "failed"


class Model(Base):
    """Model registry table."""

    __tablename__ = "models"

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_key = Column(String(100), unique=True, nullable=False, index=True)
    display_name = Column(String(200), nullable=False)
    description = Column(Text)
    architecture = Column(String(100))
    parameter_count = Column(BigInteger)
    checkpoint_path = Column(String(500))
    tokenizer_path = Column(String(500))
    context_length = Column(Integer, default=2048)
    dtype = Column(String(20), default="bfloat16")
    training_stage = Column(String(50))
    base_model_id = Column(Uuid(as_uuid=True), ForeignKey("models.id"), nullable=True)
    version = Column(String(50), default="1.0.0")
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    conversations = relationship("Conversation", back_populates="model")
    messages = relationship("Message", back_populates="model")
    base_model = relationship("Model", remote_side=[id], backref="derived_models")


class Conversation(Base):
    """Conversation table."""

    __tablename__ = "conversations"

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    title = Column(String(500))
    model_id = Column(Uuid(as_uuid=True), ForeignKey("models.id"), nullable=True)
    model_key = Column(String(100), nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    model = relationship("Model", back_populates="conversations")
    messages = relationship(
        "Message",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.created_at",
    )


class Message(Base):
    """Message table."""

    __tablename__ = "messages"

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    conversation_id = Column(
        Uuid(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role = Column(String(20), nullable=False)
    content = Column(Text, nullable=False)
    status = Column(String(20), default=MessageStatus.COMPLETE.value, nullable=False)
    model_id = Column(Uuid(as_uuid=True), ForeignKey("models.id"), nullable=True)
    model_key = Column(String(100), nullable=True)
    prompt_tokens = Column(Integer, nullable=True)
    completion_tokens = Column(Integer, nullable=True)
    total_tokens = Column(Integer, nullable=True)
    generation_time_ms = Column(Integer, nullable=True)
    error_message = Column(Text, nullable=True)
    # Named extra_metadata on ORM class so Declarative Base.metadata is not shadowed
    extra_metadata = Column("metadata", JSONType, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)

    conversation = relationship("Conversation", back_populates="messages")
    model = relationship("Model", back_populates="messages")

    __table_args__ = (
        Index("ix_messages_conversation_created", "conversation_id", "created_at"),
        Index("ix_messages_status", "status"),
    )


class RateLimitEntry(Base):
    """Persistent sliding-window rate limit request log."""

    __tablename__ = "rate_limits"

    id = Column(Integer, primary_key=True, autoincrement=True)
    client_key = Column(String(200), nullable=False, index=True)
    timestamp = Column(Float, nullable=False, index=True)

    __table_args__ = (Index("ix_rate_limits_key_ts", "client_key", "timestamp"),)


# Legacy Pydantic schemas kept for backward compatibility
class ModelBase(BaseModel):
    model_key: str
    display_name: str
    description: Optional[str] = None
    architecture: Optional[str] = None
    parameter_count: Optional[int] = None
    context_length: int = 2048


class ModelCreate(ModelBase):
    checkpoint_path: str
    tokenizer_path: str
    dtype: str = "bfloat16"
    training_stage: str = "pretrained"
    base_model_id: Optional[str] = None
    version: str = "1.0.0"
    is_active: bool = True


class ModelResponse(ModelBase):
    id: str
    checkpoint_path: str
    tokenizer_path: str
    dtype: str
    training_stage: str
    base_model_id: Optional[str] = None
    version: str
    is_active: bool
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class ConversationBase(BaseModel):
    title: Optional[str] = None
    model_key: str


class ConversationCreate(ConversationBase):
    pass


class ConversationUpdate(BaseModel):
    title: Optional[str] = None


class ConversationResponse(ConversationBase):
    id: str
    model_id: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    message_count: int = 0

    class Config:
        from_attributes = True


class MessageBase(BaseModel):
    role: str
    content: str


class MessageCreate(MessageBase):
    pass


class MessageResponse(MessageBase):
    id: str
    conversation_id: str
    status: str
    model_key: Optional[str] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    generation_time_ms: Optional[int] = None
    error_message: Optional[str] = None
    metadata: Optional[dict] = None
    created_at: datetime

    class Config:
        from_attributes = True


class ConversationWithMessages(ConversationResponse):
    messages: List[MessageResponse] = []

    class Config:
        from_attributes = True
