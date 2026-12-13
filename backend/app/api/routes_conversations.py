"""API routes for conversation management."""

import uuid
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.app.db import get_session
from backend.app.middleware.auth import get_current_user_id
from backend.app.schemas.conversation import (
    ConversationCreate,
    ConversationListResponse,
    ConversationResponse,
    ConversationUpdate,
    MessageResponse,
)
from backend.app.services.conversation_service import (
    ConversationService,
    ConversationServiceError,
)

router = APIRouter(prefix="/api/conversations", tags=["conversations"])


@router.post("", response_model=ConversationResponse)
async def create_conversation(
    request: ConversationCreate,
    session=Depends(get_session),
    user_id: Optional[uuid.UUID] = Depends(get_current_user_id),
):
    """Create a new conversation."""
    service = ConversationService(session)
    try:
        return await service.create_conversation(request, user_id=user_id)
    except ConversationServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)


@router.get("", response_model=ConversationListResponse)
async def list_conversations(
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    model_key: Optional[str] = Query(None),
    session=Depends(get_session),
    user_id: Optional[uuid.UUID] = Depends(get_current_user_id),
):
    """List conversations with pagination."""
    service = ConversationService(session)
    return await service.list_conversations(
        limit=limit, offset=offset, model_key=model_key, user_id=user_id
    )


@router.get("/{conversation_id}", response_model=ConversationResponse)
async def get_conversation(
    conversation_id: str,
    include_messages: bool = Query(False),
    session=Depends(get_session),
    user_id: Optional[uuid.UUID] = Depends(get_current_user_id),
):
    """Get a conversation by ID."""
    service = ConversationService(session)
    try:
        return await service.get_conversation(
            conversation_id, include_messages=include_messages, user_id=user_id
        )
    except ConversationServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)


@router.patch("/{conversation_id}", response_model=ConversationResponse)
async def update_conversation(
    conversation_id: str,
    request: ConversationUpdate,
    session=Depends(get_session),
    user_id: Optional[uuid.UUID] = Depends(get_current_user_id),
):
    """Update a conversation (e.g., title)."""
    service = ConversationService(session)
    try:
        return await service.update_conversation(conversation_id, request, user_id=user_id)
    except ConversationServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)


@router.delete("/{conversation_id}")
async def delete_conversation(
    conversation_id: str,
    session=Depends(get_session),
    user_id: Optional[uuid.UUID] = Depends(get_current_user_id),
):
    """Delete a conversation and all its messages."""
    service = ConversationService(session)
    try:
        return await service.delete_conversation(conversation_id, user_id=user_id)
    except ConversationServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)


@router.get("/{conversation_id}/messages", response_model=List[MessageResponse])
async def get_conversation_messages(
    conversation_id: str,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    session=Depends(get_session),
    user_id: Optional[uuid.UUID] = Depends(get_current_user_id),
):
    """Get messages for a conversation."""
    service = ConversationService(session)
    try:
        return await service.get_conversation_messages(
            conversation_id, limit=limit, offset=offset, user_id=user_id
        )
    except ConversationServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
