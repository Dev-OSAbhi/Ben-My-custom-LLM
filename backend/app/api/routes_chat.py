"""API routes for chat generation and cancellation."""

import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException

from backend.app.db import get_session
from backend.app.middleware.auth import get_current_user_id
from backend.app.schemas.chat import ChatRequest, ChatResponse
from backend.app.services.chat_service import ChatService, ChatServiceError

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    session=Depends(get_session),
    user_id: Optional[uuid.UUID] = Depends(get_current_user_id),
):
    """Generate a chat response (non-streaming)."""
    service = ChatService(session)
    try:
        return await service.chat(request, user_id=user_id)
    except ChatServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)


@router.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    session=Depends(get_session),
    user_id: Optional[uuid.UUID] = Depends(get_current_user_id),
):
    """Generate a chat response with Server-Sent Events (SSE) streaming."""
    service = ChatService(session)
    try:
        return await service.chat_stream(request, user_id=user_id)
    except ChatServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)


@router.post("/chat/cancel/{generation_id}")
async def cancel_chat_generation(
    generation_id: str,
    session=Depends(get_session),
    user_id: Optional[uuid.UUID] = Depends(get_current_user_id),
):
    """Cancel an ongoing generation."""
    service = ChatService(session)
    return await service.cancel_generation(generation_id, user_id=user_id)


@router.post("/generations/{generation_id}/cancel")
async def cancel_generation(
    generation_id: str,
    session=Depends(get_session),
    user_id: Optional[uuid.UUID] = Depends(get_current_user_id),
):
    """Cancel an ongoing generation (REST alias)."""
    service = ChatService(session)
    return await service.cancel_generation(generation_id, user_id=user_id)
