"""API routes for chat generation and cancellation."""

from fastapi import APIRouter, Depends, HTTPException

from backend.app.db import get_session
from backend.app.schemas.chat import ChatRequest, ChatResponse
from backend.app.services.chat_service import ChatService, ChatServiceError

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    session=Depends(get_session),
):
    """Generate a chat response (non-streaming)."""
    service = ChatService(session)
    try:
        return await service.chat(request)
    except ChatServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)


@router.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    session=Depends(get_session),
):
    """Generate a chat response with Server-Sent Events (SSE) streaming."""
    service = ChatService(session)
    try:
        return await service.chat_stream(request)
    except ChatServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)


@router.post("/chat/cancel/{generation_id}")
async def cancel_chat_generation(
    generation_id: str,
    session=Depends(get_session),
):
    """Cancel an ongoing generation."""
    service = ChatService(session)
    return await service.cancel_generation(generation_id)


@router.post("/generations/{generation_id}/cancel")
async def cancel_generation(
    generation_id: str,
    session=Depends(get_session),
):
    """Cancel an ongoing generation (REST alias)."""
    service = ChatService(session)
    return await service.cancel_generation(generation_id)
