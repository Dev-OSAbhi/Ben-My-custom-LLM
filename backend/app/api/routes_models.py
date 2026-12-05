"""API routes for model management."""

from fastapi import APIRouter, HTTPException, Query

from backend.app.schemas.model import (
    ModelDetailResponse,
    ModelListResponse,
    ModelLoadResponse,
    ModelStatusResponse,
)
from backend.app.services.model_service import ModelService, ModelServiceError

router = APIRouter(prefix="/api/models", tags=["models"])


@router.get("", response_model=ModelListResponse)
async def list_models(
    active_only: bool = Query(True, description="Only show active models"),
):
    """List all available models."""
    service = ModelService()
    return await service.list_models(active_only=active_only)


@router.get("/{model_id}", response_model=ModelDetailResponse)
async def get_model(model_id: str):
    """Get detailed information about a model."""
    service = ModelService()
    try:
        return await service.get_model(model_id)
    except ModelServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)


@router.post("/{model_id}/load", response_model=ModelLoadResponse)
async def load_model(model_id: str):
    """Preload a model into memory."""
    service = ModelService()
    try:
        return await service.load_model(model_id)
    except ModelServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)


@router.post("/{model_id}/unload", response_model=ModelLoadResponse)
async def unload_model(model_id: str):
    """Unload a model from memory."""
    service = ModelService()
    try:
        return await service.unload_model(model_id)
    except ModelServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)


@router.get("/{model_id}/status", response_model=ModelStatusResponse)
async def get_model_status(model_id: str):
    """Get model loading status."""
    service = ModelService()
    try:
        return await service.get_model_status(model_id)
    except ModelServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
