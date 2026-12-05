"""Model service for handling model registry and lifecycle operations."""

from typing import List

from backend.app.model_manager import get_model_manager, get_registry
from backend.app.model_manager.registry import ModelMetadata
from backend.app.schemas.model import (
    ModelDetailResponse,
    ModelListResponse,
    ModelLoadResponse,
    ModelStatusResponse,
)
from backend.app.schemas.model import (
    ModelMetadata as ModelMetadataSchema,
)


class ModelServiceError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class ModelService:
    """Service for handling model operations."""

    def __init__(self):
        self.manager = get_model_manager()
        self.registry = get_registry()

    async def list_models(self, active_only: bool = True) -> ModelListResponse:
        models = self.registry.list_models(active_only=active_only)
        schemas = [ModelMetadataSchema(**m.to_dict()) for m in models]
        return ModelListResponse(models=schemas, total=len(schemas))

    async def get_model(self, model_id: str) -> ModelDetailResponse:
        metadata = self.registry.get(model_id)
        if not metadata:
            raise ModelServiceError(f"Model not found: {model_id}", status_code=404)

        info = await self.manager.get_model_info(model_id)
        if not info:
            raise ModelServiceError(f"Model not found: {model_id}", status_code=404)

        return ModelDetailResponse(**info)

    async def load_model(self, model_id: str) -> ModelLoadResponse:
        metadata = self.registry.get(model_id)
        if not metadata:
            raise ModelServiceError(f"Model not found: {model_id}", status_code=404)
        try:
            await self.manager.get_model(model_id)
            return ModelLoadResponse(status="loaded", model_id=model_id)
        except FileNotFoundError as exc:
            raise ModelServiceError(f"Model artifacts missing for '{model_id}'", status_code=503) from exc
        except RuntimeError as exc:
            raise ModelServiceError(str(exc), status_code=409) from exc
        except Exception as exc:
            raise ModelServiceError(f"Failed to load model: {model_id}", status_code=500) from exc

    async def unload_model(self, model_id: str) -> ModelLoadResponse:
        metadata = self.registry.get(model_id)
        if not metadata:
            raise ModelServiceError(f"Model not found: {model_id}", status_code=404)
        try:
            success = await self.manager.unload_model(model_id)
        except RuntimeError as exc:
            raise ModelServiceError(str(exc), status_code=409) from exc

        if not success:
            raise ModelServiceError(f"Model not loaded: {model_id}", status_code=404)
        return ModelLoadResponse(status="unloaded", model_id=model_id)

    async def get_model_status(self, model_id: str) -> ModelStatusResponse:
        metadata = self.registry.get(model_id)
        if not metadata:
            raise ModelServiceError(f"Model not found: {model_id}", status_code=404)

        return ModelStatusResponse(
            model_id=model_id,
            loaded=self.manager.is_loaded(model_id),
            device=str(self.manager.device),
            dtype=str(self.manager.dtype),
        )

    async def register_model(self, metadata: ModelMetadata) -> ModelMetadata:
        return self.registry.register(metadata)

    async def unregister_model(self, model_id: str) -> bool:
        return self.registry.unregister(model_id)

    async def preload_models(self, model_ids: List[str]):
        await self.manager.preload_models(model_ids)

    async def clear_cache(self):
        await self.manager.clear_cache()

    def list_loaded_models(self) -> List[str]:
        return self.manager.list_loaded_models()
