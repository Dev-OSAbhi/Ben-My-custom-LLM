"""Model registry for managing multiple models with JSON persistence."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from backend.app.config import ModelConfig as BackendModelConfig
from backend.app.config import settings

logger = logging.getLogger(__name__)


@dataclass
class ModelMetadata:
    """Metadata for a registered model."""
    model_id: str
    display_name: str
    description: str
    architecture: str
    parameter_count: int
    checkpoint_path: str
    tokenizer_path: str
    context_length: int
    dtype: str
    training_stage: str  # pretrained, instruction_tuned
    base_model_id: Optional[str] = None
    version: str = "1.0.0"
    is_active: bool = True

    def to_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "display_name": self.display_name,
            "description": self.description,
            "architecture": self.architecture,
            "parameter_count": self.parameter_count,
            "checkpoint_path": self.checkpoint_path,
            "tokenizer_path": self.tokenizer_path,
            "context_length": self.context_length,
            "dtype": self.dtype,
            "training_stage": self.training_stage,
            "base_model_id": self.base_model_id,
            "version": self.version,
            "is_active": self.is_active,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ModelMetadata":
        return cls(**data)

    def to_backend_config(self) -> BackendModelConfig:
        return BackendModelConfig(
            model_id=self.model_id,
            display_name=self.display_name,
            description=self.description,
            checkpoint_path=self.checkpoint_path,
            tokenizer_path=self.tokenizer_path,
            context_length=self.context_length,
            parameter_count=self.parameter_count,
            is_active=self.is_active,
        )


class ModelRegistry:
    """Registry for managing model metadata and configurations with disk persistence."""

    def __init__(self, registry_path: Optional[Path] = None):
        self.registry_path = Path(registry_path or settings.model_registry_path)
        self.models: Dict[str, ModelMetadata] = {}
        self.reload()

    def reload(self):
        """Reload registry from disk."""
        self.models = {}
        if self.registry_path.exists():
            try:
                with open(self.registry_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for model_data in data.get("models", []):
                    metadata = ModelMetadata.from_dict(model_data)
                    self.models[metadata.model_id] = metadata
                logger.info(f"Loaded {len(self.models)} models from registry {self.registry_path}")
            except Exception as e:
                logger.error(f"Failed to load model registry from {self.registry_path}: {e}")

    def _save(self):
        """Save registry atomically to disk."""
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        data = {"models": [m.to_dict() for m in self.models.values()]}
        tmp_path = self.registry_path.with_suffix(".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        tmp_path.replace(self.registry_path)

    def register(self, metadata: ModelMetadata) -> ModelMetadata:
        """Register a new model and persist to disk."""
        self.models[metadata.model_id] = metadata
        self._save()
        logger.info(f"Registered model: {metadata.model_id}")
        return metadata

    def unregister(self, model_id: str) -> bool:
        """Unregister a model and persist to disk."""
        if model_id in self.models:
            del self.models[model_id]
            self._save()
            logger.info(f"Unregistered model: {model_id}")
            return True
        return False

    def get(self, model_id: str) -> Optional[ModelMetadata]:
        """Get model metadata by ID."""
        return self.models.get(model_id)

    def list_models(self, active_only: bool = True) -> List[ModelMetadata]:
        """List all registered models."""
        models = list(self.models.values())
        if active_only:
            models = [m for m in models if m.is_active]
        return sorted(models, key=lambda m: m.model_id)

    def update(self, model_id: str, **kwargs) -> Optional[ModelMetadata]:
        """Update model metadata and persist."""
        if model_id in self.models:
            metadata = self.models[model_id]
            for key, value in kwargs.items():
                if hasattr(metadata, key):
                    setattr(metadata, key, value)
            self._save()
            return metadata
        return None

    def set_active(self, model_id: str, active: bool) -> Optional[ModelMetadata]:
        """Set model active status."""
        return self.update(model_id, is_active=active)


_registry: Optional[ModelRegistry] = None


def get_registry(registry_path: Optional[Path] = None) -> ModelRegistry:
    """Get or create global model registry."""
    global _registry
    if _registry is None:
        _registry = ModelRegistry(registry_path)
    return _registry


def reset_registry(registry_path: Optional[Path] = None):
    """Reset global registry (used in tests or reloading config)."""
    global _registry
    _registry = ModelRegistry(registry_path) if registry_path is not None else None
