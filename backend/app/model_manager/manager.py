"""Model manager for loading, caching, and serving models under single-GPU constraints."""

import asyncio
import logging
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator, Dict, List, Optional, Union

import torch

from backend.app.config import settings
from backend.app.model_manager.fallback import FallbackInferenceEngine
from backend.app.model_manager.loader import ModelLoader
from backend.app.model_manager.registry import ModelMetadata, get_registry
from models.inference import InferenceEngine

logger = logging.getLogger(__name__)

EngineType = Union[InferenceEngine, FallbackInferenceEngine]


def _resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available; falling back to CPU")
        return torch.device("cpu")
    return torch.device(requested)


def _resolve_dtype(requested: str, device: torch.device) -> torch.dtype:
    if device.type == "cpu":
        return torch.float32
    return getattr(torch, requested, torch.bfloat16)


class ModelManager:
    """
    Manages model loading, LRU caching, and in-flight request safety.

    Enforces single-GPU residency (max_loaded_models=1 by default) and ensures
    models with active in-flight generation requests cannot be evicted.
    """

    def __init__(
        self,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        max_loaded_models: Optional[int] = None,
    ):
        self.device = device or _resolve_device(settings.device)
        self.dtype = dtype or _resolve_dtype(settings.dtype, self.device)
        self.max_loaded_models = max_loaded_models if max_loaded_models is not None else settings.max_loaded_models

        self._loaded_models: Dict[str, EngineType] = {}
        self._load_locks: Dict[str, asyncio.Lock] = {}
        self._global_lock = asyncio.Lock()
        self._usage_order: List[str] = []
        self._active_requests: Dict[str, int] = defaultdict(int)

        self.registry = get_registry()
        self.loader = ModelLoader(self.device, self.dtype)

    async def get_model(self, model_id: str) -> EngineType:
        """Get a model by ID, loading it if necessary."""
        self.registry = get_registry()

        async with self._global_lock:
            if model_id in self._loaded_models:
                self._touch(model_id)
                return self._loaded_models[model_id]
            if model_id not in self._load_locks:
                self._load_locks[model_id] = asyncio.Lock()
            lock = self._load_locks[model_id]

        async with lock:
            async with self._global_lock:
                if model_id in self._loaded_models:
                    self._touch(model_id)
                    return self._loaded_models[model_id]

            engine = await self._load_model(model_id)
            await self._add_to_cache(model_id, engine)
            return engine

    @asynccontextmanager
    async def use_model(self, model_id: str) -> AsyncGenerator[EngineType, None]:
        """Acquire a loaded model while preventing eviction during active inference."""
        engine = await self.get_model(model_id)
        async with self._global_lock:
            self._active_requests[model_id] += 1
        try:
            yield engine
        finally:
            async with self._global_lock:
                self._active_requests[model_id] = max(0, self._active_requests[model_id] - 1)

    async def _load_model(self, model_id: str) -> EngineType:
        """Load model from checkpoint."""
        metadata = self.registry.get(model_id)
        if not metadata:
            raise ValueError(f"Model not found in registry: {model_id}")
        if not metadata.is_active:
            raise ValueError(f"Model is inactive: {model_id}")

        checkpoint_path = Path(metadata.checkpoint_path)
        tokenizer_path = Path(metadata.tokenizer_path)

        if not checkpoint_path.exists() or not tokenizer_path.exists():
            if settings.enable_fallback_models:
                logger.warning(
                    f"Artifacts missing for '{model_id}' ({checkpoint_path} / {tokenizer_path}); "
                    "loading FallbackInferenceEngine in demo mode."
                )
                return FallbackInferenceEngine(metadata)
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Checkpoint not found for model '{model_id}'")
            raise FileNotFoundError(f"Tokenizer not found for model '{model_id}'")

        logger.info(f"Loading model {model_id}")
        loop = asyncio.get_running_loop()
        engine = await loop.run_in_executor(
            None,
            self._load_model_sync,
            checkpoint_path,
            tokenizer_path,
        )
        logger.info(f"Loaded model {model_id}")
        return engine

    def _load_model_sync(
        self,
        checkpoint_path: Path,
        tokenizer_path: Path,
    ) -> InferenceEngine:
        """Synchronous model loading executed in worker thread."""
        return InferenceEngine.from_checkpoint(
            str(checkpoint_path),
            str(tokenizer_path),
            self.device,
            self.dtype,
        )

    async def _add_to_cache(self, model_id: str, engine: EngineType):
        """Add model to cache, evicting LRU idle models if at capacity."""
        async with self._global_lock:
            while len(self._loaded_models) >= self.max_loaded_models:
                evicted = await self._evict_lru()
                if not evicted:
                    raise RuntimeError(
                        "Cannot load requested model: GPU capacity full with active in-flight requests."
                    )
            self._loaded_models[model_id] = engine
            self._touch(model_id)

    def _touch(self, model_id: str):
        if model_id in self._usage_order:
            self._usage_order.remove(model_id)
        self._usage_order.append(model_id)

    async def _evict_lru(self) -> bool:
        """Evict the least recently used model that has no active requests."""
        for idx, candidate in enumerate(self._usage_order):
            if self._active_requests.get(candidate, 0) == 0:
                self._usage_order.pop(idx)
                if candidate in self._loaded_models:
                    logger.info(f"Evicting idle model {candidate} from cache")
                    del self._loaded_models[candidate]
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                return True
        return False

    async def unload_model(self, model_id: str) -> bool:
        """Manually unload an idle model from cache."""
        async with self._global_lock:
            if model_id not in self._loaded_models:
                return False
            if self._active_requests.get(model_id, 0) > 0:
                raise RuntimeError(f"Cannot unload model '{model_id}' while requests are active")
            del self._loaded_models[model_id]
            if model_id in self._usage_order:
                self._usage_order.remove(model_id)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info(f"Unloaded model {model_id}")
            return True

    async def preload_models(self, model_ids: List[str]):
        """Preload models (respecting max_loaded_models)."""
        for model_id in model_ids:
            try:
                await self.get_model(model_id)
            except Exception as e:
                logger.error(f"Failed to preload model {model_id}: {e}")

    def list_loaded_models(self) -> List[str]:
        return list(self._loaded_models.keys())

    def is_loaded(self, model_id: str) -> bool:
        return model_id in self._loaded_models

    def active_request_count(self, model_id: str) -> int:
        return self._active_requests.get(model_id, 0)

    async def get_model_info(self, model_id: str) -> Optional[dict]:
        """Get metadata and runtime status for a model."""
        self.registry = get_registry()
        metadata = self.registry.get(model_id)
        if not metadata:
            return None

        info = metadata.to_dict()
        info["loaded"] = model_id in self._loaded_models
        info["device"] = str(self.device)
        info["dtype_runtime"] = str(self.dtype)

        if model_id in self._loaded_models:
            engine = self._loaded_models[model_id]
            info["parameter_count"] = engine.model.num_parameters()

        return info

    async def clear_cache(self):
        """Clear all loaded idle models."""
        async with self._global_lock:
            self._loaded_models.clear()
            self._usage_order.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("Cleared model cache")


_model_manager: Optional[ModelManager] = None


def get_model_manager() -> ModelManager:
    """Get or create global model manager."""
    global _model_manager
    if _model_manager is None:
        _model_manager = ModelManager(max_loaded_models=settings.max_loaded_models)
    return _model_manager


def set_model_manager(manager: Optional[ModelManager]):
    """Override global model manager (for tests)."""
    global _model_manager
    _model_manager = manager


async def init_model_manager():
    """Initialize model manager on startup."""
    get_registry(Path(settings.model_registry_path))
    get_model_manager()
    await register_default_models()
    logger.info("Model manager initialized")


async def register_default_models():
    """Discover and register default models from artifacts directory if not already registered."""
    registry = get_registry()
    artifacts_dir = Path(settings.artifacts_dir)
    base_tokenizer = artifacts_dir / "tokenizer"

    def _inspect_checkpoint(ckpt_path: Path) -> tuple[int, int]:
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = checkpoint.get("config", {})
        if isinstance(cfg, dict) and "model" in cfg:
            cfg = cfg["model"]
        context_length = int(cfg.get("context_length", 2048)) if isinstance(cfg, dict) else 2048
        param_count = 0
        if "model" in checkpoint and isinstance(checkpoint["model"], dict):
            param_count = sum(p.numel() for p in checkpoint["model"].values())
        return param_count, context_length

    base_checkpoint = artifacts_dir / "gpt-base" / "model.pt"
    if base_checkpoint.exists() and base_tokenizer.exists() and not registry.get("gpt-base"):
        param_count, ctx_len = _inspect_checkpoint(base_checkpoint)
        registry.register(
            ModelMetadata(
                model_id="gpt-base",
                display_name="GPT Base (150M)",
                description="Base pretrained decoder-only Transformer model",
                architecture="decoder_transformer",
                parameter_count=param_count,
                checkpoint_path=str(base_checkpoint),
                tokenizer_path=str(base_tokenizer),
                context_length=ctx_len,
                dtype="bfloat16",
                training_stage="pretrained",
            )
        )

    instruct_checkpoint = artifacts_dir / "gpt-instruct" / "model.pt"
    if instruct_checkpoint.exists() and base_tokenizer.exists() and not registry.get("gpt-instruct"):
        param_count, ctx_len = _inspect_checkpoint(instruct_checkpoint)
        registry.register(
            ModelMetadata(
                model_id="gpt-instruct",
                display_name="GPT Instruct (150M)",
                description="Instruction-tuned Q&A model initialized from gpt-base",
                architecture="decoder_transformer",
                parameter_count=param_count,
                checkpoint_path=str(instruct_checkpoint),
                tokenizer_path=str(base_tokenizer),
                context_length=ctx_len,
                dtype="bfloat16",
                training_stage="instruction_tuned",
                base_model_id="gpt-base",
            )
        )

    # Fallback registration in-memory when no trained checkpoints exist yet,
    # keeping artifacts/model_registry.json clean for future real checkpoints.
    if settings.enable_fallback_models and not registry.list_models(active_only=True):
        logger.warning(
            "No trained checkpoints found in %s; registering in-memory fallback demo models "
            "(gpt-instruct, gpt-base).",
            artifacts_dir,
        )
        registry.models["gpt-instruct"] = ModelMetadata(
            model_id="gpt-instruct",
            display_name="GPT Instruct (Demo Fallback)",
            description="Instruction-tuned Q&A assistant (Demo fallback until checkpoints are trained)",
            architecture="decoder_transformer",
            parameter_count=153877248,
            checkpoint_path=str(instruct_checkpoint),
            tokenizer_path=str(base_tokenizer),
            context_length=2048,
            dtype="bfloat16",
            training_stage="instruction_tuned",
            base_model_id="gpt-base",
        )
        registry.models["gpt-base"] = ModelMetadata(
            model_id="gpt-base",
            display_name="GPT Base (Demo Fallback)",
            description="Base decoder-only Transformer (Demo fallback until checkpoints are trained)",
            architecture="decoder_transformer",
            parameter_count=153877248,
            checkpoint_path=str(base_checkpoint),
            tokenizer_path=str(base_tokenizer),
            context_length=2048,
            dtype="bfloat16",
            training_stage="pretrained",
        )
