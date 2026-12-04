"""Model loading utilities."""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from models.architecture import GPT, ModelConfig
from models.inference import InferenceEngine
from models.tokenizer import Tokenizer

logger = logging.getLogger(__name__)


class ModelLoader:
    """Handles loading models and tokenizers from checkpoints."""

    def __init__(self, device: torch.device, dtype: torch.dtype = torch.float32):
        self.device = device
        self.dtype = dtype

    def load_model_config(self, checkpoint_path: Path) -> ModelConfig:
        """Load model config from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if "config" not in checkpoint:
            raise ValueError("Checkpoint missing config")
        config_dict = dict(checkpoint["config"])
        config_dict.pop("training", None)
        return ModelConfig.from_dict(config_dict)

    def load_model(
        self,
        checkpoint_path: Path,
        config: Optional[ModelConfig] = None,
    ) -> GPT:
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if config is None:
            if "config" not in checkpoint:
                raise ValueError("Checkpoint missing config")
            config_dict = dict(checkpoint["config"])
            config_dict.pop("training", None)
            config = ModelConfig.from_dict(config_dict)

        model = GPT(config)
        state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
        model.load_state_dict(state_dict, strict=True)

        model = model.to(self.device)
        if self.device.type == "cuda" and self.dtype != torch.float32:
            model = model.to(self.dtype)

        model.eval()
        logger.info(
            f"Loaded model from {checkpoint_path} "
            f"(params={model.num_parameters():,}, device={self.device}, dtype={self.dtype})"
        )
        return model

    def load_tokenizer(self, tokenizer_path: Path) -> Tokenizer:
        """Load tokenizer from directory."""
        tokenizer = Tokenizer.from_pretrained(tokenizer_path)
        logger.info(f"Loaded tokenizer from {tokenizer_path} (vocab_size={len(tokenizer)})")
        return tokenizer

    def create_inference_engine(
        self,
        model: GPT,
        tokenizer: Tokenizer,
    ) -> InferenceEngine:
        """Create inference engine from model and tokenizer."""
        return InferenceEngine(model, tokenizer, self.device, self.dtype)


def load_checkpoint_metadata(checkpoint_path: Path) -> Dict[str, Any]:
    """Load metadata from checkpoint without loading full model."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    metadata: Dict[str, Any] = {
        "step": checkpoint.get("step", 0),
        "epoch": checkpoint.get("epoch", 0),
        "metrics": checkpoint.get("metrics", {}),
    }
    if "config" in checkpoint:
        metadata["config"] = checkpoint["config"]
    return metadata
