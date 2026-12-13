"""Checkpoint saving and loading utilities."""

import json
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn


class CheckpointManager:
    """
    Manages model checkpoints during training.

    Handles saving, loading, and cleanup of checkpoints.
    """

    def __init__(
        self,
        save_dir: str,
        keep_last_n: int = 3,
        keep_best_n: int = 1,
        metric_name: str = "val_loss",
        mode: str = "min",  # min or max
    ):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.keep_last_n = keep_last_n
        self.keep_best_n = keep_best_n
        self.metric_name = metric_name
        self.mode = mode

        # Track saved checkpoints
        self.last_checkpoints: List[Path] = []
        self.best_checkpoints: List[tuple] = []  # (metric_value, path)

        # Metadata file
        self.metadata_path = self.save_dir / "checkpoint_metadata.json"
        self._load_metadata()

    def _load_metadata(self):
        """Load checkpoint metadata."""
        if self.metadata_path.exists():
            with open(self.metadata_path, "r") as f:
                metadata = json.load(f)
            self.last_checkpoints = [Path(p) for p in metadata.get("last_checkpoints", [])]
            self.best_checkpoints = [(v, Path(p)) for v, p in metadata.get("best_checkpoints", [])]

    def _save_metadata(self):
        """Save checkpoint metadata."""
        metadata = {
            "last_checkpoints": [str(p) for p in self.last_checkpoints],
            "best_checkpoints": [(v, str(p)) for v, p in self.best_checkpoints],
        }
        with open(self.metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

    def save(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        step: int = 0,
        epoch: int = 0,
        metrics: Optional[Dict[str, float]] = None,
        config: Optional[Dict[str, Any]] = None,
        rng_state: Optional[Dict[str, Any]] = None,
        is_best: bool = False,
        prefix: str = "checkpoint",
    ) -> Path:
        """
        Save a checkpoint.

        Args:
            model: Model to save
            optimizer: Optimizer state
            scheduler: Scheduler state
            step: Training step
            epoch: Training epoch
            metrics: Validation metrics
            config: Model/config dictionary
            rng_state: Random number generator states
            is_best: Whether this is the best checkpoint so far
            prefix: Filename prefix

        Returns:
            Path to saved checkpoint
        """
        checkpoint = {
            "model": model.state_dict(),
            "step": step,
            "epoch": epoch,
            "metrics": metrics or {},
            "config": config or {},
        }

        if optimizer is not None:
            checkpoint["optimizer"] = optimizer.state_dict()
        if scheduler is not None:
            checkpoint["scheduler"] = scheduler.state_dict()
        if rng_state is not None:
            checkpoint["rng_state"] = rng_state

        # Save last checkpoint
        last_path = self.save_dir / f"{prefix}_step_{step}.pt"
        torch.save(checkpoint, last_path)
        self.last_checkpoints.append(last_path)

        # Cleanup old last checkpoints
        while len(self.last_checkpoints) > self.keep_last_n:
            old = self.last_checkpoints.pop(0)
            if old.exists() and old not in [p for _, p in self.best_checkpoints]:
                old.unlink()

        # Save best checkpoint
        if is_best and metrics and self.metric_name in metrics:
            metric_value = metrics[self.metric_name]
            best_path = self.save_dir / f"{prefix}_best_{self.metric_name}_{metric_value:.4f}.pt"
            torch.save(checkpoint, best_path)
            self.best_checkpoints.append((metric_value, best_path))

            # Sort best checkpoints
            reverse = (self.mode == "max")
            self.best_checkpoints.sort(key=lambda x: x[0], reverse=reverse)

            # Cleanup old best checkpoints
            while len(self.best_checkpoints) > self.keep_best_n:
                _, old = self.best_checkpoints.pop()
                if old.exists() and old not in self.last_checkpoints:
                    old.unlink()

            # Also save as "best.pt" for easy access
            best_link = self.save_dir / f"{prefix}_best.pt"
            if best_link.exists():
                best_link.unlink()
            shutil.copy2(best_path, best_link)

        # Save latest link
        latest_link = self.save_dir / f"{prefix}_latest.pt"
        if latest_link.exists():
            latest_link.unlink()
        shutil.copy2(last_path, latest_link)

        self._save_metadata()

        return last_path

    def load(
        self,
        path: str,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: Optional[torch.device] = None,
        strict: bool = True,
    ) -> Dict[str, Any]:
        """
        Load a checkpoint.

        Args:
            path: Path to checkpoint
            model: Model to load into
            optimizer: Optimizer to load into
            scheduler: Scheduler to load into
            device: Device to load tensors to
            strict: Whether to enforce strict loading

        Returns:
            Checkpoint dictionary with metadata
        """
        checkpoint = torch.load(path, map_location=device or "cpu", weights_only=False)

        model.load_state_dict(checkpoint["model"], strict=strict)

        if optimizer is not None and "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])

        if scheduler is not None and "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])

        return checkpoint

    def load_latest(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: Optional[torch.device] = None,
        prefix: str = "checkpoint",
    ) -> Optional[Dict[str, Any]]:
        """Load the latest checkpoint."""
        latest_path = self.save_dir / f"{prefix}_latest.pt"
        if latest_path.exists():
            return self.load(str(latest_path), model, optimizer, scheduler, device)
        return None

    def load_best(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: Optional[torch.device] = None,
        prefix: str = "checkpoint",
    ) -> Optional[Dict[str, Any]]:
        """Load the best checkpoint."""
        best_path = self.save_dir / f"{prefix}_best.pt"
        if best_path.exists():
            return self.load(str(best_path), model, optimizer, scheduler, device)
        return None

    def get_latest_path(self, prefix: str = "checkpoint") -> Optional[Path]:
        """Get path to latest checkpoint."""
        latest_path = self.save_dir / f"{prefix}_latest.pt"
        return latest_path if latest_path.exists() else None

    def get_best_path(self, prefix: str = "checkpoint") -> Optional[Path]:
        """Get path to best checkpoint."""
        best_path = self.save_dir / f"{prefix}_best.pt"
        return best_path if best_path.exists() else None


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    step: int = 0,
    epoch: int = 0,
    metrics: Optional[Dict[str, float]] = None,
    config: Optional[Dict[str, Any]] = None,
    rng_state: Optional[Dict[str, Any]] = None,
):
    """Simple checkpoint save function."""
    checkpoint = {
        "model": model.state_dict(),
        "step": step,
        "epoch": epoch,
        "metrics": metrics or {},
        "config": config or {},
    }

    if optimizer is not None:
        checkpoint["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        checkpoint["scheduler"] = scheduler.state_dict()
    if rng_state is not None:
        checkpoint["rng_state"] = rng_state

    torch.save(checkpoint, path)


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    device: Optional[torch.device] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Simple checkpoint load function."""
    checkpoint = torch.load(path, map_location=device or "cpu", weights_only=False)

    model.load_state_dict(checkpoint["model"], strict=strict)

    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])

    if scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])

    return checkpoint


def get_rng_state() -> Dict[str, Any]:
    """Get random number generator states."""
    return {
        "torch": torch.random.get_rng_state(),
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _to_cpu_byte_tensor(state_tensor: Any) -> torch.Tensor:
    """Ensure RNG state tensors reside on CPU with uint8 (ByteTensor) dtype."""
    if isinstance(state_tensor, torch.Tensor):
        return state_tensor.detach().to(device="cpu", dtype=torch.uint8)
    return torch.as_tensor(state_tensor, dtype=torch.uint8, device="cpu")


def set_rng_state(state: Dict[str, Any]):
    """Set random number generator states."""
    if "torch" in state and state["torch"] is not None:
        torch.random.set_rng_state(_to_cpu_byte_tensor(state["torch"]))
    if "python" in state and state["python"] is not None:
        random.setstate(state["python"])
    if "numpy" in state and state["numpy"] is not None:
        np.random.set_state(state["numpy"])
    if "cuda" in state and state["cuda"] is not None and torch.cuda.is_available():
        raw_cuda = state["cuda"]
        cuda_states = (
            [_to_cpu_byte_tensor(s) for s in raw_cuda]
            if isinstance(raw_cuda, (list, tuple))
            else [_to_cpu_byte_tensor(raw_cuda)]
        )
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
        elif cuda_states:
            torch.cuda.set_rng_state(cuda_states[0], device=0)
