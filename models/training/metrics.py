"""Training metrics and logging utilities."""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn


@dataclass
class TrainingMetrics:
    """Container for training metrics."""
    step: int = 0
    epoch: float = 0.0
    train_loss: float = 0.0
    val_loss: float = 0.0
    learning_rate: float = 0.0
    grad_norm: float = 0.0
    tokens_per_sec: float = 0.0
    step_time: float = 0.0
    gpu_memory_allocated: float = 0.0
    gpu_memory_reserved: float = 0.0
    perplexity: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "epoch": self.epoch,
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "learning_rate": self.learning_rate,
            "grad_norm": self.grad_norm,
            "tokens_per_sec": self.tokens_per_sec,
            "step_time": self.step_time,
            "gpu_memory_allocated": self.gpu_memory_allocated,
            "gpu_memory_reserved": self.gpu_memory_reserved,
            "perplexity": self.perplexity,
        }


class MetricsTracker:
    """Tracks and logs training metrics."""

    def __init__(self, log_dir: str, log_interval: int = 10):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_interval = log_interval

        self.step_metrics: List[TrainingMetrics] = []
        self.val_metrics: List[TrainingMetrics] = []

        # For throughput calculation
        self._step_start_time: Optional[float] = None
        self._tokens_processed = 0
        self._last_log_tokens = 0
        self._last_log_time = time.time()

    def start_step(self, batch_size: int, seq_len: int):
        """Mark start of step for timing."""
        self._step_start_time = time.time()
        self._tokens_processed += batch_size * seq_len

    def end_step(
        self,
        step: int,
        epoch: float,
        loss: float,
        learning_rate: float,
        grad_norm: float,
    ) -> TrainingMetrics:
        """Mark end of step and compute metrics."""
        step_time = time.time() - self._step_start_time if self._step_start_time else 0

        # Tokens per second (since last log)
        if step % self.log_interval == 0:
            elapsed = time.time() - self._last_log_time
            tokens_since_log = self._tokens_processed - self._last_log_tokens
            tokens_per_sec = tokens_since_log / max(elapsed, 1e-6)
            self._last_log_time = time.time()
            self._last_log_tokens = self._tokens_processed
        else:
            tokens_per_sec = 0.0

        # GPU memory
        gpu_allocated = 0.0
        gpu_reserved = 0.0
        if torch.cuda.is_available():
            gpu_allocated = torch.cuda.memory_allocated() / 1e9  # GB
            gpu_reserved = torch.cuda.memory_reserved() / 1e9  # GB

        # Perplexity
        perplexity = torch.exp(torch.tensor(loss)).item() if loss < 20 else float("inf")

        metrics = TrainingMetrics(
            step=step,
            epoch=epoch,
            train_loss=loss,
            learning_rate=learning_rate,
            grad_norm=grad_norm,
            tokens_per_sec=tokens_per_sec,
            step_time=step_time,
            gpu_memory_allocated=gpu_allocated,
            gpu_memory_reserved=gpu_reserved,
            perplexity=perplexity,
        )

        self.step_metrics.append(metrics)
        return metrics

    def log_validation(
        self,
        step: int,
        epoch: float,
        val_loss: float,
    ) -> TrainingMetrics:
        """Log validation metrics."""
        perplexity = torch.exp(torch.tensor(val_loss)).item() if val_loss < 20 else float("inf")

        metrics = TrainingMetrics(
            step=step,
            epoch=epoch,
            val_loss=val_loss,
            perplexity=perplexity,
        )

        self.val_metrics.append(metrics)
        return metrics

    def log(self, metrics: TrainingMetrics):
        """Log metrics to console and file."""
        # Console output
        parts = [f"Step {metrics.step}"]
        if metrics.train_loss > 0:
            parts.append(f"Loss: {metrics.train_loss:.4f}")
        if metrics.val_loss > 0:
            parts.append(f"Val Loss: {metrics.val_loss:.4f}")
        if metrics.perplexity > 0:
            parts.append(f"PPL: {metrics.perplexity:.2f}")
        if metrics.learning_rate > 0:
            parts.append(f"LR: {metrics.learning_rate:.2e}")
        if metrics.grad_norm > 0:
            parts.append(f"Grad: {metrics.grad_norm:.4f}")
        if metrics.tokens_per_sec > 0:
            parts.append(f"Tok/s: {metrics.tokens_per_sec:.0f}")
        if metrics.gpu_memory_allocated > 0:
            parts.append(f"GPU: {metrics.gpu_memory_allocated:.2f}GB")

        print(" | ".join(parts))

        # File output (JSONL)
        log_file = self.log_dir / "training_metrics.jsonl"
        with open(log_file, "a") as f:
            f.write(json.dumps(metrics.to_dict()) + "\n")

    def get_latest(self) -> Optional[TrainingMetrics]:
        """Get latest training metrics."""
        return self.step_metrics[-1] if self.step_metrics else None

    def get_best_val_loss(self) -> Optional[float]:
        """Get best validation loss."""
        if not self.val_metrics:
            return None
        return min(m.val_loss for m in self.val_metrics)

    def save_summary(self, path: Optional[Union[str, Path]] = None):
        """Save metrics summary."""
        target_path = Path(path) if path is not None else self.log_dir / "metrics_summary.json"

        summary = {
            "num_steps": len(self.step_metrics),
            "num_val_evals": len(self.val_metrics),
            "final_train_loss": self.step_metrics[-1].train_loss if self.step_metrics else None,
            "best_val_loss": self.get_best_val_loss(),
            "final_learning_rate": self.step_metrics[-1].learning_rate if self.step_metrics else None,
            "avg_tokens_per_sec": sum(m.tokens_per_sec for m in self.step_metrics) / max(1, len(self.step_metrics)),
            "avg_step_time": sum(m.step_time for m in self.step_metrics) / max(1, len(self.step_metrics)),
            "peak_gpu_memory_gb": max((m.gpu_memory_allocated for m in self.step_metrics), default=0),
        }

        with open(target_path, "w") as f:
            json.dump(summary, f, indent=2)

        return summary


def compute_grad_norm(model: nn.Module) -> float:
    """Compute gradient norm."""
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    return total_norm ** 0.5


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count model parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "non_trainable": total - trainable,
    }


def get_model_size_mb(model: nn.Module) -> float:
    """Get model size in MB."""
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / 1e6


class ThroughputTracker:
    """Track training throughput."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.tokens = 0
        self.steps = 0
        self.start_time = time.time()
        self.last_time = time.time()
        self.last_tokens = 0

    def update(self, batch_size: int, seq_len: int):
        self.tokens += batch_size * seq_len
        self.steps += 1

    def get_tokens_per_sec(self, window: bool = False) -> float:
        if window:
            elapsed = time.time() - self.last_time
            tokens = self.tokens - self.last_tokens
            self.last_time = time.time()
            self.last_tokens = self.tokens
            return tokens / max(elapsed, 1e-6)
        else:
            elapsed = time.time() - self.start_time
            return self.tokens / max(elapsed, 1e-6)

    def get_step_time(self) -> float:
        elapsed = time.time() - self.start_time
        return elapsed / max(self.steps, 1)
