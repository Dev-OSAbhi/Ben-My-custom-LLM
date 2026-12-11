"""Learning rate schedulers."""

import math
from typing import List, Union

import torch
from torch.optim.lr_scheduler import _LRScheduler


class CosineWithWarmup(_LRScheduler):
    """
    Cosine annealing with linear warmup.

    Commonly used for transformer training.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        max_steps: int,
        min_lr: float = 0.0,
        last_epoch: int = -1,
    ):
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[Union[float, torch.Tensor]]:
        if self.last_epoch < self.warmup_steps:
            # Linear warmup
            return [
                base_lr * (self.last_epoch + 1) / max(1, self.warmup_steps)
                for base_lr in self.base_lrs
            ]
        elif self.last_epoch >= self.max_steps:
            # Constant minimum LR
            return [self.min_lr for _ in self.base_lrs]
        else:
            # Cosine decay
            progress = (self.last_epoch - self.warmup_steps) / max(1, self.max_steps - self.warmup_steps)
            return [
                self.min_lr + (base_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
                for base_lr in self.base_lrs
            ]


class LinearWithWarmup(_LRScheduler):
    """Linear decay with warmup."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        max_steps: int,
        min_lr: float = 0.0,
        last_epoch: int = -1,
    ):
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[Union[float, torch.Tensor]]:
        if self.last_epoch < self.warmup_steps:
            return [
                base_lr * (self.last_epoch + 1) / max(1, self.warmup_steps)
                for base_lr in self.base_lrs
            ]
        elif self.last_epoch >= self.max_steps:
            return [self.min_lr for _ in self.base_lrs]
        else:
            progress = (self.last_epoch - self.warmup_steps) / max(1, self.max_steps - self.warmup_steps)
            return [
                base_lr - (base_lr - self.min_lr) * progress
                for base_lr in self.base_lrs
            ]


class ConstantWithWarmup(_LRScheduler):
    """Constant LR with warmup."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        last_epoch: int = -1,
    ):
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[Union[float, torch.Tensor]]:
        if self.last_epoch < self.warmup_steps:
            return [
                base_lr * (self.last_epoch + 1) / max(1, self.warmup_steps)
                for base_lr in self.base_lrs
            ]
        return list(self.base_lrs)


class PolynomialDecay(_LRScheduler):
    """Polynomial learning rate decay."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        max_steps: int,
        power: float = 1.0,
        min_lr: float = 0.0,
        warmup_steps: int = 0,
        last_epoch: int = -1,
    ):
        self.max_steps = max_steps
        self.power = power
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[Union[float, torch.Tensor]]:
        if self.last_epoch < self.warmup_steps:
            return [
                base_lr * (self.last_epoch + 1) / max(1, self.warmup_steps)
                for base_lr in self.base_lrs
            ]
        elif self.last_epoch >= self.max_steps:
            return [self.min_lr for _ in self.base_lrs]
        else:
            progress = (self.last_epoch - self.warmup_steps) / max(1, self.max_steps - self.warmup_steps)
            return [
                self.min_lr + (base_lr - self.min_lr) * (1 - progress) ** self.power
                for base_lr in self.base_lrs
            ]


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str,
    max_steps: int,
    warmup_steps: int = 0,
    min_lr: float = 0.0,
    **kwargs,
) -> _LRScheduler:
    """
    Create learning rate scheduler.

    Args:
        optimizer: Optimizer
        scheduler_name: Name of scheduler (cosine, linear, constant, polynomial)
        max_steps: Total training steps
        warmup_steps: Warmup steps
        min_lr: Minimum learning rate
        **kwargs: Additional scheduler arguments

    Returns:
        Learning rate scheduler
    """
    scheduler_name = scheduler_name.lower()

    if scheduler_name == "cosine" or scheduler_name == "cosine_with_warmup":
        return CosineWithWarmup(
            optimizer,
            warmup_steps=warmup_steps,
            max_steps=max_steps,
            min_lr=min_lr,
        )
    elif scheduler_name == "linear" or scheduler_name == "linear_with_warmup":
        return LinearWithWarmup(
            optimizer,
            warmup_steps=warmup_steps,
            max_steps=max_steps,
            min_lr=min_lr,
        )
    elif scheduler_name == "constant" or scheduler_name == "constant_with_warmup":
        return ConstantWithWarmup(
            optimizer,
            warmup_steps=warmup_steps,
        )
    elif scheduler_name == "polynomial" or scheduler_name == "poly":
        return PolynomialDecay(
            optimizer,
            max_steps=max_steps,
            warmup_steps=warmup_steps,
            min_lr=min_lr,
            **kwargs,
        )
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_name}")


def get_lr(optimizer: torch.optim.Optimizer) -> float:
    """Get current learning rate (first param group)."""
    return optimizer.param_groups[0]["lr"]


def set_lr(optimizer: torch.optim.Optimizer, lr: float):
    """Set learning rate for all param groups."""
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
