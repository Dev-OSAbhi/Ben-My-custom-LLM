"""Optimizer utilities."""

from typing import Any, Dict

import torch
import torch.optim as optim


def create_optimizer(
    model: torch.nn.Module,
    optimizer_name: str = "adamw",
    lr: float = 3e-4,
    weight_decay: float = 0.1,
    betas: tuple = (0.9, 0.95),
    eps: float = 1e-8,
    fused: bool = True,
    **kwargs,
) -> torch.optim.Optimizer:
    """
    Create optimizer with proper weight decay handling.

    Applies weight decay only to weights, not biases or normalization parameters.
    """
    # Separate parameters for weight decay
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # No weight decay for biases, layernorm/rmsnorm weights, embeddings
        if (param.dim() == 1 or
            "bias" in name or
            "norm" in name.lower() or
            "embedding" in name.lower()):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    optimizer_name = optimizer_name.lower()
    optimizer: torch.optim.Optimizer

    if optimizer_name == "adamw":
        optimizer = optim.AdamW(
            param_groups,
            lr=lr,
            betas=betas,
            eps=eps,
            fused=fused and torch.cuda.is_available(),
            **kwargs,
        )
    elif optimizer_name == "adam":
        optimizer = optim.Adam(
            param_groups,
            lr=lr,
            betas=betas,
            eps=eps,
            **kwargs,
        )
    elif optimizer_name == "sgd":
        optimizer = optim.SGD(
            param_groups,
            lr=lr,
            momentum=0.9,
            **kwargs,
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    return optimizer


def get_optimizer_state_dict(optimizer: torch.optim.Optimizer) -> Dict[str, Any]:
    """Get optimizer state dict with proper device handling."""
    return optimizer.state_dict()


def load_optimizer_state_dict(
    optimizer: torch.optim.Optimizer,
    state_dict: Dict[str, Any],
):
    """Load optimizer state dict."""
    optimizer.load_state_dict(state_dict)


class OptimizerWrapper:
    """Wrapper for optimizer with gradient clipping and other utilities."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        grad_clip: float = 1.0,
        clip_type: str = "norm",  # norm, value
    ):
        self.optimizer = optimizer
        self.grad_clip = grad_clip
        self.clip_type = clip_type

    def step(self):
        """Step with gradient clipping."""
        if self.grad_clip > 0:
            self.clip_gradients()
        self.optimizer.step()

    def clip_gradients(self):
        """Clip gradients."""
        if self.clip_type == "norm":
            torch.nn.utils.clip_grad_norm_(
                [p for group in self.optimizer.param_groups for p in group["params"]],
                self.grad_clip,
            )
        elif self.clip_type == "value":
            torch.nn.utils.clip_grad_value_(
                [p for group in self.optimizer.param_groups for p in group["params"]],
                self.grad_clip,
            )

    def zero_grad(self, set_to_none: bool = True):
        """Zero gradients."""
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return self.optimizer.state_dict()

    def load_state_dict(self, state_dict):
        self.optimizer.load_state_dict(state_dict)

    @property
    def param_groups(self):
        return self.optimizer.param_groups

    def __getattr__(self, name):
        # Delegate to underlying optimizer
        return getattr(self.optimizer, name)
