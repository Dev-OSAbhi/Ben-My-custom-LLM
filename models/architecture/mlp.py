"""SwiGLU MLP implementation."""

from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    """
    SwiGLU (Swish-Gated Linear Unit) activation.

    SwiGLU(x) = Swish(xW_g) * (xW_u)
    where Swish(x) = x * sigmoid(x)

    This is used in modern transformer architectures (PaLM, LLaMA, etc.)
    as a replacement for GeLU or ReLU in the feed-forward network.
    """

    def __init__(
        self,
        d_model: int,
        intermediate_size: int,
        bias: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.intermediate_size = intermediate_size

        # Gate and up projections (can be combined for efficiency)
        self.gate_proj = nn.Linear(d_model, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(d_model, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, d_model, bias=bias)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of SwiGLU.

        Args:
            x: Input tensor [..., d_model]

        Returns:
            Output tensor [..., d_model]
        """
        # Gate: Swish(xW_g) = xW_g * sigmoid(xW_g)
        gate = self.gate_proj(x)
        gate = F.silu(gate)  # SiLU = Swish

        # Up projection
        up = self.up_proj(x)

        # Element-wise multiplication
        hidden = gate * up

        # Down projection
        output = self.down_proj(hidden)
        output = self.dropout(output)

        return output


class SwiGLU_Fused(nn.Module):
    """
    Fused SwiGLU implementation for better performance.

    Combines gate and up projections into a single linear layer.
    """

    def __init__(
        self,
        d_model: int,
        intermediate_size: int,
        bias: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.intermediate_size = intermediate_size

        # Fused gate+up projection: outputs 2 * intermediate_size
        self.gate_up_proj = nn.Linear(d_model, 2 * intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, d_model, bias=bias)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Fused gate and up projection
        gate_up = self.gate_up_proj(x)
        gate, up = gate_up.chunk(2, dim=-1)

        # SwiGLU: SiLU(gate) * up
        hidden = F.silu(gate) * up

        # Down projection
        output = self.down_proj(hidden)
        output = self.dropout(output)

        return output


class GatedMLP(nn.Module):
    """
    Generic Gated MLP (can be configured as SwiGLU, GeGLU, etc.)
    """

    def __init__(
        self,
        d_model: int,
        intermediate_size: int,
        activation: str = "silu",  # silu, gelu, relu
        bias: bool = False,
        dropout: float = 0.0,
        fused: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.intermediate_size = intermediate_size
        self.activation = activation
        self.fused = fused

        if fused:
            self.gate_up_proj = nn.Linear(d_model, 2 * intermediate_size, bias=bias)
        else:
            self.gate_proj = nn.Linear(d_model, intermediate_size, bias=bias)
            self.up_proj = nn.Linear(d_model, intermediate_size, bias=bias)

        self.down_proj = nn.Linear(intermediate_size, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

        # Activation function
        self.act_fn: Callable[[torch.Tensor], torch.Tensor]
        if activation == "silu":
            self.act_fn = F.silu
        elif activation == "gelu":
            self.act_fn = F.gelu
        elif activation == "relu":
            self.act_fn = F.relu
        else:
            raise ValueError(f"Unknown activation: {activation}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            gate_up = self.gate_up_proj(x)
            gate, up = gate_up.chunk(2, dim=-1)
        else:
            gate = self.gate_proj(x)
            up = self.up_proj(x)

        hidden = self.act_fn(gate) * up
        output = self.down_proj(hidden)
        output = self.dropout(output)

        return output


class StandardMLP(nn.Module):
    """
    Standard MLP with GeLU activation (for comparison/reference).
    """

    def __init__(
        self,
        d_model: int,
        intermediate_size: int,
        bias: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.fc1 = nn.Linear(d_model, intermediate_size, bias=bias)
        self.fc2 = nn.Linear(intermediate_size, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x
