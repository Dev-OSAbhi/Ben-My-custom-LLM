"""Transformer Block implementation."""

from typing import Optional, Tuple

import torch
import torch.nn as nn

from .attention import CausalSelfAttention
from .mlp import GatedMLP, SwiGLU, SwiGLU_Fused
from .normalization import RMSNorm


class TransformerBlock(nn.Module):
    """
    Pre-normalization Transformer Block.

    Architecture:
        x = x + Attention(RMSNorm(x))
        x = x + MLP(RMSNorm(x))

    This is the standard pre-norm layout used in modern transformers
    (GPT-2, LLaMA, etc.).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        intermediate_size: int,
        max_seq_len: int = 2048,
        rope_theta: float = 10000.0,
        attention_dropout: float = 0.0,
        residual_dropout: float = 0.0,
        mlp_dropout: float = 0.0,
        bias: bool = False,
        use_sdpa: bool = True,
        mlp_type: str = "swiglu_fused",  # swiglu, swiglu_fused, gated
        mlp_activation: str = "silu",
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim

        # Pre-attention normalization
        self.norm1 = RMSNorm(d_model)

        # Causal self-attention
        self.attention = CausalSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            head_dim=head_dim,
            max_seq_len=max_seq_len,
            rope_theta=rope_theta,
            attention_dropout=attention_dropout,
            residual_dropout=residual_dropout,
            bias=bias,
            use_sdpa=use_sdpa,
        )

        # Pre-MLP normalization
        self.norm2 = RMSNorm(d_model)

        # MLP
        self.mlp: nn.Module
        if mlp_type == "swiglu":
            self.mlp = SwiGLU(
                d_model=d_model,
                intermediate_size=intermediate_size,
                bias=bias,
                dropout=mlp_dropout,
            )
        elif mlp_type == "swiglu_fused":
            self.mlp = SwiGLU_Fused(
                d_model=d_model,
                intermediate_size=intermediate_size,
                bias=bias,
                dropout=mlp_dropout,
            )
        elif mlp_type == "gated":
            self.mlp = GatedMLP(
                d_model=d_model,
                intermediate_size=intermediate_size,
                activation=mlp_activation,
                bias=bias,
                dropout=mlp_dropout,
                fused=True,
            )
        else:
            raise ValueError(f"Unknown MLP type: {mlp_type}")

        # Residual dropout
        self.residual_dropout = nn.Dropout(residual_dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass of transformer block.

        Args:
            x: Input tensor [batch, seq_len, d_model]
            attention_mask: Optional attention mask [batch, seq_len]
            past_kv: Optional KV cache from previous steps
            use_cache: Whether to return KV cache
            position_ids: Optional position indices

        Returns:
            Output tensor and optionally updated KV cache
        """
        # Attention block with residual connection
        # x = x + Attention(RMSNorm(x))
        residual = x
        x = self.norm1(x)
        x, present_kv = self.attention(
            x,
            attention_mask=attention_mask,
            past_kv=past_kv,
            use_cache=use_cache,
            position_ids=position_ids,
        )
        x = self.residual_dropout(x)
        x = residual + x

        # MLP block with residual connection
        # x = x + MLP(RMSNorm(x))
        residual = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = residual + x

        return x, present_kv


class TransformerBlockPostNorm(nn.Module):
    """
    Post-normalization Transformer Block (for reference/comparison).

    Architecture:
        x = RMSNorm(x + Attention(x))
        x = RMSNorm(x + MLP(x))

    This was used in the original Transformer paper but is less stable
    for deep networks compared to pre-norm.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        intermediate_size: int,
        max_seq_len: int = 2048,
        rope_theta: float = 10000.0,
        attention_dropout: float = 0.0,
        residual_dropout: float = 0.0,
        mlp_dropout: float = 0.0,
        bias: bool = False,
    ):
        super().__init__()

        self.attention = CausalSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            head_dim=head_dim,
            max_seq_len=max_seq_len,
            rope_theta=rope_theta,
            attention_dropout=attention_dropout,
            residual_dropout=residual_dropout,
            bias=bias,
        )

        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)

        self.mlp = SwiGLU_Fused(
            d_model=d_model,
            intermediate_size=intermediate_size,
            bias=bias,
            dropout=mlp_dropout,
        )

        self.residual_dropout = nn.Dropout(residual_dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        # Attention with post-norm
        residual = x
        x, present_kv = self.attention(
            x,
            attention_mask=attention_mask,
            past_kv=past_kv,
            use_cache=use_cache,
            position_ids=position_ids,
        )
        x = self.residual_dropout(x)
        x = self.norm1(residual + x)

        # MLP with post-norm
        residual = x
        x = self.mlp(x)
        x = self.norm2(residual + x)

        return x, present_kv
