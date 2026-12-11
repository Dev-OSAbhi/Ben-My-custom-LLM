"""Token Embedding implementation."""

from typing import Optional, Tuple

import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """
    Token Embedding Layer.

    Maps token IDs to dense vectors. Includes optional dropout
    and supports weight tying with output projection.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        dropout: float = 0.0,
        padding_idx: Optional[int] = None,
        max_norm: Optional[float] = None,
        scale_grad_by_freq: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            padding_idx=padding_idx,
            max_norm=max_norm,
            scale_grad_by_freq=scale_grad_by_freq,
        )

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Initialize embeddings
        self._init_weights()

    def _init_weights(self):
        """Initialize embedding weights."""
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        if self.embedding.padding_idx is not None:
            with torch.no_grad():
                self.embedding.weight[self.embedding.padding_idx].fill_(0)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            input_ids: Token IDs [batch, seq_len]

        Returns:
            Embeddings [batch, seq_len, d_model]
        """
        embeddings = self.embedding(input_ids)
        return self.dropout(embeddings)

    @property
    def weight(self) -> torch.Tensor:
        """Expose embedding weight matrix for weight tying."""
        return self.embedding.weight

    def get_weight(self) -> torch.Tensor:
        """Get embedding weight matrix for weight tying."""
        return self.embedding.weight


class PositionalEmbedding(nn.Module):
    """
    Learned Positional Embeddings (for reference/comparison).

    Note: This project uses RoPE instead, but this is kept for comparison.
    """

    def __init__(
        self,
        max_seq_len: int,
        d_model: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.d_model = d_model

        self.embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Get positional embeddings for sequence length."""
        positions = torch.arange(seq_len, device=device)
        pos_emb = self.embedding(positions)
        return self.dropout(pos_emb)

    def forward_with_input(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional embeddings to input."""
        seq_len = x.size(1)
        pos_emb = self.forward(seq_len, x.device)
        return x + pos_emb.unsqueeze(0)


class RotaryEmbedding(nn.Module):
    """
    Rotary Positional Embedding (RoPE) as a separate module.

    This can be used as an alternative to the integrated RoPE in attention.
    """

    inv_freq: torch.Tensor
    cos_cached: Optional[torch.Tensor]
    sin_cached: Optional[torch.Tensor]
    seq_len_cached: torch.Tensor

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 4096,
        base: float = 10000.0,
        scaling_factor: float = 1.0,
    ):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        self.scaling_factor = scaling_factor

        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("cos_cached", None, persistent=False)
        self.register_buffer("sin_cached", None, persistent=False)
        self.register_buffer("seq_len_cached", torch.tensor(0), persistent=False)

    def _update_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        cos_cached = self.cos_cached
        if (
            cos_cached is None
            or seq_len > int(self.seq_len_cached.item())
            or cos_cached.device != device
            or cos_cached.dtype != dtype
        ):
            target_len = max(seq_len, int(self.seq_len_cached.item()))
            t = torch.arange(target_len, device=device, dtype=torch.float32) / self.scaling_factor
            freqs = torch.outer(t, self.inv_freq.to(device))
            emb = torch.cat([freqs, freqs], dim=-1)
            cos = torch.cos(emb).to(dtype)
            sin = torch.sin(emb).to(dtype)

            self.cos_cached = cos
            self.sin_cached = sin
            self.seq_len_cached.fill_(target_len)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        offset: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get cos/sin for RoPE.

        Returns:
            cos, sin tensors of shape [batch, seq_len, dim]
        """
        batch, seq_len, _ = x.shape
        device = x.device
        dtype = x.dtype

        self._update_cache(seq_len + offset, device, dtype)

        if position_ids is None:
            position_ids = torch.arange(offset, offset + seq_len, device=device)
            position_ids = position_ids.unsqueeze(0).expand(batch, -1)

        assert self.cos_cached is not None and self.sin_cached is not None
        cos = self.cos_cached[position_ids]
        sin = self.sin_cached[position_ids]

        return cos, sin
