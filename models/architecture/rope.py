"""Rotary Positional Embeddings (RoPE) implementation."""

from typing import Optional, Tuple

import torch
import torch.nn as nn


class RoPE(nn.Module):
    """
    Rotary Positional Embeddings (RoPE).

    RoPE encodes positional information by rotating query and key vectors
    in a 2D plane. This allows the model to attend to relative positions
    naturally and generalizes to longer sequences than seen during training.
    """

    inv_freq: torch.Tensor
    cos_cached: Optional[torch.Tensor]
    sin_cached: Optional[torch.Tensor]
    seq_len_cached: torch.Tensor

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 4096,
        base: float = 10000.0,
        scaling_factor: Optional[float] = None,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.base = base
        self.scaling_factor = scaling_factor or 1.0

        # Precompute frequencies
        self.register_buffer("inv_freq", self._compute_inv_freq(), persistent=False)
        self.register_buffer("cos_cached", None, persistent=False)
        self.register_buffer("sin_cached", None, persistent=False)
        self.register_buffer("seq_len_cached", torch.tensor(0), persistent=False)

    def _compute_inv_freq(self) -> torch.Tensor:
        """Compute inverse frequencies for RoPE."""
        # θ_i = base^(-2i/d) for i = 0, 1, ..., d/2 - 1
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        return inv_freq

    def _update_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        """Update cached cos/sin values if sequence length, device, or dtype changed."""
        cos_cached = self.cos_cached
        if (
            cos_cached is None
            or seq_len > int(self.seq_len_cached.item())
            or cos_cached.device != device
            or cos_cached.dtype != dtype
        ):
            target_len = max(seq_len, int(self.seq_len_cached.item()))
            # Compute new positions
            t = torch.arange(target_len, device=device, dtype=torch.float32) / self.scaling_factor
            # Outer product: [target_len, head_dim/2]
            freqs = torch.outer(t, self.inv_freq.to(device))
            # Concatenate halves so pair (i, i + head_dim/2) shares frequency theta_i
            emb = torch.cat([freqs, freqs], dim=-1)
            cos = torch.cos(emb).to(dtype)
            sin = torch.sin(emb).to(dtype)

            self.cos_cached = cos
            self.sin_cached = sin
            self.seq_len_cached.fill_(target_len)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        offset: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply RoPE to query and key tensors.

        Args:
            q: Query tensor [batch, seq_len, n_heads, head_dim]
            k: Key tensor [batch, seq_len, n_heads, head_dim]
            position_ids: Optional position indices [batch, seq_len]
            offset: Position offset for KV cache decoding

        Returns:
            Rotated query and key tensors
        """
        batch, seq_len, n_heads, head_dim = q.shape
        device = q.device
        dtype = q.dtype

        # Update cache if needed
        self._update_cache(seq_len + offset, device, dtype)

        if position_ids is None:
            # Standard sequential positions
            position_ids = torch.arange(offset, offset + seq_len, device=device)
            position_ids = position_ids.unsqueeze(0).expand(batch, -1)

        # Get cos/sin for positions [batch, seq_len, head_dim]
        assert self.cos_cached is not None and self.sin_cached is not None
        cos = self.cos_cached[position_ids]
        sin = self.sin_cached[position_ids]

        # Reshape for broadcasting: [batch, seq_len, 1, head_dim]
        cos = cos.unsqueeze(2)
        sin = sin.unsqueeze(2)

        # Apply rotary embeddings
        q_rot = self._rotate_half(q)
        k_rot = self._rotate_half(k)

        q_embed = q * cos + q_rot * sin
        k_embed = k * cos + k_rot * sin

        return q_embed, k_embed

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """Rotate the last dimension by half (for RoPE)."""
        # x: [..., head_dim]
        x1 = x[..., : self.head_dim // 2]
        x2 = x[..., self.head_dim // 2 :]
        return torch.cat([-x2, x1], dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply RoPE using precomputed cos/sin.

    Args:
        q: Query [batch, seq_len, n_heads, head_dim]
        k: Key [batch, seq_len, n_heads, head_dim]
        cos: Cosine cache [batch, seq_len, head_dim] or [seq_len, head_dim]
        sin: Sine cache [batch, seq_len, head_dim] or [seq_len, head_dim]

    Returns:
        Rotated query and key
    """
    # Expand cos/sin for head dimension if needed
    if cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(2)  # [1, seq_len, 1, head_dim]
        sin = sin.unsqueeze(0).unsqueeze(2)
    elif cos.dim() == 3:
        cos = cos.unsqueeze(2)
        sin = sin.unsqueeze(2)

    q_rot = rotate_half(q)
    k_rot = rotate_half(k)

    q_embed = q * cos + q_rot * sin
    k_embed = k * cos + k_rot * sin

    return q_embed, k_embed


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the last dimension by half."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def precompute_rope_cache(
    max_seq_len: int,
    head_dim: int,
    base: float = 10000.0,
    dtype: torch.dtype = torch.float32,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Precompute RoPE cos/sin cache.

    Returns:
        cos, sin tensors of shape [max_seq_len, head_dim]
    """
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = torch.cos(emb).to(dtype)
    sin = torch.sin(emb).to(dtype)
    return cos, sin
