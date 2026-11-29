"""KV Cache implementation for efficient autoregressive generation."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch


@dataclass
class KVCache:
    """
    Key-Value cache for a single transformer layer.

    Stores keys and values for all past tokens to avoid recomputation
    during autoregressive generation.
    """
    keys: torch.Tensor  # [batch, n_heads, seq_len, head_dim]
    values: torch.Tensor  # [batch, n_heads, seq_len, head_dim]

    @property
    def seq_len(self) -> int:
        return self.keys.size(2)

    @property
    def batch_size(self) -> int:
        return self.keys.size(0)

    @property
    def n_heads(self) -> int:
        return self.keys.size(1)

    @property
    def head_dim(self) -> int:
        return self.keys.size(3)

    def append(self, new_keys: torch.Tensor, new_values: torch.Tensor) -> "KVCache":
        """
        Append new keys and values to the cache.

        Args:
            new_keys: [batch, n_heads, new_seq_len, head_dim]
            new_values: [batch, n_heads, new_seq_len, head_dim]

        Returns:
            Updated KVCache (in-place modification, also returns self)
        """
        self.keys = torch.cat([self.keys, new_keys], dim=2)
        self.values = torch.cat([self.values, new_values], dim=2)
        return self

    def get(self, start: int = 0, end: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a slice of the cache.

        Args:
            start: Start index
            end: End index (None for all)

        Returns:
            Tuple of (keys, values) slices
        """
        return self.keys[:, :, start:end], self.values[:, :, start:end]

    def slice(self, start: int, end: Optional[int] = None) -> "KVCache":
        """Return a new KVCache with sliced tensors."""
        return KVCache(
            keys=self.keys[:, :, start:end].clone(),
            values=self.values[:, :, start:end].clone(),
        )

    def to(self, device: torch.device) -> "KVCache":
        """Move cache to device."""
        return KVCache(
            keys=self.keys.to(device),
            values=self.values.to(device),
        )

    def pin_memory(self) -> "KVCache":
        """Pin memory for faster CPU->GPU transfer."""
        return KVCache(
            keys=self.keys.pin_memory(),
            values=self.values.pin_memory(),
        )


class KVCacheManager:
    """
    Manages KV caches for all transformer layers.

    Handles allocation, updating, and retrieval of KV caches
    during autoregressive generation.
    """

    def __init__(
        self,
        n_layers: int,
        batch_size: int,
        n_heads: int,
        head_dim: int,
        max_seq_len: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.n_layers = n_layers
        self.batch_size = batch_size
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.device = device
        self.dtype = dtype

        # Pre-allocate cache tensors
        self.caches: List[KVCache] = []
        for _ in range(n_layers):
            keys = torch.zeros(
                batch_size, n_heads, max_seq_len, head_dim,
                device=device, dtype=dtype
            )
            values = torch.zeros(
                batch_size, n_heads, max_seq_len, head_dim,
                device=device, dtype=dtype
            )
            self.caches.append(KVCache(keys=keys, values=values))

        # Current sequence length for each batch item
        self.current_seq_len = 0

    def reset(self):
        """Reset all caches to zero."""
        for cache in self.caches:
            cache.keys.zero_()
            cache.values.zero_()
        self.current_seq_len = 0

    def update(
        self,
        layer_idx: int,
        new_keys: torch.Tensor,
        new_values: torch.Tensor,
    ) -> KVCache:
        """
        Update cache for a specific layer.

        Args:
            layer_idx: Layer index
            new_keys: [batch, n_heads, seq_len, head_dim]
            new_values: [batch, n_heads, seq_len, head_dim]

        Returns:
            Updated KVCache
        """
        cache = self.caches[layer_idx]
        seq_len = new_keys.size(2)

        # Write to pre-allocated tensor
        cache.keys[:, :, self.current_seq_len:self.current_seq_len + seq_len] = new_keys
        cache.values[:, :, self.current_seq_len:self.current_seq_len + seq_len] = new_values

        return cache

    def get_layer_cache(self, layer_idx: int) -> KVCache:
        """Get cache for a specific layer (up to current seq len)."""
        cache = self.caches[layer_idx]
        return KVCache(
            keys=cache.keys[:, :, :self.current_seq_len],
            values=cache.values[:, :, :self.current_seq_len],
        )

    def get_all_caches(self) -> List[KVCache]:
        """Get all layer caches (up to current seq len)."""
        return [
            KVCache(
                keys=cache.keys[:, :, :self.current_seq_len],
                values=cache.values[:, :, :self.current_seq_len],
            )
            for cache in self.caches
        ]

    def advance(self, seq_len: int):
        """Advance the current sequence length."""
        self.current_seq_len += seq_len

    def get_seq_len(self) -> int:
        return self.current_seq_len

    def can_accommodate(self, seq_len: int) -> bool:
        """Check if cache can accommodate additional tokens."""
        return self.current_seq_len + seq_len <= self.max_seq_len


def create_kv_cache(
    n_layers: int,
    batch_size: int,
    n_heads: int,
    head_dim: int,
    max_seq_len: int,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> List[KVCache]:
    """
    Create empty KV caches for all layers.

    Returns:
        List of KVCache objects
    """
    caches = []
    for _ in range(n_layers):
        keys = torch.zeros(
            batch_size, n_heads, max_seq_len, head_dim,
            device=device, dtype=dtype
        )
        values = torch.zeros(
            batch_size, n_heads, max_seq_len, head_dim,
            device=device, dtype=dtype
        )
        caches.append(KVCache(keys=keys, values=values))
    return caches


def update_kv_cache(
    caches: List[KVCache],
    layer_idx: int,
    new_keys: torch.Tensor,
    new_values: torch.Tensor,
    offset: int,
) -> KVCache:
    """
    Update KV cache at specific layer and offset.

    Args:
        caches: List of KVCache objects
        layer_idx: Layer index
        new_keys: [batch, n_heads, seq_len, head_dim]
        new_values: [batch, n_heads, seq_len, head_dim]
        offset: Position offset in cache

    Returns:
        Updated KVCache
    """
    cache = caches[layer_idx]
    seq_len = new_keys.size(2)

    cache.keys[:, :, offset:offset + seq_len] = new_keys
    cache.values[:, :, offset:offset + seq_len] = new_values

    return KVCache(
        keys=cache.keys[:, :, :offset + seq_len],
        values=cache.values[:, :, :offset + seq_len],
    )


def get_kv_cache_for_layer(
    caches: List[KVCache],
    layer_idx: int,
    seq_len: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Get KV cache tensors for a layer up to seq_len.

    Returns:
        Tuple of (keys, values) with shape [batch, n_heads, seq_len, head_dim]
    """
    cache = caches[layer_idx]
    return cache.keys[:, :, :seq_len], cache.values[:, :, :seq_len]
