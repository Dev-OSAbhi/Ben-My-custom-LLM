"""Causal Multi-Head Attention implementation."""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import RoPE


class CausalSelfAttention(nn.Module):
    """
    Causal Multi-Head Self-Attention with RoPE and KV caching support.

    Implements the standard attention mechanism with:
    - Causal masking (no future token attention)
    - Rotary Positional Embeddings (RoPE)
    - KV caching for efficient autoregressive generation
    - Optional flash attention / SDPA
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        max_seq_len: int = 2048,
        rope_theta: float = 10000.0,
        attention_dropout: float = 0.0,
        residual_dropout: float = 0.0,
        bias: bool = False,
        use_sdpa: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.attention_dropout = attention_dropout
        self.residual_dropout = residual_dropout
        self.use_sdpa = use_sdpa

        # Combined QKV projection
        self.qkv_proj = nn.Linear(d_model, 3 * n_heads * head_dim, bias=bias)
        # Output projection
        self.out_proj = nn.Linear(n_heads * head_dim, d_model, bias=bias)

        # Dropout layers
        self.attn_dropout = nn.Dropout(attention_dropout)
        self.resid_dropout = nn.Dropout(residual_dropout)

        # RoPE
        self.rope = RoPE(
            head_dim=head_dim,
            max_seq_len=max_seq_len,
            base=rope_theta,
        )

        # Causal mask (will be created on first forward)
        self.register_buffer("causal_mask", None, persistent=False)

    def _create_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Create causal attention mask."""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)
        return mask

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass of causal self-attention.

        Args:
            x: Input tensor [batch, seq_len, d_model]
            attention_mask: Optional attention mask [batch, seq_len] (1 for valid, 0 for padding)
            past_kv: Optional tuple of (past_keys, past_values) for KV caching
            use_cache: Whether to return KV cache
            position_ids: Optional position indices [batch, seq_len]

        Returns:
            Output tensor [batch, seq_len, d_model] and optionally KV cache
        """
        batch, seq_len, _ = x.shape
        device = x.device

        # Compute QKV
        qkv = self.qkv_proj(x)  # [batch, seq_len, 3 * n_heads * head_dim]
        qkv = qkv.reshape(batch, seq_len, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, batch, n_heads, seq_len, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Apply RoPE to the current q and k before concatenating past KV cache
        rope_offset = 0 if past_kv is None else past_kv[0].shape[2]
        q_rot, k_rot = self.rope(
            q.transpose(1, 2),
            k.transpose(1, 2),
            position_ids=position_ids,
            offset=rope_offset,
        )
        q = q_rot.transpose(1, 2)
        k = k_rot.transpose(1, 2)

        # Concatenate cached past keys and values
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        # Current sequence length (including past)
        kv_seq_len = k.shape[2]

        # Update cache
        present_kv = (k, v) if use_cache else None

        # Attention computation
        if self.use_sdpa and hasattr(F, "scaled_dot_product_attention"):
            # Causal allowed positions: True where query can attend to key
            # Query i (corresponding to absolute pos kv_seq_len - seq_len + i) can attend to j <= abs_pos
            causal_disallowed = torch.triu(
                torch.ones(seq_len, kv_seq_len, device=device, dtype=torch.bool),
                diagonal=kv_seq_len - seq_len + 1,
            )
            causal_allowed = (~causal_disallowed).unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, kv_seq_len]

            if attention_mask is not None:
                # attention_mask: 1 for valid, 0 for padding
                mask_bool = attention_mask.bool()
                if mask_bool.shape[1] == kv_seq_len:
                    pad_allowed = mask_bool.unsqueeze(1).unsqueeze(2).expand(batch, 1, seq_len, kv_seq_len)
                else:
                    # Fallback if only current step mask is provided during cached decoding
                    pad_allowed = mask_bool[:, -1:].unsqueeze(1).unsqueeze(2).expand(batch, 1, seq_len, kv_seq_len)
                attn_mask = causal_allowed & pad_allowed
            else:
                attn_mask = causal_allowed

            # SDPA expects [batch, n_heads, seq_len, head_dim]; True in bool attn_mask means attend
            attn_output = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=self.attention_dropout if self.training else 0.0,
                is_causal=False,
            )
        else:
            # Manual attention computation
            attn_output = self._manual_attention(q, k, v, attention_mask, kv_seq_len, seq_len)

        # Reshape output: [batch, n_heads, seq_len, head_dim] -> [batch, seq_len, n_heads * head_dim]
        attn_output = attn_output.transpose(1, 2).reshape(batch, seq_len, self.n_heads * self.head_dim)

        # Output projection
        output = self.out_proj(attn_output)
        output = self.resid_dropout(output)

        return output, present_kv

    def _manual_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        kv_seq_len: int,
        seq_len: int,
    ) -> torch.Tensor:
        """Manual attention computation (fallback)."""
        batch, n_heads, _, head_dim = q.shape
        device = q.device

        # Scaled dot product
        scale = 1.0 / (head_dim ** 0.5)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # [batch, n_heads, seq_len, kv_seq_len]

        # Causal mask
        causal_mask = torch.triu(
            torch.ones(seq_len, kv_seq_len, device=device, dtype=torch.bool),
            diagonal=kv_seq_len - seq_len + 1
        )
        attn_scores.masked_fill_(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        # Padding mask
        if attention_mask is not None:
            # attention_mask: [batch, seq_len] or [batch, kv_seq_len]
            if attention_mask.shape[1] == kv_seq_len:
                pad_mask = attention_mask.unsqueeze(1).unsqueeze(2)  # [batch, 1, 1, kv_seq_len]
            else:
                pad_mask = attention_mask.unsqueeze(1).unsqueeze(2).expand(-1, 1, seq_len, -1)
            attn_scores.masked_fill_(~pad_mask.bool(), float("-inf"))

        # Softmax
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # Apply to values
        attn_output = torch.matmul(attn_weights, v)  # [batch, n_heads, seq_len, head_dim]

        return attn_output


class MultiHeadAttention(nn.Module):
    """
    Standard Multi-Head Attention (non-causal, for reference/comparison).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        dropout: float = 0.0,
        bias: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim

        self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=bias)
        self.k_proj = nn.Linear(d_model, n_heads * head_dim, bias=bias)
        self.v_proj = nn.Linear(d_model, n_heads * head_dim, bias=bias)
        self.out_proj = nn.Linear(n_heads * head_dim, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch, q_len, _ = query.shape
        _, kv_len, _ = key.shape

        q = self.q_proj(query).reshape(batch, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).reshape(batch, kv_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).reshape(batch, kv_len, self.n_heads, self.head_dim).transpose(1, 2)

        scale = 1.0 / (self.head_dim ** 0.5)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * scale

        if attention_mask is not None:
            attn_scores.masked_fill_(~attention_mask.bool().unsqueeze(1).unsqueeze(2), float("-inf"))

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).reshape(batch, q_len, self.n_heads * self.head_dim)

        return self.out_proj(attn_output)
