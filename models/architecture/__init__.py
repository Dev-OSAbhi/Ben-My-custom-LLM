"""Architecture module for the transformer model."""

from .attention import CausalSelfAttention, MultiHeadAttention
from .embedding import PositionalEmbedding, RotaryEmbedding, TokenEmbedding
from .language_model import GPT, ModelConfig
from .mlp import GatedMLP, StandardMLP, SwiGLU, SwiGLU_Fused
from .normalization import LayerNorm, RMSNorm
from .rope import RoPE, apply_rope, precompute_rope_cache, rotate_half
from .transformer_block import TransformerBlock, TransformerBlockPostNorm

__all__ = [
    # Normalization
    "RMSNorm",
    "LayerNorm",
    # RoPE
    "RoPE",
    "apply_rope",
    "precompute_rope_cache",
    "rotate_half",
    # Attention
    "CausalSelfAttention",
    "MultiHeadAttention",
    # MLP
    "SwiGLU",
    "SwiGLU_Fused",
    "GatedMLP",
    "StandardMLP",
    # Transformer Block
    "TransformerBlock",
    "TransformerBlockPostNorm",
    # Embedding
    "TokenEmbedding",
    "PositionalEmbedding",
    "RotaryEmbedding",
    # Main Model
    "GPT",
    "ModelConfig",
]
