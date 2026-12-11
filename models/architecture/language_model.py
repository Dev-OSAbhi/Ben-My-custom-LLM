"""Decoder-only Transformer Language Model."""

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple, overload

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from .embedding import TokenEmbedding
from .normalization import RMSNorm
from .transformer_block import TransformerBlock


@dataclass
class ModelConfig:
    """Configuration for the GPT model."""
    name: str = "gpt_base_500m"
    architecture: str = "decoder_transformer"
    vocab_size: int = 16000
    context_length: int = 2048
    n_layers: int = 24
    d_model: int = 1536
    n_heads: int = 12
    head_dim: int = 128
    intermediate_size: int = 4096
    norm: str = "rmsnorm"
    activation: str = "swiglu"
    positional_embedding: str = "rope"
    tie_embeddings: bool = True
    attention_dropout: float = 0.0
    residual_dropout: float = 0.0
    embd_pdrop: float = 0.0
    rope_theta: float = 10000.0
    rope_scaling: Optional[float] = None
    bias: bool = False
    weight_tying: bool = True
    mlp_type: str = "swiglu_fused"
    mlp_activation: str = "silu"
    use_sdpa: bool = True

    def __post_init__(self):
        # Validate configuration
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        assert self.head_dim == self.d_model // self.n_heads, "head_dim must equal d_model / n_heads"
        assert self.n_layers > 0, "n_layers must be positive"
        assert self.vocab_size > 0, "vocab_size must be positive"
        assert self.context_length > 0, "context_length must be positive"

    @property
    def n_params(self) -> int:
        """Calculate approximate number of parameters."""
        # Embedding params
        emb_params = self.vocab_size * self.d_model
        if not self.tie_embeddings:
            emb_params *= 2  # Separate input/output embeddings

        # Transformer block params (per layer)
        # Attention: QKV + Out = 4 * d_model * d_model (ignoring bias)
        # Actually: QKV = 3 * d_model * (n_heads * head_dim) = 3 * d_model^2
        # Out = d_model^2
        # Total attention = 4 * d_model^2
        attn_params = 4 * self.d_model * self.d_model

        # MLP: Gate+Up + Down = 2 * d_model * intermediate + intermediate * d_model = 3 * d_model * intermediate
        mlp_params = 3 * self.d_model * self.intermediate_size

        # Layer norms: 2 * d_model per layer
        ln_params = 2 * self.d_model

        block_params = attn_params + mlp_params + ln_params
        total_block_params = block_params * self.n_layers

        # Final norm
        final_norm_params = self.d_model

        total = emb_params + total_block_params + final_norm_params
        return total

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "ModelConfig":
        return cls(**config_dict)

    @classmethod
    def from_yaml(cls, path: str) -> "ModelConfig":
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        if "model" in data:
            data = data["model"]
        return cls.from_dict(data)

    def save_yaml(self, path: str):
        with open(path, "w") as f:
            yaml.dump({"model": self.to_dict()}, f, default_flow_style=False)

    def save_json(self, path: str):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


class GPT(nn.Module):
    """
    Decoder-only Transformer Language Model.

    This is a GPT-style model with:
    - Token embeddings
    - Rotary Positional Embeddings (RoPE)
    - Pre-norm Transformer blocks with causal attention
    - SwiGLU MLP
    - RMSNorm
    - Tied input/output embeddings (optional)
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Token embeddings
        self.token_embedding = TokenEmbedding(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            dropout=config.embd_pdrop,
        )

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=config.d_model,
                n_heads=config.n_heads,
                head_dim=config.head_dim,
                intermediate_size=config.intermediate_size,
                max_seq_len=config.context_length,
                rope_theta=config.rope_theta,
                attention_dropout=config.attention_dropout,
                residual_dropout=config.residual_dropout,
                mlp_dropout=config.residual_dropout,  # Use same dropout for MLP
                bias=config.bias,
                use_sdpa=config.use_sdpa,
                mlp_type=config.mlp_type,
                mlp_activation=config.mlp_activation,
            )
            for _ in range(config.n_layers)
        ])

        # Final normalization
        self.final_norm = RMSNorm(config.d_model)

        # Language model head (output projection)
        self.lm_head: Optional[nn.Linear]
        if config.tie_embeddings:
            # Weight tying: use token embedding weights as output projection
            self.lm_head = None  # Will use token_embedding.weight
        else:
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Dropout
        self.dropout = nn.Dropout(config.embd_pdrop)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        """Initialize model weights."""
        if isinstance(module, nn.Linear):
            # Standard initialization for linear layers
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            # RMSNorm weight is already initialized to 1
            pass

    def get_input_embeddings(self) -> nn.Embedding:
        return self.token_embedding.embedding

    def set_input_embeddings(self, value: nn.Embedding):
        self.token_embedding.embedding = value

    def get_output_embeddings(self) -> nn.Module:
        if self.config.tie_embeddings:
            return self.token_embedding.embedding
        assert self.lm_head is not None
        return self.lm_head

    @overload
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        position_ids: Optional[torch.Tensor] = None,
        return_dict: Literal[True] = True,
    ) -> Dict[str, Any]: ...

    @overload
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        position_ids: Optional[torch.Tensor] = None,
        return_dict: Literal[False] = ...,
    ) -> Tuple[
        torch.Tensor,
        Optional[List[Tuple[torch.Tensor, torch.Tensor]]],
        List[torch.Tensor],
    ]: ...

    @overload
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        position_ids: Optional[torch.Tensor] = None,
        return_dict: bool = True,
    ) -> Any: ...

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        position_ids: Optional[torch.Tensor] = None,
        return_dict: bool = True,
    ) -> Any:
        """
        Forward pass of the model.

        Args:
            input_ids: Token IDs [batch, seq_len]
            attention_mask: Attention mask [batch, seq_len] (1 for valid, 0 for padding)
            past_key_values: List of KV caches for each layer
            use_cache: Whether to return KV caches
            position_ids: Position indices [batch, seq_len]
            return_dict: Whether to return a dictionary

        Returns:
            Dictionary with logits, past_key_values, hidden_states
        """
        batch, seq_len = input_ids.shape
        device = input_ids.device

        # Validate sequence length
        if seq_len > self.config.context_length:
            raise ValueError(
                f"Sequence length {seq_len} exceeds context length {self.config.context_length}"
            )

        # Token embeddings
        x = self.token_embedding(input_ids)  # [batch, seq_len, d_model]
        x = self.dropout(x)

        # Prepare position IDs if not provided
        if position_ids is None:
            past_len = past_key_values[0][0].shape[2] if past_key_values is not None else 0
            position_ids = torch.arange(past_len, past_len + seq_len, device=device).unsqueeze(0).expand(batch, -1)

        # Process through transformer blocks
        present_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = (
            [] if use_cache else None
        )
        all_hidden_states: List[torch.Tensor] = []

        for i, block in enumerate(self.blocks):
            if return_dict:
                all_hidden_states.append(x)

            past_kv = past_key_values[i] if past_key_values is not None else None

            x, present_kv = block(
                x,
                attention_mask=attention_mask,
                past_kv=past_kv,
                use_cache=use_cache,
                position_ids=position_ids,
            )

            if use_cache and present_key_values is not None and present_kv is not None:
                present_key_values.append(present_kv)

        # Final normalization
        x = self.final_norm(x)

        # Language model head
        if self.config.tie_embeddings:
            logits = F.linear(x, self.token_embedding.weight)
        else:
            assert self.lm_head is not None
            logits = self.lm_head(x)

        if not return_dict:
            return (logits, present_key_values, all_hidden_states)

        return {
            "logits": logits,
            "past_key_values": present_key_values,
            "hidden_states": all_hidden_states if return_dict else None,
        }

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute language modeling loss.

        Args:
            input_ids: Input token IDs [batch, seq_len]
            labels: Target token IDs [batch, seq_len] (shifted by 1 for next-token prediction)
            attention_mask: Attention mask [batch, seq_len]

        Returns:
            loss, logits
        """
        outputs = self.forward(input_ids, attention_mask=attention_mask, return_dict=True)
        logits = outputs["logits"]

        if labels is None:
            # For causal LM, labels are input_ids shifted by 1
            labels = input_ids[:, 1:].contiguous()
            logits = logits[:, :-1].contiguous()
            if attention_mask is not None:
                attention_mask = attention_mask[:, 1:].contiguous()

        # Flatten for cross entropy
        # logits: [batch * seq_len, vocab_size]
        # labels: [batch * seq_len]
        logits = logits.view(-1, self.config.vocab_size)
        labels = labels.view(-1)

        # Compute loss
        loss = F.cross_entropy(logits, labels, ignore_index=-100, reduction="none")

        if attention_mask is not None:
            # Apply mask to loss
            mask = attention_mask.view(-1)
            loss = loss * mask
            loss = loss.sum() / mask.sum().clamp(min=1)
        else:
            loss = loss.mean()

        return loss, logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = True,
        stop_sequences: Optional[List[List[int]]] = None,
    ) -> torch.Tensor:
        """
        Generate text using the model.

        Args:
            input_ids: Initial token IDs [batch, seq_len]
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling
            top_p: Nucleus sampling
            repetition_penalty: Penalty for repeated tokens
            eos_token_id: End-of-sequence token ID
            pad_token_id: Padding token ID
            attention_mask: Attention mask for input
            use_cache: Whether to use KV caching
            stop_sequences: List of token sequences that stop generation

        Returns:
            Generated token IDs [batch, seq_len + max_new_tokens]
        """
        self.eval()
        batch, seq_len = input_ids.shape
        device = input_ids.device

        # Initialize KV cache
        past_key_values = None

        # Track generated tokens for repetition penalty
        generated_tokens: List[List[int]] = [[] for _ in range(batch)]

        for step in range(max_new_tokens):
            if input_ids.size(1) >= self.config.context_length:
                break

            # Forward pass
            outputs = self.forward(
                input_ids=input_ids if past_key_values is None else input_ids[:, -1:],
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
                return_dict=True,
            )

            logits = outputs["logits"][:, -1, :]  # Last token logits [batch, vocab]
            past_key_values = outputs["past_key_values"]

            # Apply repetition penalty
            if repetition_penalty != 1.0:
                for b in range(batch):
                    for token_id in set(generated_tokens[b]):
                        if logits[b, token_id] > 0:
                            logits[b, token_id] /= repetition_penalty
                        else:
                            logits[b, token_id] *= repetition_penalty

            # Apply temperature
            if temperature > 0:
                logits = logits / temperature

            # Top-k filtering
            if top_k > 0:
                k_val = min(top_k, logits.size(-1))
                indices_to_remove = logits < torch.topk(logits, k_val)[0][..., -1, None]
                logits[indices_to_remove] = float("-inf")

            # Top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = float("-inf")

            # Sample next token
            if temperature == 0:
                # Greedy decoding
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            # Add to generated tokens
            for b in range(batch):
                generated_tokens[b].append(int(next_token[b].item()))

            # Append to input_ids
            input_ids = torch.cat([input_ids, next_token], dim=1)

            # Update attention mask
            if attention_mask is not None:
                attention_mask = torch.cat([
                    attention_mask,
                    torch.ones((batch, 1), device=device, dtype=attention_mask.dtype)
                ], dim=1)

            # Check for EOS
            if eos_token_id is not None:
                if (next_token == eos_token_id).all():
                    break

            # Check stop sequences
            if stop_sequences:
                max_stop_len = max(len(s) for s in stop_sequences)
                all_stopped = True
                for b in range(batch):
                    recent = generated_tokens[b][-max_stop_len:]
                    if not any(len(recent) >= len(s) and recent[-len(s):] == s for s in stop_sequences):
                        all_stopped = False
                        break
                if all_stopped:
                    break

        return input_ids

    def num_parameters(self, only_trainable: bool = False) -> int:
        """Count model parameters."""
        if only_trainable:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def parameter_summary(self) -> Dict[str, int]:
        """Get parameter count breakdown."""
        summary = {}
        for name, param in self.named_parameters():
            # Group by module type
            parts = name.split(".")
            if len(parts) > 0:
                module_type = parts[0]
                if module_type not in summary:
                    summary[module_type] = 0
                summary[module_type] += param.numel()
        return summary

    @classmethod
    def from_config(cls, config: ModelConfig) -> "GPT":
        return cls(config)

    @classmethod
    def from_pretrained(cls, checkpoint_path: str, config_path: Optional[str] = None) -> "GPT":
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        if config_path:
            config = ModelConfig.from_yaml(config_path)
        elif "config" in checkpoint:
            config = ModelConfig.from_dict(checkpoint["config"])
        else:
            raise ValueError("Config not found in checkpoint or config_path not provided")

        model = cls(config)

        # Load state dict
        if "model" in checkpoint:
            model.load_state_dict(checkpoint["model"])
        else:
            model.load_state_dict(checkpoint)

        return model

    def save_pretrained(self, save_path: str, optimizer=None, scheduler=None, step: int = 0):
        """Save model checkpoint."""
        checkpoint = {
            "model": self.state_dict(),
            "config": self.config.to_dict(),
            "step": step,
        }
        if optimizer is not None:
            checkpoint["optimizer"] = optimizer.state_dict()
        if scheduler is not None:
            checkpoint["scheduler"] = scheduler.state_dict()

        torch.save(checkpoint, save_path)

    def save_inference_model(self, save_path: str):
        """Save lightweight inference model (weights + config only)."""
        checkpoint = {
            "model": self.state_dict(),
            "config": self.config.to_dict(),
        }
        torch.save(checkpoint, save_path)
