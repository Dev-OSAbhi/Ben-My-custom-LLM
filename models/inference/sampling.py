"""Sampling utilities for text generation."""

from typing import List, Optional

import torch
import torch.nn.functional as F


def top_k_filter(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """
    Filter logits to keep only top-k tokens.

    Args:
        logits: Logits tensor [..., vocab_size]
        top_k: Number of top tokens to keep

    Returns:
        Filtered logits
    """
    if top_k <= 0:
        return logits

    top_k = min(top_k, logits.size(-1))
    indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
    logits = logits.masked_fill(indices_to_remove, float("-inf"))
    return logits


def top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """
    Filter logits using nucleus (top-p) sampling.

    Args:
        logits: Logits tensor [..., vocab_size]
        top_p: Cumulative probability threshold

    Returns:
        Filtered logits
    """
    if top_p >= 1.0:
        return logits

    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

    # Remove tokens with cumulative probability above threshold
    sorted_indices_to_remove = cumulative_probs > top_p
    # Shift to keep first token above threshold
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = 0

    # Scatter back to original indexing
    indices_to_remove = sorted_indices_to_remove.scatter(-1, sorted_indices, sorted_indices_to_remove)
    logits = logits.masked_fill(indices_to_remove, float("-inf"))
    return logits


def apply_repetition_penalty(
    logits: torch.Tensor,
    generated_tokens: List[int],
    penalty: float,
) -> torch.Tensor:
    """
    Apply repetition penalty to logits.

    Args:
        logits: Logits tensor [batch, vocab_size]
        generated_tokens: List of already generated token IDs
        penalty: Penalty factor (>1.0 penalizes repetition)

    Returns:
        Modified logits
    """
    if penalty == 1.0 or not generated_tokens:
        return logits

    for token_id in set(generated_tokens):
        logits[:, token_id] /= penalty

    return logits


def sample_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    generated_tokens: Optional[List[int]] = None,
) -> torch.Tensor:
    """
    Sample a single token from logits.

    Args:
        logits: Logits tensor [batch, vocab_size]
        temperature: Sampling temperature
        top_k: Top-k filtering
        top_p: Top-p (nucleus) filtering
        repetition_penalty: Repetition penalty
        generated_tokens: Previously generated tokens for repetition penalty

    Returns:
        Sampled token IDs [batch]
    """
    # Apply repetition penalty
    if repetition_penalty != 1.0 and generated_tokens:
        logits = apply_repetition_penalty(logits, generated_tokens, repetition_penalty)

    # Apply temperature
    if temperature > 0:
        logits = logits / temperature

    # Apply top-k filtering
    if top_k > 0:
        logits = top_k_filter(logits, top_k)

    # Apply top-p filtering
    if top_p < 1.0:
        logits = top_p_filter(logits, top_p)

    # Sample
    if temperature == 0:
        # Greedy decoding
        token = torch.argmax(logits, dim=-1)
    else:
        probs = F.softmax(logits, dim=-1)
        token = torch.multinomial(probs, num_samples=1).squeeze(-1)

    return token


class Sampler:
    """Configurable sampler for text generation."""

    def __init__(
        self,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
    ):
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty

    def __call__(
        self,
        logits: torch.Tensor,
        generated_tokens: Optional[List[int]] = None,
    ) -> torch.Tensor:
        return sample_token(
            logits,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            repetition_penalty=self.repetition_penalty,
            generated_tokens=generated_tokens,
        )


def sample_sequence(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    sampler: Sampler,
    eos_token_id: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    use_cache: bool = True,
) -> torch.Tensor:
    """
    Generate a sequence using the model and sampler.

    Args:
        model: Language model
        input_ids: Initial token IDs [batch, seq_len]
        max_new_tokens: Maximum tokens to generate
        sampler: Sampler instance
        eos_token_id: End-of-sequence token ID
        pad_token_id: Padding token ID
        use_cache: Whether to use KV cache

    Returns:
        Generated token IDs [batch, seq_len + max_new_tokens]
    """
    model.eval()
    batch_size = input_ids.size(0)
    generated: List[List[int]] = [[] for _ in range(batch_size)]

    past_key_values = None

    for _ in range(max_new_tokens):
        # Forward pass
        outputs = model(
            input_ids=input_ids if past_key_values is None else input_ids[:, -1:],
            past_key_values=past_key_values,
            use_cache=use_cache,
            return_dict=True,
        )

        logits = outputs["logits"][:, -1, :]  # Last token logits
        past_key_values = outputs.get("past_key_values")

        # Sample next token
        next_token = sampler(logits, generated[0] if generated else None)

        # Add to generated
        for b in range(batch_size):
            generated[b].append(int(next_token[b].item()))

        # Append to input_ids
        input_ids = torch.cat([input_ids, next_token.unsqueeze(-1)], dim=-1)

        # Check for EOS
        if eos_token_id is not None and (next_token == eos_token_id).all():
            break

    return input_ids
