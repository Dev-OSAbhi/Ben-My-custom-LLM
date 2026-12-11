"""Text generation / inference engine."""

import asyncio
import threading
from dataclasses import dataclass
from typing import AsyncGenerator, Callable, Dict, Generator, List, Optional

import torch

from models.architecture import GPT, ModelConfig
from models.tokenizer import Tokenizer

from .sampling import Sampler


@dataclass
class GenerationConfig:
    """Configuration for text generation."""
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.9
    repetition_penalty: float = 1.0
    eos_token_id: Optional[int] = None
    pad_token_id: Optional[int] = None
    stop_sequences: Optional[List[List[int]]] = None
    stop_tokens: Optional[List[str]] = None
    use_cache: bool = True
    stream: bool = False

    def __post_init__(self):
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {self.top_p}")
        if self.repetition_penalty <= 0.0:
            raise ValueError(f"repetition_penalty must be > 0.0, got {self.repetition_penalty}")


class GenerationCancelledError(Exception):
    """Raised when an active generation is cancelled."""


class InferenceEngine:
    """
    High-level inference engine for text generation.

    Handles model loading, tokenization, and generation with
    KV caching, cancellation, and streaming support.
    """

    def __init__(
        self,
        model: GPT,
        tokenizer: Tokenizer,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or next(model.parameters()).device
        self.dtype = dtype

        # Move model to device/dtype and set to eval mode
        self.model = self.model.to(device=self.device, dtype=self.dtype)
        self.model.eval()

        self.default_config = GenerationConfig(
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        tokenizer_path: str,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "InferenceEngine":
        """Load inference engine from checkpoint and paired tokenizer."""
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        if "config" in checkpoint:
            config_dict = dict(checkpoint["config"])
            config_dict.pop("training", None)
        else:
            raise ValueError("Checkpoint missing config")

        config = ModelConfig.from_dict(config_dict)
        model = GPT(config)

        if "model" in checkpoint:
            model.load_state_dict(checkpoint["model"])
        else:
            model.load_state_dict(checkpoint)

        tokenizer = Tokenizer.from_pretrained(tokenizer_path)
        target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if dtype is None:
            target_dtype = torch.bfloat16 if target_device.type == "cuda" else torch.float32
        else:
            target_dtype = dtype

        return cls(model, tokenizer, target_device, target_dtype)

    def encode(self, text: str, add_special_tokens: bool = False) -> torch.Tensor:
        """Encode text to token IDs."""
        ids = self.tokenizer.encode(
            text,
            add_special_tokens=add_special_tokens,
            return_tensors=None,
        )
        if not ids:
            ids = [self.tokenizer.bos_token_id]
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def decode(self, token_ids: torch.Tensor | List[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs to text."""
        if isinstance(token_ids, torch.Tensor):
            if token_ids.dim() > 1:
                token_ids = token_ids.squeeze(0)
            token_ids = token_ids.tolist()
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def _resolve_stop_sequences(self, config: GenerationConfig) -> List[List[int]]:
        stop_sequences: List[List[int]] = list(config.stop_sequences or [])
        if config.stop_tokens:
            for token_str in config.stop_tokens:
                if token_str:
                    encoded = self.tokenizer.encode(token_str, add_special_tokens=False)
                    if encoded:
                        stop_sequences.append(encoded)
        return stop_sequences

    def _validate_and_prepare_input(
        self,
        input_ids: torch.Tensor,
        config: GenerationConfig,
    ) -> int:
        seq_len = input_ids.shape[1]
        max_seq_len = self.model.config.context_length
        if seq_len > max_seq_len:
            raise ValueError(
                f"Prompt length ({seq_len} tokens) exceeds model context length ({max_seq_len})."
            )
        available = max_seq_len - seq_len
        return min(config.max_new_tokens, max(0, available))

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
    ) -> str:
        """Generate text from prompt."""
        config = config or self.default_config
        input_ids = self.encode(prompt, add_special_tokens=False)
        output_ids = self._generate_ids(input_ids, config)
        new_tokens = output_ids[0, input_ids.size(1):]
        return self.decode(new_tokens)

    @torch.no_grad()
    def generate_ids(
        self,
        input_ids: torch.Tensor,
        config: Optional[GenerationConfig] = None,
    ) -> torch.Tensor:
        """Generate token IDs from input IDs."""
        config = config or self.default_config
        return self._generate_ids(input_ids, config)

    def _generate_ids(
        self,
        input_ids: torch.Tensor,
        config: GenerationConfig,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> torch.Tensor:
        """Internal generation loop using model KV cache tuples."""
        self.model.eval()
        input_ids = input_ids.to(self.device)
        batch_size = input_ids.shape[0]
        steps_to_run = self._validate_and_prepare_input(input_ids, config)
        if steps_to_run == 0:
            return input_ids

        eos_token_id = (
            config.eos_token_id
            if config.eos_token_id is not None
            else self.tokenizer.eos_token_id
        )
        stop_sequences = self._resolve_stop_sequences(config)

        sampler = Sampler(
            temperature=config.temperature,
            top_k=config.top_k,
            top_p=config.top_p,
            repetition_penalty=config.repetition_penalty,
        )

        past_key_values = None
        generated_tokens: List[List[int]] = [[] for _ in range(batch_size)]

        try:
            for step in range(steps_to_run):
                if should_cancel and should_cancel():
                    raise GenerationCancelledError("Generation cancelled")

                if config.use_cache and past_key_values is not None:
                    model_input = input_ids[:, -1:]
                else:
                    model_input = input_ids

                outputs = self.model(
                    input_ids=model_input,
                    past_key_values=past_key_values,
                    use_cache=config.use_cache,
                    return_dict=True,
                )

                logits = outputs["logits"][:, -1, :]
                past_key_values = outputs.get("past_key_values") if config.use_cache else None

                if batch_size == 1:
                    next_token = sampler(logits, generated_tokens[0])
                else:
                    tokens_per_item = [
                        sampler(logits[b : b + 1], generated_tokens[b])
                        for b in range(batch_size)
                    ]
                    next_token = torch.cat(tokens_per_item, dim=0)

                for b in range(batch_size):
                    generated_tokens[b].append(int(next_token[b].item()))

                input_ids = torch.cat([input_ids, next_token.unsqueeze(-1)], dim=-1)

                if eos_token_id is not None and (next_token == eos_token_id).all():
                    break

                if stop_sequences:
                    should_stop = True
                    for b in range(batch_size):
                        stopped = any(
                            len(generated_tokens[b]) >= len(seq)
                            and generated_tokens[b][-len(seq):] == seq
                            for seq in stop_sequences
                        )
                        if not stopped:
                            should_stop = False
                            break
                    if should_stop:
                        break
        finally:
            past_key_values = None
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

        return input_ids

    @torch.no_grad()
    def stream_generate(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> Generator[str, None, None]:
        """Stream generated text token by token with incremental decoding."""
        config = config or self.default_config
        self.model.eval()

        input_ids = self.encode(prompt, add_special_tokens=False)
        steps_to_run = self._validate_and_prepare_input(input_ids, config)
        if steps_to_run == 0:
            return

        eos_token_id = (
            config.eos_token_id
            if config.eos_token_id is not None
            else self.tokenizer.eos_token_id
        )
        stop_sequences = self._resolve_stop_sequences(config)

        sampler = Sampler(
            temperature=config.temperature,
            top_k=config.top_k,
            top_p=config.top_p,
            repetition_penalty=config.repetition_penalty,
        )

        past_key_values = None
        generated_tokens: List[int] = []
        emitted_text = ""

        try:
            for _ in range(steps_to_run):
                if should_cancel and should_cancel():
                    raise GenerationCancelledError("Generation cancelled")

                if config.use_cache and past_key_values is not None:
                    model_input = input_ids[:, -1:]
                else:
                    model_input = input_ids

                outputs = self.model(
                    input_ids=model_input,
                    past_key_values=past_key_values,
                    use_cache=config.use_cache,
                    return_dict=True,
                )

                logits = outputs["logits"][:, -1, :]
                past_key_values = outputs.get("past_key_values") if config.use_cache else None

                next_token = sampler(logits, generated_tokens)
                token_id = int(next_token[0].item())

                if eos_token_id is not None and token_id == eos_token_id:
                    break

                generated_tokens.append(token_id)
                input_ids = torch.cat([input_ids, next_token.unsqueeze(-1)], dim=-1)

                # Incremental decode preserves whitespace and multi-byte tokens
                full_text = self.decode(generated_tokens, skip_special_tokens=True)
                delta = full_text[len(emitted_text):]
                if delta:
                    emitted_text = full_text
                    yield delta

                if stop_sequences and any(
                    len(generated_tokens) >= len(seq)
                    and generated_tokens[-len(seq):] == seq
                    for seq in stop_sequences
                ):
                    break
        finally:
            past_key_values = None
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    async def astream_generate(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> AsyncGenerator[str, None]:
        """Asynchronous streaming wrapper around stream_generate."""
        stop_flag = threading.Event()

        def should_cancel() -> bool:
            return stop_flag.is_set() or (cancel_event is not None and cancel_event.is_set())

        gen = self.stream_generate(prompt, config=config, should_cancel=should_cancel)
        try:
            for chunk in gen:
                if should_cancel():
                    raise GenerationCancelledError("Generation cancelled")
                yield chunk
                await asyncio.sleep(0)
        finally:
            stop_flag.set()
            gen.close()

    def chat(
        self,
        messages: List[Dict[str, str]],
        config: Optional[GenerationConfig] = None,
    ) -> str:
        """Generate response for chat messages."""
        from models.tokenizer import ChatTemplate, apply_chat_template

        prompt = apply_chat_template(
            messages,
            template=ChatTemplate.CHATML,
            add_generation_prompt=True,
        )
        return self.generate(prompt, config)

    def chat_stream(
        self,
        messages: List[Dict[str, str]],
        config: Optional[GenerationConfig] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> Generator[str, None, None]:
        """Stream chat response."""
        from models.tokenizer import ChatTemplate, apply_chat_template

        prompt = apply_chat_template(
            messages,
            template=ChatTemplate.CHATML,
            add_generation_prompt=True,
        )
        yield from self.stream_generate(prompt, config, should_cancel=should_cancel)

    async def achat_stream(
        self,
        messages: List[Dict[str, str]],
        config: Optional[GenerationConfig] = None,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> AsyncGenerator[str, None]:
        """Async stream chat response."""
        from models.tokenizer import ChatTemplate, apply_chat_template

        prompt = apply_chat_template(
            messages,
            template=ChatTemplate.CHATML,
            add_generation_prompt=True,
        )
        async for chunk in self.astream_generate(prompt, config=config, cancel_event=cancel_event):
            yield chunk


def load_model_for_inference(
    checkpoint_path: str,
    tokenizer_path: str,
    device: Optional[str] = None,
) -> InferenceEngine:
    """Convenience function to load model for inference."""
    target_device = (
        torch.device(device)
        if device
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    return InferenceEngine.from_checkpoint(checkpoint_path, tokenizer_path, target_device)
