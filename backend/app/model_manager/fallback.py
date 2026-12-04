"""Fallback tokenizer and inference engine when trained checkpoints are absent."""

import asyncio
import hashlib
import re
from dataclasses import dataclass
from typing import AsyncGenerator, List, Optional

from backend.app.model_manager.registry import ModelMetadata
from models.inference import GenerationCancelledError, GenerationConfig


class FallbackTokenizer:
    """Deterministic lightweight tokenizer used by fallback demo models."""

    eos_token_id: int = 2
    bos_token_id: int = 1
    pad_token_id: int = 0

    _TOKEN_PATTERN = re.compile(r"<\|im_start\|>|<\|im_end\|>|\w+|[^\w\s]|\s+")

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if not text:
            return [self.bos_token_id] if add_special_tokens else []
        pieces = self._TOKEN_PATTERN.findall(text)
        ids = [
            10 + (int(hashlib.md5(piece.encode("utf-8")).hexdigest()[:8], 16) % 30000)
            for piece in pieces
        ]
        if add_special_tokens:
            return [self.bos_token_id, *ids, self.eos_token_id]
        return ids


@dataclass
class FallbackModelConfig:
    """Minimal model config stub matching GPT.config attributes."""

    context_length: int = 2048


class FallbackModelStub:
    """Minimal model stub matching GPT.num_parameters() and GPT.config."""

    def __init__(self, context_length: int, parameter_count: int):
        self.config = FallbackModelConfig(context_length=context_length)
        self._parameter_count = parameter_count

    def num_parameters(self) -> int:
        return self._parameter_count


class FallbackInferenceEngine:
    """
    Simulated SSE-capable inference engine used when no trained weights exist yet.

    Allows full end-to-end verification of the frontend UI, conversation persistence,
    model switching, SSE streaming, generation controls, and cancellation.
    """

    is_fallback: bool = True

    def __init__(self, metadata: ModelMetadata):
        self.metadata = metadata
        self.tokenizer = FallbackTokenizer()
        self.model = FallbackModelStub(
            context_length=metadata.context_length,
            parameter_count=metadata.parameter_count,
        )

    @staticmethod
    def _extract_last_user_message(prompt: str) -> str:
        matches = re.findall(r"<\|im_start\|>user\s*(.*?)<\|im_end\|>", prompt, flags=re.DOTALL)
        if matches:
            return matches[-1].strip()
        cleaned = re.sub(r"<\|im_start\|>.*?(\n|$)|<\|im_end\|>", "", prompt).strip()
        return cleaned

    def _build_reply(self, prompt: str, config: GenerationConfig) -> str:
        user_text = self._extract_last_user_message(prompt)
        lower = user_text.lower()

        if self.metadata.training_stage == "pretrained":
            preview = user_text[:120] + ("..." if len(user_text) > 120 else "")
            return (
                f"{preview} — **[Demo Fallback: `{self.metadata.model_id}`]**\n\n"
                "No trained checkpoint was found on disk yet, so the API is serving a simulated "
                "completion stream. Once you train and save `artifacts/gpt-base/model.pt` and "
                "`artifacts/tokenizer`, real next-token predictions will automatically replace this fallback."
            )

        if any(greet in lower for greet in ("hello", "hi", "hey", "greetings")):
            lead = "Hello! I'm **Ben**, running right now in **Demo Fallback Mode** because trained weights haven't been created yet."
        elif "code" in lower or "python" in lower or "example" in lower:
            lead = (
                "Here is a quick sample response in **Demo Fallback Mode** (no trained checkpoint loaded yet):\n\n"
                "```python\ndef health_check() -> str:\n    return \"Backend, DB, and SSE streaming are working!\"\n```"
            )
        else:
            snippet = user_text[:160] + ("..." if len(user_text) > 160 else "")
            lead = (
                f"I received your message: *\"{snippet}\"*\n\n"
                "I'm currently responding in **Demo Fallback Mode** because the custom Transformer "
                "checkpoint hasn't been trained yet."
            )

        return (
            f"{lead}\n\n"
            f"- **Active model:** `{self.metadata.model_id}`\n"
            f"- **Sampling config:** temperature `{config.temperature}`, top-k `{config.top_k}`, "
            f"top-p `{config.top_p}`, max tokens `{config.max_new_tokens}`\n"
            "- **Status:** Streaming, cancellation, model switching, and chat history persistence are active."
        )

    async def astream_generate(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> AsyncGenerator[str, None]:
        """Stream simulated token chunks asynchronously while supporting cancellation."""
        cfg = config or GenerationConfig()
        reply = self._build_reply(prompt, cfg)
        chunks = re.findall(r"\S+\s*|\n+", reply)

        emitted = 0
        accumulated = ""
        for chunk in chunks:
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelledError("Generation cancelled")
            if emitted >= cfg.max_new_tokens:
                break

            accumulated += chunk
            emitted += 1

            if cfg.stop_tokens and any(tok and tok in accumulated for tok in cfg.stop_tokens):
                break

            yield chunk
            await asyncio.sleep(0.025)
