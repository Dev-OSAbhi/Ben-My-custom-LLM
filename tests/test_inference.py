"""Inference engine unit tests: KV cache parity, sampling validation, streaming, cancellation."""

import asyncio
from pathlib import Path

import pytest
import torch

from models.architecture import GPT, ModelConfig
from models.inference import GenerationCancelledError, GenerationConfig, InferenceEngine
from models.tokenizer import Tokenizer, TokenizerConfig


def _build_engine(tmp_path: Path) -> InferenceEngine:
    tok_cfg = TokenizerConfig(vocab_size=128, min_frequency=1)
    tok = Tokenizer(tok_cfg)
    tok.train(["Hello world! Binary search is fast."] * 10, show_progress=False)

    model_cfg = ModelConfig(
        name="tiny_infer",
        vocab_size=len(tok),
        context_length=32,
        n_layers=2,
        d_model=32,
        n_heads=4,
        head_dim=8,
        intermediate_size=64,
    )
    model = GPT(model_cfg)
    return InferenceEngine(model, tok, device=torch.device("cpu"), dtype=torch.float32)


def test_generation_config_validation():
    with pytest.raises(ValueError):
        GenerationConfig(max_new_tokens=0)
    with pytest.raises(ValueError):
        GenerationConfig(temperature=-0.1)
    with pytest.raises(ValueError):
        GenerationConfig(top_p=1.5)
    with pytest.raises(ValueError):
        GenerationConfig(repetition_penalty=0.0)


def test_kv_cache_vs_uncached_greedy_parity(tmp_path: Path):
    torch.manual_seed(0)
    engine = _build_engine(tmp_path)
    prompt = "Hello world"
    input_ids = engine.encode(prompt)

    cfg_cached = GenerationConfig(
        max_new_tokens=10,
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        use_cache=True,
        eos_token_id=None,
    )
    cfg_uncached = GenerationConfig(
        max_new_tokens=10,
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        use_cache=False,
        eos_token_id=None,
    )

    out_cached = engine.generate_ids(input_ids, cfg_cached)
    out_uncached = engine.generate_ids(input_ids, cfg_uncached)
    assert torch.equal(out_cached, out_uncached)

    # Also verify GPT.generate direct KV cache parity
    gpt_cached = engine.model.generate(input_ids, max_new_tokens=8, temperature=0.0, top_k=0, top_p=1.0, use_cache=True)
    gpt_uncached = engine.model.generate(input_ids, max_new_tokens=8, temperature=0.0, top_k=0, top_p=1.0, use_cache=False)
    assert torch.equal(gpt_cached, gpt_uncached)


def test_context_overflow_raises(tmp_path: Path):
    engine = _build_engine(tmp_path)
    too_long = torch.ones((1, engine.model.config.context_length + 1), dtype=torch.long)
    with pytest.raises(ValueError, match="exceeds model context length"):
        engine.generate_ids(too_long, GenerationConfig(max_new_tokens=4))


def test_streaming_and_cancellation(tmp_path: Path):
    engine = _build_engine(tmp_path)
    cfg = GenerationConfig(max_new_tokens=8, temperature=0.0, top_k=0, top_p=1.0, use_cache=True)

    full = engine.generate("Hello", cfg)
    streamed = "".join(engine.stream_generate("Hello", cfg))
    assert streamed == full

    # Sync cancellation
    steps = 0

    def cancel_after_two():
        return steps >= 2

    collected = []
    with pytest.raises(GenerationCancelledError):
        for chunk in engine.stream_generate("Hello", cfg, should_cancel=cancel_after_two):
            collected.append(chunk)
            steps += 1
    assert steps == 2

    # Async streaming + cancellation
    async def run_async_cancel():
        event = asyncio.Event()
        chunks = []
        with pytest.raises(GenerationCancelledError):
            async for ch in engine.astream_generate("Hello", cfg, cancel_event=event):
                chunks.append(ch)
                if len(chunks) >= 2:
                    event.set()
        return chunks

    chunks = asyncio.run(run_async_cancel())
    assert len(chunks) == 2
