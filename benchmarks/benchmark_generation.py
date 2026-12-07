#!/usr/bin/env python
"""Benchmark inference prefill latency, TTFT, decode tokens/sec, and total latency."""

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.architecture import GPT, ModelConfig
from models.training.profiler import MemoryProfiler


def run_generation_benchmark(
    prompt_len: int = 32,
    new_tokens: int = 32,
    runs: int = 3,
    warmup: int = 1,
    use_cache: bool = True,
    device_str: str | None = None,
    config_path: str | None = None,
) -> dict:
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    if config_path:
        cfg = ModelConfig.from_yaml(config_path)
    else:
        cfg = ModelConfig(
            name="gpt_bench_tiny",
            vocab_size=1024,
            context_length=max(256, prompt_len + new_tokens + 8),
            n_layers=2,
            d_model=128,
            n_heads=4,
            head_dim=32,
            intermediate_size=256,
        )

    model = GPT(cfg).to(device=device, dtype=dtype)
    model.eval()
    profiler = MemoryProfiler(device)
    input_ids = torch.randint(0, cfg.vocab_size, (1, prompt_len), device=device)

    @torch.no_grad()
    def _single_run():
        t0 = time.perf_counter()
        out = model(input_ids, use_cache=use_cache, return_dict=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_prefill = time.perf_counter()

        next_tok = torch.argmax(out["logits"][:, -1, :], dim=-1, keepdim=True)
        seq = torch.cat([input_ids, next_tok], dim=-1)
        past = out["past_key_values"] if use_cache else None
        ttft = time.perf_counter() - t0

        t_decode_start = time.perf_counter()
        for _ in range(max(0, new_tokens - 1)):
            step_in = seq[:, -1:] if use_cache else seq
            step_out = model(step_in, past_key_values=past, use_cache=use_cache, return_dict=True)
            past = step_out["past_key_values"] if use_cache else None
            tok = torch.argmax(step_out["logits"][:, -1, :], dim=-1, keepdim=True)
            seq = torch.cat([seq, tok], dim=-1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_end = time.perf_counter()

        return {
            "prefill_ms": (t_prefill - t0) * 1000.0,
            "ttft_ms": ttft * 1000.0,
            "decode_s": t_end - t_decode_start,
            "total_ms": (t_end - t0) * 1000.0,
        }

    for _ in range(warmup):
        _single_run()

    records = []
    peak_mem = 0.0
    for i in range(runs):
        with profiler.profile(f"gen_run_{i}") as prof:
            rec = _single_run()
        records.append(rec)
        peak_mem = max(peak_mem, prof["snapshot"].gpu_peak_allocated_mb)

    mean_decode_s = statistics.mean(r["decode_s"] for r in records)
    decode_tokens = max(1, new_tokens - 1)
    return {
        "hardware": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "model": cfg.name,
        "parameter_count": model.num_parameters(),
        "use_cache": use_cache,
        "prompt_len": prompt_len,
        "new_tokens": new_tokens,
        "runs": runs,
        "mean_prefill_ms": round(statistics.mean(r["prefill_ms"] for r in records), 2),
        "mean_ttft_ms": round(statistics.mean(r["ttft_ms"] for r in records), 2),
        "mean_total_ms": round(statistics.mean(r["total_ms"] for r in records), 2),
        "decode_tokens_per_sec": round(decode_tokens / max(mean_decode_s, 1e-9), 2),
        "peak_gpu_memory_mb": peak_mem,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark autoregressive generation")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    res = run_generation_benchmark(
        prompt_len=args.prompt_len,
        new_tokens=args.new_tokens,
        runs=args.runs,
        use_cache=not args.no_cache,
        device_str=args.device,
        config_path=args.config,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
