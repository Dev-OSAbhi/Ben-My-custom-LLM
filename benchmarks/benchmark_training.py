#!/usr/bin/env python
"""Benchmark training throughput (tokens/sec), step latency, and peak memory."""

import argparse
import json
import platform
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.architecture import GPT, ModelConfig
from models.training.profiler import MemoryProfiler


def run_training_benchmark(
    config_path: str | None = None,
    batch_size: int = 2,
    seq_len: int = 128,
    warmup_steps: int = 2,
    measure_steps: int = 5,
    device_str: str | None = None,
    tiny: bool = False,
) -> dict:
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    if tiny or not config_path:
        model_cfg = ModelConfig(
            name="gpt_bench_tiny",
            vocab_size=1024,
            context_length=max(256, seq_len),
            n_layers=2,
            d_model=128,
            n_heads=4,
            head_dim=32,
            intermediate_size=256,
        )
    else:
        model_cfg = ModelConfig.from_yaml(config_path)

    model = GPT(model_cfg).to(device=device, dtype=dtype)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    profiler = MemoryProfiler(device)

    input_ids = torch.randint(0, model_cfg.vocab_size, (batch_size, seq_len), device=device)

    def _step():
        optimizer.zero_grad(set_to_none=True)
        loss, _ = model.compute_loss(input_ids)
        loss.backward()
        optimizer.step()

    for _ in range(warmup_steps):
        _step()

    step_times = []
    peak_mem_mb = 0.0
    for i in range(measure_steps):
        with profiler.profile(f"train_step_{i}") as prof:
            _step()
        snap = prof["snapshot"]
        step_times.append(snap.elapsed_ms / 1000.0)
        peak_mem_mb = max(peak_mem_mb, snap.gpu_peak_allocated_mb)

    tokens_per_step = batch_size * seq_len
    mean_step = statistics.mean(step_times)
    return {
        "hardware": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "model": model_cfg.name,
        "parameter_count": model.num_parameters(),
        "batch_size": batch_size,
        "seq_len": seq_len,
        "dtype": str(dtype),
        "warmup_steps": warmup_steps,
        "measure_steps": measure_steps,
        "mean_step_time_ms": round(mean_step * 1000.0, 2),
        "tokens_per_sec": round(tokens_per_step / max(mean_step, 1e-9), 2),
        "peak_gpu_memory_mb": peak_mem_mb,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark training throughput")
    parser.add_argument("--config", type=str, default=None, help="Model YAML config")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--tiny", action="store_true", help="Use tiny model for quick CPU check")
    args = parser.parse_args()

    res = run_training_benchmark(
        config_path=args.config,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        warmup_steps=args.warmup_steps,
        measure_steps=args.steps,
        device_str=args.device,
        tiny=args.tiny,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
