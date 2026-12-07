#!/usr/bin/env python
"""Compare cached vs uncached generation latency and throughput."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.benchmark_generation import run_generation_benchmark


def main():
    parser = argparse.ArgumentParser(description="Benchmark KV cache speedup")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--new-tokens", type=int, default=48)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cached = run_generation_benchmark(
        prompt_len=args.prompt_len,
        new_tokens=args.new_tokens,
        runs=args.runs,
        use_cache=True,
        device_str=args.device,
        config_path=args.config,
    )
    uncached = run_generation_benchmark(
        prompt_len=args.prompt_len,
        new_tokens=args.new_tokens,
        runs=args.runs,
        use_cache=False,
        device_str=args.device,
        config_path=args.config,
    )

    speedup = uncached["mean_total_ms"] / max(cached["mean_total_ms"], 1e-9)
    report = {
        "cached": cached,
        "uncached": uncached,
        "total_latency_speedup": round(speedup, 2),
        "decode_tok_s_ratio": round(
            cached["decode_tokens_per_sec"] / max(uncached["decode_tokens_per_sec"], 1e-9), 2
        ),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
