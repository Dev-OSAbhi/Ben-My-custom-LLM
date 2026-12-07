#!/usr/bin/env python
"""Benchmark FastAPI backend concurrency, queue limits, and response times."""

import argparse
import asyncio
import json
import statistics
import time

import httpx


async def _send_one(client: httpx.AsyncClient, url: str, model: str, prompt: str, max_tokens: int):
    t0 = time.perf_counter()
    resp = await client.post(
        f"{url}/api/chat",
        json={
            "model": model,
            "message": prompt,
            "stream": False,
            "generation": {"max_new_tokens": max_tokens, "temperature": 0.0, "top_k": 0, "top_p": 1.0},
        },
        timeout=120.0,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {"status": resp.status_code, "elapsed_ms": elapsed_ms}


async def run_concurrency_benchmark(
    base_url: str,
    model: str,
    concurrency: int,
    total_requests: int,
    max_tokens: int,
) -> dict:
    sem = asyncio.Semaphore(concurrency)
    results = []

    async with httpx.AsyncClient() as client:
        async def _bounded(idx: int):
            async with sem:
                return await _send_one(client, base_url, model, f"Test prompt {idx}", max_tokens)

        t_start = time.perf_counter()
        results = await asyncio.gather(*[_bounded(i) for i in range(total_requests)])
        wall_s = time.perf_counter() - t_start

    ok_latencies = [r["elapsed_ms"] for r in results if r["status"] == 200]
    rejected = sum(1 for r in results if r["status"] == 429)
    errors = sum(1 for r in results if r["status"] not in (200, 429))

    return {
        "base_url": base_url,
        "model": model,
        "concurrency": concurrency,
        "total_requests": total_requests,
        "succeeded": len(ok_latencies),
        "rate_limited_or_queued_429": rejected,
        "other_errors": errors,
        "wall_time_s": round(wall_s, 3),
        "mean_latency_ms": round(statistics.mean(ok_latencies), 2) if ok_latencies else None,
        "max_latency_ms": round(max(ok_latencies), 2) if ok_latencies else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark backend concurrency behavior")
    parser.add_argument("--url", default="http://localhost:8000", help="Backend base URL")
    parser.add_argument("--model", default="gpt-instruct", help="Target model ID")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()

    res = asyncio.run(
        run_concurrency_benchmark(args.url, args.model, args.concurrency, args.requests, args.max_tokens)
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
