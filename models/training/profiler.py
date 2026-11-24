"""Memory and timing profiling utilities for training and inference."""

import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any, Dict

import psutil
import torch


@dataclass
class ProfileSnapshot:
    label: str
    elapsed_ms: float
    cpu_rss_mb: float
    gpu_allocated_mb: float
    gpu_peak_allocated_mb: float
    gpu_reserved_mb: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MemoryProfiler:
    """Tracks CPU RSS and CUDA peak memory across execution blocks."""

    def __init__(self, device: torch.device | None = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @contextmanager
    def profile(self, label: str):
        proc = psutil.Process()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

        start = time.perf_counter()
        result: Dict[str, ProfileSnapshot] = {}
        try:
            yield result
        finally:
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
                alloc_mb = torch.cuda.memory_allocated(self.device) / 1e6
                peak_mb = torch.cuda.max_memory_allocated(self.device) / 1e6
                res_mb = torch.cuda.memory_reserved(self.device) / 1e6
            else:
                alloc_mb = peak_mb = res_mb = 0.0

            elapsed_ms = (time.perf_counter() - start) * 1000.0
            rss_mb = proc.memory_info().rss / 1e6
            result["snapshot"] = ProfileSnapshot(
                label=label,
                elapsed_ms=round(elapsed_ms, 3),
                cpu_rss_mb=round(rss_mb, 2),
                gpu_allocated_mb=round(alloc_mb, 2),
                gpu_peak_allocated_mb=round(peak_mb, 2),
                gpu_reserved_mb=round(res_mb, 2),
            )
