"""Hardware-aware throughput (rollout vs learner tok/s) & peak memory profiler (CUDA / MPS / CPU)."""

from __future__ import annotations

import platform
import resource
import time
from dataclasses import dataclass

import torch


def select_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def current_peak_memory_gb(device: torch.device) -> float:
    """Return peak accelerator / unified-driver allocated memory in GiB."""
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0**3)
    if device.type == "mps":
        # driver_allocated_memory reflects Metal heap footprint on Apple Silicon unified memory
        drv = float(torch.mps.driver_allocated_memory())
        cur = float(torch.mps.current_allocated_memory())
        return max(drv, cur) / (1024.0**3)
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports KiB
    divisor = (1024.0**3) if platform.system() == "Darwin" else (1024.0**2)
    return float(ru) / divisor


@dataclass
class ThroughputMeter:
    device: torch.device
    rollout_tokens: int = 0
    rollout_sec: float = 0.0
    learner_tokens: int = 0
    learner_sec: float = 0.0
    verifier_calls: int = 0
    verifier_sec: float = 0.0
    peak_mem_gb: float = 0.0

    def record_rollout(self, n_tokens: int, elapsed_s: float) -> float:
        self.rollout_tokens += int(n_tokens)
        self.rollout_sec += max(1e-6, elapsed_s)
        self.peak_mem_gb = max(self.peak_mem_gb, current_peak_memory_gb(self.device))
        return n_tokens / max(1e-6, elapsed_s)

    def record_learner(self, n_tokens: int, elapsed_s: float) -> float:
        self.learner_tokens += int(n_tokens)
        self.learner_sec += max(1e-6, elapsed_s)
        self.peak_mem_gb = max(self.peak_mem_gb, current_peak_memory_gb(self.device))
        return n_tokens / max(1e-6, elapsed_s)

    def record_verifier(self, n_calls: int, elapsed_s: float) -> float:
        self.verifier_calls += int(n_calls)
        self.verifier_sec += max(1e-6, elapsed_s)
        return (elapsed_s * 1000.0) / max(1, n_calls)

    def summary(self) -> dict[str, float | str]:
        total_wall_s = self.rollout_sec + self.learner_sec + self.verifier_sec
        return {
            "device": str(self.device),
            "rollout_tokens": self.rollout_tokens,
            "rollout_tok_per_s": round(self.rollout_tokens / max(1e-6, self.rollout_sec), 2),
            "learner_tokens": self.learner_tokens,
            "learner_tok_per_s": round(self.learner_tokens / max(1e-6, self.learner_sec), 2),
            "verifier_calls": self.verifier_calls,
            "verifier_ms_per_rollout": round((self.verifier_sec * 1000.0) / max(1, self.verifier_calls), 3),
            "wall_clock_sec": round(total_wall_s, 2),
            "accelerator_hours": round(total_wall_s / 3600.0, 5),
            "peak_memory_gb": round(self.peak_mem_gb, 3),
        }


class StageTimer:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.t0 = 0.0
        self.elapsed = 0.0

    def __enter__(self) -> StageTimer:
        sync_device(self.device)
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *_: object) -> None:
        sync_device(self.device)
        self.elapsed = time.perf_counter() - self.t0
