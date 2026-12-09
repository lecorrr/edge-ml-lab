"""Latency summaries. NumPy only."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from edgeml.vision.contracts import VisionError


@dataclass(frozen=True)
class Latency:
    """Milliseconds per frame over `runs` timed frames."""

    median_ms: float
    p90_ms: float
    p99_ms: float
    mean_ms: float
    runs: int

    @property
    def fps(self) -> float:
        """Frames per second at the median latency, one frame at a time."""
        return 1000.0 / self.median_ms


def summarize(times_ms: Sequence[float]) -> Latency:
    values = np.asarray(times_ms, dtype=np.float64)
    if values.size == 0:
        raise VisionError("no timed runs to summarise")
    if not np.isfinite(values).all() or (values <= 0).any():
        raise VisionError("latencies must be positive and finite; was the clock read correctly?")
    p50, p90, p99 = np.percentile(values, [50, 90, 99])
    return Latency(
        median_ms=round(float(p50), 3),
        p90_ms=round(float(p90), 3),
        p99_ms=round(float(p99), 3),
        mean_ms=round(float(values.mean()), 3),
        runs=int(values.size),
    )
