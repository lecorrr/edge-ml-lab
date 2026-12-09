"""The rules that choose the mode, the head, the student and the deployed variant. NumPy-free.

Every rule reads validation results only; the test split is scored after all choices are made.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from edgeml.vision.contracts import VisionError


@dataclass(frozen=True)
class Scored:
    """One model file, run one way, in one mode, on one split."""

    key: str
    model: str  # training run, e.g. "n-tiles"
    variant: str  # backend and precision, e.g. "trt-int8-entropy-headfp16"
    mode: str  # e.g. "tiles-640"
    metrics: dict[str, float]
    latency: dict[str, float]  # timing.Latency as a dict
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def ap(self) -> float:
        return self.metrics["ap"]

    @property
    def median_ms(self) -> float:
        return self.latency["median_ms"]


def most_accurate(rows: Sequence[Scored]) -> Scored:
    """Highest AP; between equal APs, the faster one."""
    if not rows:
        raise VisionError("nothing to choose from")
    return max(rows, key=lambda r: (round(r.ap, 6), -r.median_ms))


def fastest_within(rows: Sequence[Scored], reference: Scored, tolerance_ap: float) -> Scored:
    """The lowest median latency among rows whose AP is at most `tolerance_ap` below the
    reference's; the reference itself always qualifies."""
    allowed = [r for r in rows if r.ap >= reference.ap - tolerance_ap]
    return min([reference, *allowed], key=lambda r: (r.median_ms, -r.ap))
