"""SKAB's pooled F1, FAR and MAR, with bootstrap intervals over experiments."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from edgeml.sensors.contracts import LabelArray, SensorsError


@dataclass(frozen=True)
class Confusion:
    tp: int
    fp: int
    tn: int
    fn: int

    @classmethod
    def from_labels(cls, truth: LabelArray, prediction: LabelArray) -> Confusion:
        if truth.shape != prediction.shape:
            raise SensorsError(f"{truth.shape} labels against {prediction.shape} predictions")
        t, p = truth.astype(bool), prediction.astype(bool)
        return cls(
            tp=int(np.sum(t & p)),
            fp=int(np.sum(~t & p)),
            tn=int(np.sum(~t & ~p)),
            fn=int(np.sum(t & ~p)),
        )

    def __add__(self, other: Confusion) -> Confusion:
        return Confusion(
            self.tp + other.tp, self.fp + other.fp, self.tn + other.tn, self.fn + other.fn
        )

    @property
    def f1(self) -> float:
        """SKAB's definition: TP / (TP + (FN + FP) / 2)."""
        denominator = self.tp + (self.fn + self.fp) / 2
        if denominator == 0:
            raise SensorsError("F1 is undefined with no labelled and no predicted anomalies")
        return self.tp / denominator

    @property
    def far(self) -> float:
        """False alarm rate, in percent."""
        if self.fp + self.tn == 0:
            raise SensorsError("FAR is undefined without normal rows")
        return 100 * self.fp / (self.fp + self.tn)

    @property
    def mar(self) -> float:
        """Missed alarm rate, in percent."""
        if self.fn + self.tp == 0:
            raise SensorsError("MAR is undefined without anomalous rows")
        return 100 * self.fn / (self.fn + self.tp)


def pooled(confusions: Sequence[Confusion]) -> Confusion:
    if not confusions:
        raise SensorsError("nothing to pool")
    total = confusions[0]
    for item in confusions[1:]:
        total = total + item
    return total


def bootstrap_interval(
    confusions: Sequence[Confusion],
    metric: Callable[[Confusion], float],
    rng: np.random.Generator,
    samples: int = 2000,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval of a pooled metric, resampling whole experiments.

    Rows within an experiment are not independent, so experiments are the resampling unit.
    """
    if len(confusions) < 2:
        raise SensorsError("a bootstrap over experiments needs at least two experiments")
    if not 0 < level < 1:
        raise SensorsError(f"level must be between 0 and 1, got {level}")
    values = []
    for _ in range(samples):
        picked = rng.integers(0, len(confusions), size=len(confusions))
        try:
            values.append(metric(pooled([confusions[i] for i in picked])))
        except SensorsError:
            continue  # a resample without anomalies has no F1
    if not values:
        raise SensorsError("no resample produced a defined metric")
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)
