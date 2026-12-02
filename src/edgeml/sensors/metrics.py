"""SKAB's binary metrics, pooled over experiments, with a bootstrap over experiments.

SKAB sums the confusion matrices of all experiments and reports
F1 = TP / (TP + (FN + FP) / 2), FAR = FP / (FP + TN) and MAR = FN / (FN + TP), in percent.
Rows inside one experiment are not independent, so intervals resample whole experiments.
"""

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
        denominator = self.tp + (self.fn + self.fp) / 2
        if denominator == 0:
            raise SensorsError("F1 is undefined with no labelled and no predicted anomalies")
        return self.tp / denominator

    @property
    def far(self) -> float:
        """False alarm rate, percent of normal rows flagged."""
        if self.fp + self.tn == 0:
            raise SensorsError("FAR is undefined without normal rows")
        return 100 * self.fp / (self.fp + self.tn)

    @property
    def mar(self) -> float:
        """Missing alarm rate, percent of anomalous rows not flagged."""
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
    """Percentile interval of a pooled metric, resampling whole experiments with replacement."""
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
            continue  # a resample with no anomalies at all has no F1; it carries no information
    if not values:
        raise SensorsError("no resample produced a defined metric")
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)
