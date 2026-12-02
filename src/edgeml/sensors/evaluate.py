"""Scores any Reconstructor on SKAB's protocol, experiment by experiment.

Per experiment: fit the standardiser and the alarm threshold on the first 400 rows, score the
rest. A model retrained per experiment (SKAB's baselines) and one model shared by all of them
(ours, as a device would ship it) go through the same function.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from edgeml.sensors.contracts import WINDOW, Experiment, Reconstructor, SensorsError
from edgeml.sensors.metrics import Confusion, bootstrap_interval, pooled
from edgeml.sensors.preprocess import Standardizer, windows
from edgeml.sensors.scoring import residuals, upper_control_limit, window_rule


@dataclass(frozen=True)
class ExperimentResult:
    name: str
    group: str
    confusion: Confusion
    threshold: float


@dataclass(frozen=True)
class Evaluation:
    model: str
    results: tuple[ExperimentResult, ...]
    pooled: Confusion
    f1_interval: tuple[float, float]
    by_group: dict[str, Confusion] = field(default_factory=dict)

    def summary(self) -> dict[str, object]:
        return {
            "model": self.model,
            "experiments": len(self.results),
            "f1": round(self.pooled.f1, 4),
            "f1_interval_95": [round(v, 4) for v in self.f1_interval],
            "far_percent": round(self.pooled.far, 2),
            "mar_percent": round(self.pooled.mar, 2),
            "by_group": {
                group: {"f1": round(c.f1, 4), "far": round(c.far, 2), "mar": round(c.mar, 2)}
                for group, c in sorted(self.by_group.items())
            },
        }


@dataclass(frozen=True)
class StreamScores:
    """What a device computes on one recording: its threshold, then per scored window the
    residual and whether it alarms. The firmware's replay check compares against these."""

    threshold: float
    residuals: npt.NDArray[np.float64]
    alarms: npt.NDArray[np.bool_]


def score_stream(
    reconstructor: Reconstructor, experiment: Experiment, window: int = WINDOW
) -> StreamScores:
    standardizer = Standardizer.fit(experiment.calibration)
    calibration = windows(standardizer.apply(experiment.calibration), window)
    threshold = upper_control_limit(residuals(calibration, reconstructor.reconstruct(calibration)))
    scored = windows(standardizer.apply(experiment.scored), window)
    scored_residuals = residuals(scored, reconstructor.reconstruct(scored))
    return StreamScores(threshold, scored_residuals, scored_residuals > threshold)


def score_experiment(
    reconstructor: Reconstructor, experiment: Experiment, window: int = WINDOW
) -> ExperimentResult:
    scores = score_stream(reconstructor, experiment, window)
    prediction = window_rule(scores.alarms, window, experiment.scored.shape[0])
    return ExperimentResult(
        name=experiment.name,
        group=experiment.group,
        confusion=Confusion.from_labels(experiment.scored_labels, prediction),
        threshold=scores.threshold,
    )


def evaluate(
    experiments: Sequence[Experiment],
    reconstructor_for: Callable[[Experiment], Reconstructor],
    rng: np.random.Generator,
    window: int = WINDOW,
) -> Evaluation:
    """`reconstructor_for` returns the same model for every experiment, or trains one per call."""
    if not experiments:
        raise SensorsError("no experiments to evaluate")
    results = []
    name = ""
    for experiment in experiments:
        reconstructor = reconstructor_for(experiment)
        name = reconstructor.name
        results.append(score_experiment(reconstructor, experiment, window))
    groups: dict[str, list[Confusion]] = {}
    for result in results:
        groups.setdefault(result.group, []).append(result.confusion)
    confusions = [r.confusion for r in results]
    return Evaluation(
        model=name,
        results=tuple(results),
        pooled=pooled(confusions),
        f1_interval=bootstrap_interval(confusions, lambda c: c.f1, rng),
        by_group={group: pooled(items) for group, items in groups.items()},
    )
