"""Choosing between models. Only synthetic episodes decide; SKAB's labels never pick a model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from edgeml.sensors.contracts import ResultRow, SensorsError


def best_by_mean(scores: Mapping[str, Sequence[float]]) -> str:
    """The name whose scores (one per seed) have the highest mean."""
    if not scores or any(len(values) == 0 for values in scores.values()):
        raise SensorsError("every candidate needs at least one score")
    return max(scores, key=lambda name: float(np.mean(scores[name])))


def deployment_choice(
    candidates: Sequence[ResultRow], float_f1: float, tolerance: float
) -> ResultRow:
    """The variant needing the least RAM among those within `tolerance` of the float model.

    RAM (the tensor arena) is what a microcontroller runs out of first; flash is plentiful. Ties
    go to the better synthetic F1. With nothing within tolerance, the best synthetic F1 wins.
    """
    if not candidates:
        raise SensorsError("no int8 candidates to choose from")

    def f1(row: ResultRow) -> float:
        if row.selection_f1 is None:
            raise SensorsError(f"{row.name} has no selection score")
        return row.selection_f1

    good = [row for row in candidates if f1(row) >= float_f1 - tolerance]
    if not good:
        return max(candidates, key=f1)
    return min(good, key=lambda row: (int(row.extra["arena_bytes"]), -f1(row)))
