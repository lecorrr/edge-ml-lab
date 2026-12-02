"""The rules that pick models: synthetic scores only, RAM first for deployment."""

from __future__ import annotations

import pytest

from edgeml.sensors.contracts import ResultRow, SensorsError, Stage
from edgeml.sensors.selection import best_by_mean, deployment_choice


def int8(name: str, selection_f1: float | None, arena_bytes: int) -> ResultRow:
    return ResultRow(name, Stage.INT8, None, selection_f1, {}, {"arena_bytes": arena_bytes})


def test_best_by_mean_compares_means_over_seeds() -> None:
    scores = {"steady": [0.70, 0.71, 0.72], "one lucky seed": [0.90, 0.50, 0.55]}
    assert best_by_mean(scores) == "steady"


@pytest.mark.parametrize("scores", [{}, {"a": [0.5], "b": []}])
def test_best_by_mean_needs_a_score_for_every_candidate(scores: dict[str, list[float]]) -> None:
    with pytest.raises(SensorsError, match="at least one score"):
        best_by_mean(scores)


def test_the_smallest_arena_within_tolerance_ships() -> None:
    rows = [int8("full", 0.80, 9488), int8("narrow", 0.79, 5000), int8("tiny", 0.70, 2000)]
    assert deployment_choice(rows, float_f1=0.80, tolerance=0.02).name == "narrow"


def test_equal_arenas_go_to_the_better_score() -> None:
    rows = [int8("ptq", 0.78, 9488), int8("qat", 0.80, 9488)]
    assert deployment_choice(rows, float_f1=0.80, tolerance=0.02).name == "qat"


def test_with_nothing_within_tolerance_the_best_score_ships() -> None:
    rows = [int8("a", 0.60, 9488), int8("b", 0.65, 5000)]
    assert deployment_choice(rows, float_f1=0.80, tolerance=0.02).name == "b"


def test_deployment_needs_scored_candidates() -> None:
    with pytest.raises(SensorsError, match="no int8 candidates"):
        deployment_choice([], float_f1=0.8, tolerance=0.02)
    with pytest.raises(SensorsError, match="unscored has no selection score"):
        deployment_choice([int8("unscored", None, 1000)], float_f1=0.8, tolerance=0.02)
