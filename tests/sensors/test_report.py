"""The Markdown report: seeds aggregated, sizes shown, the deployed model marked."""

from __future__ import annotations

from edgeml.sensors.contracts import ResultRow, Stage
from edgeml.sensors.evaluate import Evaluation, ExperimentResult
from edgeml.sensors.metrics import Confusion
from edgeml.sensors.report import int8_table, markdown, models_table


def scores(tp: int) -> dict[str, object]:
    """A real Evaluation summary, so the report reads the keys the evaluation writes."""
    confusion = Confusion(tp=tp, fp=10, tn=90, fn=100 - tp)
    result = ExperimentResult("valve1/0", "valve1", confusion, threshold=1.0)
    evaluation = Evaluation("m", (result,), confusion, (0.78, 0.84), {"valve1": confusion})
    return evaluation.summary()


ROWS = [
    ResultRow("skab_conv_ae (per experiment)", Stage.BASELINE, 0, None, scores(78)),
    ResultRow("student", Stage.STUDENT, 0, 0.70, scores(74), {"parameters": 4088}),
    ResultRow("student", Stage.STUDENT, 1, 0.74, scores(76), {"parameters": 4088}),
    ResultRow(
        "int8 PTQ",
        Stage.INT8,
        None,
        0.73,
        scores(75),
        {
            "flash_bytes": 13384,
            "gzip_bytes": 9001,
            "arena_bytes": 9488,
            "macs": 127680,
            "tflm_vs_litert_reference_differing_windows": 0,
            "tflm_vs_litert_xnnpack_differing_windows": 7,
            "probe_windows": 200,
        },
    ),
]


def test_seeds_are_aggregated_as_mean_and_range() -> None:
    student = next(
        line for line in models_table(ROWS, "int8 PTQ").splitlines() if "| student |" in line
    )
    assert "| 2 | 0.720 (0.700-0.740) | 0.811 (0.804-0.817) | 10.0 (10.0-10.0) |" in student
    assert "4,088 parameters" in student


def test_a_single_run_is_shown_as_is_and_the_baseline_has_no_selection_score() -> None:
    baseline = models_table(ROWS, "int8 PTQ").splitlines()[2]
    assert baseline.startswith("| skab_conv_ae (per experiment) | baseline | 1 | n/a | 0.830 |")
    assert "one model per experiment" in baseline


def test_the_int8_table_shows_sizes_and_backend_differences() -> None:
    line = int8_table(ROWS).splitlines()[2]
    assert line == (
        "| int8 PTQ | 0.811 (0.780-0.840) | 13,384 B | 9,001 B | 9,488 B | 127,680 "
        "| 0 of 200 | 7 of 200 |"
    )


def test_the_report_marks_the_deployed_model_and_has_both_tables() -> None:
    text = markdown(ROWS, "int8 PTQ")
    assert "| int8 PTQ **(deployed)** |" in text
    assert text.count("## ") == 2
