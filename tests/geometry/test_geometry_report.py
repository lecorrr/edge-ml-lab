"""The study's numbers: counts, intervals over frames, slices, biases, and the Markdown."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from edgeml.geometry import report

CONDITION = {"distance_mm": 340.0, "tilt_deg": 0.0, "blur_px": 0.6, "noise": 2.0}


def size_row(method: str, frame: str, shape: int, error: float, **changes: Any) -> dict[str, Any]:
    true = 25.0
    return {
        "method": method,
        "frame": frame,
        **CONDITION,
        **changes,
        "shape": shape,
        "kind": "circle",
        "size": 0,
        "true_mm": true,
        "measured_mm": true + error,
        "error_mm": error,
        "residual_mm": 0.01,
    }


def rows() -> list[dict[str, Any]]:
    out = []
    for frame in range(10):
        tilt = 0.0 if frame < 5 else 30.0
        for shape, error in enumerate((0.01 * frame, -0.02)):
            out.append(size_row("full", str(frame), shape, error, tilt_deg=tilt))
            out.append(size_row("true pose", str(frame), shape, error / 2, tilt_deg=tilt))
    out.append({"method": "full", "frame": "10", **CONDITION, "shape": 0, "missed": True})
    out.append({"method": "full", "frame": "11", **CONDITION, "shape": 0, "failed": "no board"})
    out.append({"method": "full", "frame": "11", **CONDITION, "shape": 1, "failed": "no board"})
    out.append({"method": "full", "frame": "3", **CONDITION, "stray": "circle"})
    return out


def test_counts_and_quantiles_follow_the_rows() -> None:
    summary = report.summarise(rows(), replicates=200, seed=0)
    assert list(summary) == ["full", "true pose"]
    full = summary["full"]
    assert (full["frames"], full["sizes"], full["missed"]) == (12, 20, 1)
    assert (full["failed_frames"], full["strays"]) == (1, 1)
    errors = np.abs([0.01 * f for f in range(10)] + [-0.02] * 10)
    assert full["median_abs_mm"] == pytest.approx(np.median(errors))
    assert full["p95_abs_mm"] == pytest.approx(np.percentile(errors, 95))
    assert full["max_abs_mm"] == pytest.approx(0.09)
    low, high = full["median_abs_ci_mm"]
    assert low <= full["median_abs_mm"] <= high


def test_a_method_with_nothing_measured_has_counts_only() -> None:
    only_failures = [r for r in rows() if "failed" in r]
    summary = report.summarise(only_failures, replicates=10, seed=0)
    assert "median_abs_mm" not in summary["full"]
    assert "| full | 0 | 0 | | | | |" in report.markdown(record_of(only_failures), summary)


def test_slices_and_sizes_split_one_method() -> None:
    sliced = report.by_slice(rows(), "full")
    assert list(sliced["tilt_deg"]) == ["0", "30"]
    assert sliced["tilt_deg"]["0"]["n"] == 10
    shapes = [{"kind": "circle", "size_mm": [25.0]}, {"kind": "rectangle", "size_mm": [40, 25]}]
    sizes = report.by_size(rows(), "full", shapes)
    assert sizes[0]["size"] == "circle, diameter 25 mm"
    assert sizes[0]["mean_signed_mm"] == pytest.approx(0.045)
    assert sizes[1]["size"] == "rectangle 40 x 25 mm, long side"


def record_of(measured_rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rows": measured_rows,
        "shapes": [{"kind": "circle", "size_mm": [25.0]}, {"kind": "circle", "size_mm": [12.0]}],
        "calibration": {"views": 20, "used": 19, "skipped": [], "dropped": [4]},
        "camera": {
            "true": {"matrix": [[880, 0, 512], [0, 880, 384], [0, 0, 1]], "distortion": [0] * 5},
            "calibrated": {
                "matrix": [[881, 0, 511], [0, 879, 385], [0, 0, 1]],
                "distortion": [0.01, 0, 0, 0, 0],
                "rms_px": 0.04,
            },
        },
    }


def test_the_markdown_carries_every_section() -> None:
    record = record_of(rows())
    text = report.markdown(record, report.summarise(record["rows"], 50, 0))
    headings = (
        "# Geometry study",
        "## Error budget",
        "## Full method by condition",
        "## Full method by size",
        "## Calibration",
    )
    for heading in headings:
        assert heading in text
    assert "19 of 20 views used, 0 without enough of the board, 1 dropped" in text
    assert "| fx | 880 | 881 | +1 |" in text


def test_a_measured_object_reads_as_one_line() -> None:
    circle = {
        "kind": "circle",
        "size_mm": [24.987],
        "centre_mm": [135.0, 100.0],
        "residual_mm": 0.004,
        "extra": {"blur_correction_mm": 0.012},
    }
    assert report.describe(circle) == (
        "circle, diameter 24.987 mm (blur correction +0.012 mm) at (135.0, 100.0) mm, "
        "edge residual 0.004 mm"
    )
    card = {
        "kind": "rectangle",
        "size_mm": [85.61, 53.97],
        "centre_mm": [54.0, 115.0],
        "residual_mm": 0.01,
        "extra": {},
    }
    assert report.describe(card).startswith("rectangle 85.610 x 53.970 mm at (54.0, 115.0) mm")
