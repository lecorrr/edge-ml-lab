"""The study's numbers and its Markdown report. NumPy only.

Errors inside one frame share its pose and its calibration, so intervals resample whole frames.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

SLICES = (
    ("distance_mm", "distance, mm"),
    ("tilt_deg", "tilt, degrees"),
    ("blur_px", "blur sigma, px"),
    ("noise", "noise sigma, grey levels"),
)
BUDGET = ("true pose", "true camera", "full")
LENS_TERMS = ("k1", "k2", "p1", "p2", "k3")


def summarise(rows: list[dict[str, Any]], replicates: int, seed: int) -> dict[str, Any]:
    """Per method: counts, absolute error quantiles with frame-bootstrap intervals, signed bias."""
    methods = sorted({r["method"] for r in rows}, key=_method_order)
    rng = np.random.default_rng(seed)
    summary = {}
    for method in methods:
        mine = [r for r in rows if r["method"] == method]
        summary[method] = _errors_summary(mine, rng, replicates)
    return summary


def _method_order(method: str) -> int:
    order = (
        "full",
        "pixel contour",
        "no lens model",
        "no blur correction",
        "true camera",
        "true pose",
    )
    return order.index(method) if method in order else len(order)


def _errors_summary(
    rows: list[dict[str, Any]], rng: np.random.Generator, replicates: int
) -> dict[str, Any]:
    measured = [r for r in rows if "error_mm" in r]
    result: dict[str, Any] = {
        "frames": len({r["frame"] for r in rows}),
        "sizes": len(measured),
        "missed": sum(1 for r in rows if r.get("missed")),
        "failed_frames": len({r["frame"] for r in rows if "failed" in r}),
        "strays": sum(1 for r in rows if "stray" in r),
    }
    if not measured:
        return result
    errors = np.array([r["error_mm"] for r in measured])
    absolute = np.abs(errors)
    relative = absolute / np.array([r["true_mm"] for r in measured])
    by_frame: dict[str, list[float]] = defaultdict(list)
    for r in measured:
        by_frame[r["frame"]].append(abs(r["error_mm"]))
    median_ci, p95_ci = _frame_bootstrap(list(by_frame.values()), rng, replicates)
    result.update(
        {
            "median_abs_mm": float(np.median(absolute)),
            "median_abs_ci_mm": median_ci,
            "p95_abs_mm": float(np.percentile(absolute, 95)),
            "p95_abs_ci_mm": p95_ci,
            "max_abs_mm": float(absolute.max()),
            "mean_signed_mm": float(errors.mean()),
            "median_relative_percent": float(100 * np.median(relative)),
        }
    )
    return result


def _frame_bootstrap(
    frames: list[list[float]], rng: np.random.Generator, replicates: int
) -> tuple[list[float], list[float]]:
    """95% percentile intervals of the median and the 95th percentile, resampling frames."""
    arrays = [np.asarray(f) for f in frames]
    medians, p95s = [], []
    for _ in range(replicates):
        picked = np.concatenate([arrays[i] for i in rng.integers(0, len(arrays), len(arrays))])
        medians.append(np.median(picked))
        p95s.append(np.percentile(picked, 95))
    return _interval(medians), _interval(p95s)


def _interval(values: list[float]) -> list[float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return [float(low), float(high)]


def by_slice(rows: list[dict[str, Any]], method: str) -> dict[str, dict[str, dict[str, float]]]:
    """Absolute error quantiles of one method for each value of each condition."""
    mine = [r for r in rows if r["method"] == method and "error_mm" in r]
    result: dict[str, dict[str, dict[str, float]]] = {}
    for key, _ in SLICES:
        groups: dict[str, list[float]] = defaultdict(list)
        for r in mine:
            groups[f"{r[key]:g}"].append(abs(r["error_mm"]))
        result[key] = {
            value: {
                "n": len(e),
                "median_abs_mm": float(np.median(e)),
                "p95_abs_mm": float(np.percentile(e, 95)),
            }
            for value, e in sorted(groups.items(), key=lambda item: float(item[0]))
        }
    return result


def by_size(
    rows: list[dict[str, Any]], method: str, shapes: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Signed error of one method for each true size: the biases an average hides."""
    mine = [r for r in rows if r["method"] == method and "error_mm" in r]
    result = []
    for (shape, size), group in sorted(_group(mine, ("shape", "size")).items()):
        errors = np.array([r["error_mm"] for r in group])
        kind = shapes[shape]["kind"]
        label = (
            f"circle, diameter {group[0]['true_mm']:g} mm"
            if kind == "circle"
            else f"rectangle {_dims(shapes[shape])}, {'long' if size == 0 else 'short'} side"
        )
        result.append(
            {
                "size": label,
                "true_mm": group[0]["true_mm"],
                "n": len(errors),
                "mean_signed_mm": float(errors.mean()),
                "sd_mm": float(errors.std(ddof=1)) if len(errors) > 1 else 0.0,
            }
        )
    return result


def _group(
    rows: list[dict[str, Any]], keys: tuple[str, ...]
) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return groups


def _dims(shape: dict[str, Any]) -> str:
    return " x ".join(f"{s:g}" for s in sorted(shape["size_mm"], reverse=True)) + " mm"


def camera_table(record: dict[str, Any]) -> list[tuple[str, float, float]]:
    """(parameter, true, calibrated) for the intrinsics and the lens terms."""
    true, calibrated = record["camera"]["true"], record["camera"]["calibrated"]
    rows = []
    for name, (i, j) in (("fx", (0, 0)), ("fy", (1, 1)), ("cx", (0, 2)), ("cy", (1, 2))):
        rows.append((name, true["matrix"][i][j], calibrated["matrix"][i][j]))
    for index, name in enumerate(LENS_TERMS):
        rows.append((name, true["distortion"][index], calibrated["distortion"][index]))
    return rows


def markdown(record: dict[str, Any], summary: dict[str, Any]) -> str:
    rows = record["rows"]
    lines = ["# Geometry study", ""]
    lines += _method_table(summary)
    lines += [
        "",
        "## Error budget",
        "",
        "Each line adds one source of error to the one above it.",
        "",
    ]
    lines += _method_table({m: summary[m] for m in BUDGET if m in summary})
    lines += ["", "## Full method by condition", ""]
    for key, title in SLICES:
        values = by_slice(rows, "full")[key]
        lines += [
            f"| {title} | sizes | median abs error, mm | 95th percentile, mm |",
            "|---|---:|---:|---:|",
        ]
        lines += [
            f"| {v} | {s['n']} | {s['median_abs_mm']:.3f} | {s['p95_abs_mm']:.3f} |"
            for v, s in values.items()
        ]
        lines.append("")
    lines += [
        "## Full method by size",
        "",
        "| size | n | mean signed error, mm | SD, mm |",
        "|---|---:|---:|---:|",
    ]
    lines += [
        f"| {s['size']} | {s['n']} | {s['mean_signed_mm']:+.3f} | {s['sd_mm']:.3f} |"
        for s in by_size(rows, "full", record["shapes"])
    ]
    calibration = record["calibration"]
    lines += [
        "",
        "## Calibration",
        "",
        f"{calibration['used']} of {calibration['views']} views used, "
        f"{len(calibration['skipped'])} without enough of the board, "
        f"{len(calibration['dropped'])} dropped as outliers; reprojection RMS "
        f"{record['camera']['calibrated']['rms_px']:.3f} px.",
        "",
        "| parameter | true | calibrated | difference |",
        "|---|---:|---:|---:|",
    ]
    lines += [
        f"| {name} | {t:.5g} | {c:.5g} | {c - t:+.3g} |" for name, t, c in camera_table(record)
    ]
    return "\n".join(lines) + "\n"


def _method_table(summary: dict[str, Any]) -> list[str]:
    lines = [
        "| method | sizes | missed | median abs error, mm (95% CI) | 95th percentile, mm (95% CI) "
        "| worst, mm | mean signed, mm |",
        "|---|---:|---:|---|---|---:|---:|",
    ]
    for method, s in summary.items():
        if "median_abs_mm" not in s:
            lines.append(f"| {method} | 0 | {s['missed']} | | | | |")
            continue
        median, p95 = s["median_abs_ci_mm"], s["p95_abs_ci_mm"]
        lines.append(
            f"| {method} | {s['sizes']} | {s['missed']} | {s['median_abs_mm']:.3f} "
            f"({median[0]:.3f}-{median[1]:.3f}) | {s['p95_abs_mm']:.3f} "
            f"({p95[0]:.3f}-{p95[1]:.3f}) "
            f"| {s['max_abs_mm']:.3f} | {s['mean_signed_mm']:+.3f} |"
        )
    return lines


def describe(found: dict[str, Any]) -> str:
    """One measured object as a line of text, from `dataclasses.asdict(Measured)`."""
    x, y = found["centre_mm"]
    if found["kind"] == "circle":
        size = f"circle, diameter {found['size_mm'][0]:.3f} mm"
        correction = found["extra"].get("blur_correction_mm")
        if correction is not None:
            size += f" (blur correction {correction:+.3f} mm)"
    else:
        long_side, short_side = found["size_mm"]
        size = f"rectangle {long_side:.3f} x {short_side:.3f} mm"
    return f"{size} at ({x:.1f}, {y:.1f}) mm, edge residual {found['residual_mm']:.3f} mm"
