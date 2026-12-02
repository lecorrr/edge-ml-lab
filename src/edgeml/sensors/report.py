"""The study's results as Markdown: seeds aggregated, selection and test kept apart."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from edgeml.sensors.contracts import ResultRow, Stage


def _spread(values: Sequence[float], digits: int) -> str:
    """One value as is; several as mean (min-max), since seeds are few."""
    if not values:
        return "n/a"
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{np.mean(values):.{digits}f} ({min(values):.{digits}f}-{max(values):.{digits}f})"


def _grouped(rows: Sequence[ResultRow]) -> dict[tuple[Stage, str], list[ResultRow]]:
    groups: dict[tuple[Stage, str], list[ResultRow]] = {}
    for row in rows:
        groups.setdefault((row.stage, row.name), []).append(row)
    return groups


def models_table(rows: Sequence[ResultRow], deployed: str) -> str:
    lines = [
        "| Model | Stage | Runs | Synthetic F1 (selection) | SKAB F1 | FAR % | MAR % | Size |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for (stage, name), items in _grouped(rows).items():
        selection = [r.selection_f1 for r in items if r.selection_f1 is not None]
        marker = " **(deployed)**" if name == deployed else ""
        lines.append(
            f"| {name}{marker} | {stage} | {len(items)} | {_spread(selection, 3)} | "
            f"{_spread([float(r.test['f1']) for r in items], 3)} | "
            f"{_spread([float(r.test['far_percent']) for r in items], 1)} | "
            f"{_spread([float(r.test['mar_percent']) for r in items], 1)} | "
            f"{_size(items[0].extra)} |"
        )
    return "\n".join(lines) + "\n"


def int8_table(rows: Sequence[ResultRow]) -> str:
    lines = [
        "| Variant | SKAB F1 (95% CI) | Flash | Gzip | Arena | MACs "
        "| Differs from LiteRT ref | Differs from XNNPACK |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        if row.stage != Stage.INT8:
            continue
        low, high = row.test["f1_interval_95"]
        e = row.extra
        probes = e["probe_windows"]
        lines.append(
            f"| {row.name} | {float(row.test['f1']):.3f} ({low:.3f}-{high:.3f}) | "
            f"{e['flash_bytes']:,} B | {e['gzip_bytes']:,} B | {e['arena_bytes']:,} B | "
            f"{e['macs']:,} | {e['tflm_vs_litert_reference_differing_windows']} of {probes} | "
            f"{e['tflm_vs_litert_xnnpack_differing_windows']} of {probes} |"
        )
    return "\n".join(lines) + "\n"


def markdown(rows: Sequence[ResultRow], deployed: str) -> str:
    return (
        "## Models\n\n"
        + models_table(rows, deployed)
        + "\n## int8 variants of the chosen student, run by TFLite Micro\n\n"
        + int8_table(rows)
    )


def _size(extra: dict[str, Any]) -> str:
    if "arena_bytes" in extra:
        return f"{extra['flash_bytes'] / 1024:.1f} KiB, arena {extra['arena_bytes'] / 1024:.1f} KiB"
    if "parameters" in extra:
        return f"{extra['parameters']:,} parameters"
    return "one model per experiment"
