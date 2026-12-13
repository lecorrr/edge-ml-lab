"""The vision study's records as Markdown tables. No imports beyond the standard library."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from edgeml.vision import quiet

Record = dict[str, Any]


def _table(header: list[str], rows: Iterable[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def _f(value: float | None, digits: int = 1) -> str:
    if value is None or math.isnan(value):
        return "n/a"
    return f"{value:.{digits}f}"


def data_table(data: Record) -> str:
    rows = [
        [
            name,
            f"{s['images']:,}",
            f"{s['objects']:,}",
            f"{100 * s['small_share']:.0f}%",
            f"{s['ignored_regions']:,}",
            f"{data['tiles']['images'].get(name, 0):,}",
        ]
        for name, s in data["splits"].items()
    ]
    header = ["Split", "Images", "Objects", "Small (< 32x32 px)", "Ignored regions", "Tiles"]
    return _table(header, rows)


def training_table(runs: dict[str, Record]) -> str:
    rows = [
        [name, str(r["epochs"]), f"{r['seconds'] / 3600:.2f} h", _f(100 * r["val_map50_95"])]
        for name, r in runs.items()
    ]
    return _table(["Run", "Epochs", "Time", "Ultralytics val mAP50-95 (monitoring)"], rows)


def scored_table(rows: Iterable[Record], marks: dict[str, str] | None = None) -> str:
    marks = marks or {}
    body = []
    for r in rows:
        m, lat = r["metrics"], r["latency"]
        extra = r.get("extra", {})
        mark = f" **({marks[r['key']]})**" if r["key"] in marks else ""
        body.append(
            [
                f"{r['model']}{mark}",
                extra.get("label", r["variant"]),
                extra.get("head", ""),
                r["mode"],
                _f(m["ap"]),
                _f(m["ap50"]),
                _f(m["ap_small"]),
                _f(lat["median_ms"]),
                _f(lat["p99_ms"]),
            ]
        )
    header = ["Model", "Run as", "Head", "Mode", "AP", "AP50", "AP small", "ms / frame", "p99 ms"]
    return _table(header, body)


def crossed_note(rows: Iterable[Record]) -> str:
    """The runs whose model gave boxes with crossed sides, removed before NMS; empty if none did."""
    found = [
        f"`{r['key']}` {r['extra']['crossed_boxes']}"
        for r in rows
        if r.get("extra", {}).get("crossed_boxes", 0)
    ]
    if not found:
        return ""
    return f"\nBoxes with crossed sides, removed before NMS: {', '.join(found)}.\n"


def busy_note(rows: Iterable[Record]) -> str:
    """The runs timed while the CPU was busy (see quiet.py); empty if none were."""
    found = [
        f"`{r['key']}` (busy {_share(m.get('busy_before'))} before, this process"
        f" {_share(m.get('this_process_during'))} of {_share(m.get('busy_during'))} during)"
        for r in rows
        if quiet.busy(m := r.get("extra", {}).get("machine"))
    ]
    if not found:
        return ""
    return f"\nTimed on a busy machine, so slower than the model is: {', '.join(found)}.\n"


def _share(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def sahi_table(sahi: Record) -> str:
    """SAHI's own pipeline against the study's tiler: the same weights on the same val images."""
    rows = sahi["rows"]
    batches = sorted(
        (name for name in rows if name.startswith("sahi-batch")),
        key=lambda name: int(name.removeprefix("sahi-batch")),
    )
    body = [_pipeline_row("the study's tiler, tiles batched", rows["tiler"])]
    for name in batches:
        tiles = int(name.removeprefix("sahi-batch"))
        label = f"SAHI, {tiles} tile{'' if tiles == 1 else 's'} per call"
        body.append(_pipeline_row(label, rows[name]))
    return _table(["Pipeline", "AP", "AP50", "AP small", "ms / frame", "p99 ms"], body)


def _pipeline_row(label: str, row: Record) -> list[str]:
    m, lat = row["metrics"], row["latency"]
    return [
        label,
        _f(m["ap"]),
        _f(m["ap50"]),
        _f(m["ap_small"]),
        _f(lat["median_ms"]),
        _f(lat["p99_ms"]),
    ]


def intervals_table(rows: Iterable[Record], intervals: dict[str, Record]) -> str:
    """The test rows that were resampled, each with its own 95% bootstrap interval."""
    metrics = {r["key"]: r["metrics"] for r in rows}
    body = [
        [
            f"`{key}`",
            _f(metrics[key]["ap"]),
            _span(found["ap"]),
            _f(metrics[key]["ap_small"]),
            _span(found["ap_small"]),
        ]
        for key, found in intervals.items()
    ]
    return _table(["Test-dev row", "AP", "95% interval", "AP small", "95% interval"], body)


def _span(bounds: list[float]) -> str:
    return f"{_f(bounds[0])} to {_f(bounds[1])}"


def differences_table(differences: dict[str, Record]) -> str:
    rows = [
        [name, f"{d['ap_change']:+.2f}", f"{d['interval'][0]:+.2f} to {d['interval'][1]:+.2f}"]
        for name, d in differences.items()
    ]
    return _table(["Comparison (test-dev)", "AP change", "95% interval (paired bootstrap)"], rows)


def markdown(records: dict[str, Record]) -> str:
    """Every finished stage's results, in study order."""
    parts = ["# Vision study report\n"]
    if "data" in records:
        parts += ["## Data\n", data_table(records["data"]["result"])]
    if "train" in records:
        runs = dict(records["train"]["result"]["runs"])
        for extra in ("prune", "qat"):
            if extra in records:
                runs.update(records[extra]["result"]["runs"])
        parts += ["## Training runs\n", training_table(runs)]
    if "modes" in records:
        modes = records["modes"]["result"]
        parts += [
            "## Inference modes and models (val)\n",
            f"Chosen on val: mode `{modes['mode']}`, student `{modes['student']}`, "
            f"{'NMS-free' if modes['end2end'] else 'NMS'} head.\n\n",
            scored_table(modes["rows"]),
            crossed_note(modes["rows"]) + busy_note(modes["rows"]),
        ]
    if "compare" in records:
        compare = records["compare"]["result"]
        marks = {compare["reference"]: "FP32 reference", compare["deployed"]: "deployed"}
        parts += ["## Backends and precisions (val)\n", scored_table(compare["rows"], marks)]
        parts += [crossed_note(compare["rows"]) + busy_note(compare["rows"])]
    if "sahi" in records:
        sahi = records["sahi"]["result"]
        parts += [f"## SAHI against the tiler (val, {sahi['images']} images)\n", sahi_table(sahi)]
    if "test" in records:
        test = records["test"]["result"]
        parts += [
            "## Test-dev, scored once\n",
            scored_table(test["rows"]),
            crossed_note(test["rows"]) + busy_note(test["rows"]),
        ]
        parts += ["\n", intervals_table(test["rows"], test["intervals"])]
        parts += ["\n", differences_table(test["differences"])]
    return "\n".join(parts)
