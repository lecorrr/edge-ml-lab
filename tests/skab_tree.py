"""A small stand-in for SKAB's tree: same file format, a few hundred rows per file."""

from __future__ import annotations

import hashlib
from pathlib import Path

from edgeml.sensors import skab
from edgeml.sensors.contracts import SKAB_CHANNELS

HEADER = ";".join(["datetime", *SKAB_CHANNELS])


def csv_text(rows: int, labelled: bool, anomaly_from: int = 10**9) -> str:
    header = HEADER + (";anomaly;changepoint" if labelled else "")
    lines = [header]
    for i in range(rows):
        values = ";".join(f"{0.01 * i + c:.3f}" for c in range(len(SKAB_CHANNELS)))
        labels = f";{1.0 if i >= anomaly_from else 0.0};0.0" if labelled else ""
        lines.append(f"2020-03-09 10:{i // 60 % 60:02d}:{i % 60:02d};{values}{labels}")
    return "\n".join(lines) + "\n"


def make_clone(root: Path, normal_rows: int = 900) -> skab.Manifest:
    files = {
        "data/valve1/0.csv": csv_text(700, True, 600),
        "data/valve1/10.csv": csv_text(650, True, 500),
        "data/valve1/2.csv": csv_text(700, True, 550),
        skab.NORMAL_FILE: csv_text(normal_rows, False),
    }
    hashes = {}
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
        hashes[name] = hashlib.sha256(text.encode()).hexdigest()
    return skab.Manifest(commit="abc1234def", files=hashes)
