"""Where the vision study keeps its files, and how detections and records are saved.

The study writes into one fixed directory so that a rerun after a power cut picks up its own
results: a stage is finished when its record exists, and a scored run when its detections do.
Detections are saved, not only their metrics, so scoring can be redone without a GPU.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from edgeml.vision.contracts import Detections, VisionError


@dataclass(frozen=True)
class Paths:
    data: Path  # datasets and pretrained weights
    study: Path  # everything this study writes

    @property
    def visdrone_yolo(self) -> Path:
        return self.data / "visdrone-yolo"

    @property
    def weights(self) -> Path:
        return self.data / "weights"

    @property
    def train(self) -> Path:
        return self.study / "train"

    @property
    def variants(self) -> Path:
        return self.study / "variants"

    def stage(self, name: str) -> Path:
        return self.study / "stages" / f"{name}.json"

    def scored(self, split: str, key: str) -> Path:
        return self.study / "detections" / split / f"{key}.npz"


def write_json(path: Path, value: Any) -> None:
    """Write to a temporary file and rename, so a crash never leaves half a record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    partial.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def save_detections(path: Path, detections: Sequence[Detections], meta: dict[str, Any]) -> None:
    counts = np.array([len(d) for d in detections], dtype=np.int64)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.stem + ".part.npz")
    np.savez_compressed(
        partial,
        counts=counts,
        boxes=np.concatenate([d.boxes for d in detections]) if detections else np.zeros((0, 4)),
        scores=np.concatenate([d.scores for d in detections]) if detections else np.zeros(0),
        classes=np.concatenate([d.classes for d in detections]) if detections else np.zeros(0),
        meta=np.array(json.dumps(meta, sort_keys=True, default=str)),
    )
    partial.replace(path)


def load_detections(path: Path) -> tuple[list[Detections], dict[str, Any]]:
    # Each saved[...] decompresses the whole array again: read every one once, then slice it.
    with np.load(path) as saved:
        counts, boxes = saved["counts"], saved["boxes"]
        scores, classes = saved["scores"], saved["classes"]
        meta: dict[str, Any] = json.loads(str(saved["meta"]))
    if int(counts.sum()) != boxes.shape[0]:
        raise VisionError(f"{path}: counts and boxes disagree; the file is damaged")
    ends = np.cumsum(counts)
    starts = ends - counts
    found = [
        Detections.of(boxes[s:e], scores[s:e], classes[s:e])
        for s, e in zip(starts, ends, strict=True)
    ]
    return found, meta
