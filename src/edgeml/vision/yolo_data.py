"""VisDrone as Ultralytics datasets: whole frames, and tiles cut at native resolution.

A tile keeps each object at its original pixel size, which is the point of slice-aided training:
the model then sees at training time what the tiled inference shows it. Ignored regions cannot
be expressed in YOLO labels, so they are left out here and handled by the evaluator.
"""

from __future__ import annotations

import json
import multiprocessing
import shutil
import zlib
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from edgeml.vision.boxes import crop_to_window
from edgeml.vision.config import SliceSettings
from edgeml.vision.contracts import CLASSES, FloatArray, IntArray, VisionError
from edgeml.vision.tiling import windows
from edgeml.vision.visdrone import Sample, Split

JPEG_QUALITY = 95
COMPLETE = "complete.json"


@dataclass(frozen=True)
class DatasetFacts:
    yaml: Path
    images: dict[str, int]
    boxes: dict[str, int]
    background: dict[str, int]


def yolo_lines(boxes: FloatArray, classes: IntArray, width: int, height: int) -> str:
    """`class cx cy w h` per box, normalised to the image size."""
    lines = []
    for (x1, y1, x2, y2), cls in zip(boxes, classes, strict=True):
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        w, h = (x2 - x1) / width, (y2 - y1) / height
        lines.append(f"{int(cls)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
    return "".join(lines)


def _finished(out: Path, settings: dict[str, object]) -> DatasetFacts | None:
    marker = out / COMPLETE
    if not marker.is_file():
        return None
    raw = json.loads(marker.read_text())
    if raw["settings"] != settings:
        return None
    return DatasetFacts(out / "dataset.yaml", raw["images"], raw["boxes"], raw["background"])


def _publish(staging: Path, out: Path, facts: DatasetFacts, settings: dict[str, object]) -> None:
    """Write the yaml and the marker, then swap the finished tree into place."""
    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
    splits = "".join(f"{split}: images/{split}\n" for split in facts.images)
    (staging / "dataset.yaml").write_text(f"path: {out.resolve()}\n{splits}names:\n{names}\n")
    raw = {
        "settings": settings,
        "images": facts.images,
        "boxes": facts.boxes,
        "background": facts.background,
    }
    (staging / COMPLETE).write_text(json.dumps(raw, indent=2) + "\n")
    shutil.rmtree(out, ignore_errors=True)
    staging.rename(out)


def write_full(splits: dict[str, Split], out: Path) -> DatasetFacts:
    """Whole frames: images linked to the originals, labels written beside them."""
    settings: dict[str, object] = {"kind": "full", "splits": sorted(splits)}
    if (done := _finished(out, settings)) is not None:
        return done
    staging = out.with_name(out.name + ".part")
    shutil.rmtree(staging, ignore_errors=True)
    images, boxes, background = {}, {}, {}
    for name, split in splits.items():
        (staging / "images" / name).mkdir(parents=True)
        (staging / "labels" / name).mkdir(parents=True)
        for sample in split.samples:
            t = sample.truth
            (staging / "images" / name / sample.image.name).symlink_to(sample.image.resolve())
            label = yolo_lines(t.boxes, t.classes, t.width, t.height)
            (staging / "labels" / name / f"{t.image_id}.txt").write_text(label)
        images[name] = len(split.samples)
        boxes[name] = sum(len(s.truth.classes) for s in split.samples)
        background[name] = sum(len(s.truth.classes) == 0 for s in split.samples)
    facts = DatasetFacts(out / "dataset.yaml", images, boxes, background)
    _publish(staging, out, facts, settings)
    return facts


def write_slices(
    splits: dict[str, Split],
    out: Path,
    settings: SliceSettings,
    workers: int,
    progress: Callable[[str], None] = lambda _: None,
) -> DatasetFacts:
    """Native-resolution tiles of every image, with the labels that fall inside each."""
    if workers < 1:
        raise VisionError(f"slicing needs at least one worker process, got {workers}")
    recorded: dict[str, object] = {"kind": "slices", "splits": sorted(splits), **asdict(settings)}
    if (done := _finished(out, recorded)) is not None:
        return done
    staging = out.with_name(out.name + ".part")
    shutil.rmtree(staging, ignore_errors=True)
    images, boxes, background = {}, {}, {}
    for name, split in splits.items():
        (staging / "images" / name).mkdir(parents=True)
        (staging / "labels" / name).mkdir(parents=True)
        jobs = [(sample, staging, name, settings) for sample in split.samples]
        if workers == 1:
            counts = [_slice_one(job) for job in jobs]
        else:
            # Spawned, not forked: the parent may already run torch and OpenCV threads, and a fork
            # of a threaded process can deadlock.
            spawn = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=spawn) as pool:
                counts = list(pool.map(_slice_one, jobs, chunksize=16))
        images[name] = sum(c[0] for c in counts)
        boxes[name] = sum(c[1] for c in counts)
        background[name] = sum(c[2] for c in counts)
        progress(f"slices {name}: {images[name]} tiles from {len(split.samples)} images")
    facts = DatasetFacts(out / "dataset.yaml", images, boxes, background)
    _publish(staging, out, facts, recorded)
    return facts


def _slice_one(job: tuple[Sample, Path, str, SliceSettings]) -> tuple[int, int, int]:
    """Cut one image into tiles; returns (tiles written, boxes, background tiles)."""
    sample, root, split, s = job
    image = cv2.imread(str(sample.image), cv2.IMREAD_COLOR)
    t = sample.truth
    if image is None or image.shape[:2] != (t.height, t.width):
        raise VisionError(f"{sample.image}: unreadable, or not {t.width}x{t.height}")
    written = kept_boxes = kept_background = 0
    for x0, y0, x1, y1 in windows(t.width, t.height, s.tile, s.overlap):
        inside, mask = crop_to_window(t.boxes, (x0, y0, x1, y1), s.min_visible)
        stem = f"{t.image_id}_{x0}_{y0}"
        if not mask.any() and not _keep_background(stem, s.keep_background):
            continue
        tile = image[y0:y1, x0:x1]
        if not cv2.imwrite(
            str(root / "images" / split / f"{stem}.jpg"),
            tile,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
        ):
            raise VisionError(f"could not write tile {stem}")
        label = yolo_lines(inside, t.classes[mask], x1 - x0, y1 - y0)
        (root / "labels" / split / f"{stem}.txt").write_text(label)
        written += 1
        kept_boxes += int(mask.sum())
        kept_background += int(not mask.any())
    return written, kept_boxes, kept_background


def _keep_background(stem: str, share: float) -> bool:
    """A deterministic coin per tile name, so a rerun keeps the same background tiles."""
    return bool(np.random.default_rng(zlib.crc32(stem.encode())).random() < share)
