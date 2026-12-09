"""Types and constants of the vision track. NumPy only.

Boxes are (x1, y1, x2, y2) in the pixels of the image they belong to, as float64. A detector's
boxes come back in the same frame, so truth and detections compare without conversion.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

# VisDrone2019-DET categories 1..10, as indices 0..9. Category 0 ("ignored regions") becomes
# `Truth.ignore`; category 11 ("others") is not scored, as in the official toolkit.
CLASSES: tuple[str, ...] = (
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
)


class VisionError(Exception):
    """Base error of the vision package."""


def _check_boxes(name: str, boxes: FloatArray) -> None:
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise VisionError(f"{name}: boxes must have shape (N, 4), got {boxes.shape}")
    if not np.isfinite(boxes).all():
        raise VisionError(f"{name}: boxes contain NaN or infinity")
    if (boxes[:, 2] < boxes[:, 0]).any() or (boxes[:, 3] < boxes[:, 1]).any():
        raise VisionError(f"{name}: a box has x2 < x1 or y2 < y1")


@dataclass(frozen=True)
class Truth:
    """One image's labelled objects and its ignored regions."""

    image_id: str
    width: int
    height: int
    boxes: FloatArray
    classes: IntArray
    ignore: FloatArray

    def __post_init__(self) -> None:
        if self.width < 1 or self.height < 1:
            raise VisionError(f"{self.image_id}: image size {self.width}x{self.height}")
        _check_boxes(self.image_id, self.boxes)
        _check_boxes(f"{self.image_id} ignored regions", self.ignore)
        if self.classes.shape != (self.boxes.shape[0],):
            raise VisionError(
                f"{self.image_id}: {self.boxes.shape[0]} boxes but {self.classes.shape} classes"
            )
        if ((self.classes < 0) | (self.classes >= len(CLASSES))).any():
            raise VisionError(f"{self.image_id}: class index outside 0..{len(CLASSES) - 1}")


@dataclass(frozen=True)
class Detections:
    """A detector's output for one image, in that image's pixels."""

    boxes: FloatArray
    scores: FloatArray
    classes: IntArray

    def __post_init__(self) -> None:
        _check_boxes("detections", self.boxes)
        count = self.boxes.shape[0]
        if self.scores.shape != (count,) or self.classes.shape != (count,):
            shapes = f"{self.scores.shape} scores, {self.classes.shape} classes"
            raise VisionError(f"detections: {count} boxes but {shapes}")
        if not np.isfinite(self.scores).all() or ((self.scores < 0) | (self.scores > 1)).any():
            raise VisionError("detections: scores must be finite and within 0..1")
        if ((self.classes < 0) | (self.classes >= len(CLASSES))).any():
            raise VisionError(f"detections: class index outside 0..{len(CLASSES) - 1}")

    def __len__(self) -> int:
        return int(self.boxes.shape[0])

    @staticmethod
    def empty() -> Detections:
        return Detections(
            np.zeros((0, 4), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.int64),
        )

    @staticmethod
    def of(boxes: object, scores: object, classes: object) -> Detections:
        """Build from any array-likes, converting to the contract's dtypes."""
        return Detections(
            np.asarray(boxes, dtype=np.float64).reshape(-1, 4),
            np.asarray(scores, dtype=np.float64).reshape(-1),
            np.asarray(classes, dtype=np.int64).reshape(-1),
        )

    def select(self, keep: npt.NDArray[np.bool_] | IntArray) -> Detections:
        return Detections(self.boxes[keep], self.scores[keep], self.classes[keep])
