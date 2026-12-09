"""Box geometry: areas, IoU, VisDrone's ignored-region rule and cropping to a tile. NumPy only."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from edgeml.vision.contracts import FloatArray, IntArray

BoolArray = npt.NDArray[np.bool_]

# VisDrone's toolkit drops a box when at least half of it lies in ignored regions.
IGNORED_SHARE = 0.5


def areas(boxes: FloatArray) -> FloatArray:
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])


def iou(a: FloatArray, b: FloatArray) -> FloatArray:
    """(N, M) intersection over union, continuous coordinates as in pycocotools (no +1)."""
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)
    left = np.maximum(a[:, None, 0], b[None, :, 0])
    top = np.maximum(a[:, None, 1], b[None, :, 1])
    right = np.minimum(a[:, None, 2], b[None, :, 2])
    bottom = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(right - left, 0, None) * np.clip(bottom - top, 0, None)
    union = areas(a)[:, None] + areas(b)[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        result: FloatArray = np.where(union > 0, inter / union, 0.0)
    return result


def _matlab_round(values: FloatArray) -> IntArray:
    """MATLAB's round (half away from zero) for the non-negative values the toolkit sees."""
    return np.floor(np.asarray(values, dtype=np.float64) + 0.5).astype(np.int64)


def ignored_region_sums(ignore: FloatArray, width: int, height: int) -> IntArray:
    """Summed-area table of the ignored-region mask, padded with a zero row and column.

    A transcription of the toolkit's `dropObjectsInIgr.m` (1-based MATLAB) into 0-based indices:
    a region (x, y, w, h), each clamped to at least 1, covers rows y..min(H, y+h) and columns
    x..min(W, x+w) inclusive.
    """
    mask = np.zeros((height, width), dtype=np.int64)
    xywh = np.column_stack([ignore[:, :2], ignore[:, 2:] - ignore[:, :2]])
    for x, y, w, h in np.maximum(1, xywh.astype(np.int64)):
        mask[y - 1 : min(height, y + h), x - 1 : min(width, x + w)] = 1
    sums = np.zeros((height + 1, width + 1), dtype=np.int64)
    sums[1:, 1:] = mask.cumsum(axis=0).cumsum(axis=1)
    return sums


def mostly_ignored(boxes: FloatArray, sums: IntArray) -> BoolArray:
    """True for boxes with at least half their area in ignored regions, as the toolkit decides.

    `sums` comes from `ignored_region_sums`. The toolkit rounds the box, clamps its corner into
    the image and reads its integral image at (y, x) and (min(H, y+h), min(W, x+w)).
    """
    if boxes.shape[0] == 0:
        return np.zeros(0, dtype=np.bool_)
    height, width = sums.shape[0] - 1, sums.shape[1] - 1
    xywh = np.column_stack([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]])
    x, y, w, h = np.maximum(1, _matlab_round(xywh)).T
    x = np.clip(x, 1, width)
    y = np.clip(y, 1, height)
    x2 = np.minimum(width, x + w)
    y2 = np.clip(y + h, 1, height)
    covered = sums[y, x] + sums[y2, x2] - sums[y, x2] - sums[y2, x]
    result: BoolArray = covered / (w * h) >= IGNORED_SHARE
    return result


def crop_to_window(
    boxes: FloatArray, window: tuple[int, int, int, int], min_visible: float
) -> tuple[FloatArray, BoolArray]:
    """Boxes clipped to `window` and shifted into its frame, keeping those still mostly visible.

    Returns the kept boxes and the mask of which input boxes they are. A box is kept when its
    clipped area is at least `min_visible` of its full area, so a tile never teaches the model
    a sliver of an object as the whole object.
    """
    x0, y0, x1, y1 = window
    clipped = boxes.copy()
    clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], x0, x1)
    clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], y0, y1)
    full = areas(boxes)
    with np.errstate(divide="ignore", invalid="ignore"):
        visible = np.where(full > 0, areas(clipped) / full, 0.0)
    keep: BoolArray = (visible >= min_visible) & (areas(clipped) > 0)
    shifted = clipped[keep] - np.array([x0, y0, x0, y0], dtype=np.float64)
    return shifted, keep
