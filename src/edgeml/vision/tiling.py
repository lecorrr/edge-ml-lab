"""Tile grids for slicing high-resolution frames. NumPy only.

`windows` reproduces SAHI's `get_slice_bboxes`, so a tile here and a slice in SAHI cover the
same pixels; a test holds the two together.
"""

from __future__ import annotations

import numpy as np

from edgeml.vision.contracts import Detections, IntArray, VisionError


def windows(width: int, height: int, tile: int, overlap: float) -> IntArray:
    """(K, 4) tiles as (x0, y0, x1, y1), row by row, covering the whole image.

    Neighbours share `int(overlap * tile)` pixels; the last tile of a row or column is moved back
    to end at the image border, and an image smaller than `tile` gets one tile of its own size.
    """
    if width < 1 or height < 1:
        raise VisionError(f"image size {width}x{height}")
    if tile < 1:
        raise VisionError(f"tile size must be positive, got {tile}")
    if not 0 <= overlap < 1:
        raise VisionError(f"overlap must be in [0, 1), got {overlap}")
    shared = int(overlap * tile)
    result: list[tuple[int, int, int, int]] = []
    y_min = y_max = 0
    while y_max < height:
        x_min = x_max = 0
        y_max = y_min + tile
        while x_max < width:
            x_max = x_min + tile
            if y_max > height or x_max > width:
                right, bottom = min(width, x_max), min(height, y_max)
                result.append((max(0, right - tile), max(0, bottom - tile), right, bottom))
            else:
                result.append((x_min, y_min, x_max, y_max))
            x_min = x_max - shared
        y_min = y_max - shared
    return np.array(result, dtype=np.int64)


def to_image(detections: Detections, window: IntArray) -> Detections:
    """Detections made on a tile, moved into the full image's pixels."""
    x0, y0 = float(window[0]), float(window[1])
    shift = np.array([x0, y0, x0, y0], dtype=np.float64)
    return Detections(detections.boxes + shift, detections.scores, detections.classes)
