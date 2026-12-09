"""Tile grids against SAHI's own slicing, and box cropping for training tiles."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from sahi.slicing import get_slice_bboxes

from edgeml.vision.boxes import crop_to_window, iou
from edgeml.vision.contracts import Detections, VisionError
from edgeml.vision.tiling import to_image, windows


@given(
    width=st.integers(1, 3000),
    height=st.integers(1, 2000),
    tile=st.sampled_from([320, 512, 640, 1024]),
    overlap=st.sampled_from([0.0, 0.1, 0.2, 0.25, 0.5]),
)
def test_windows_equal_sahis_slices(width: int, height: int, tile: int, overlap: float) -> None:
    theirs = get_slice_bboxes(
        image_height=height,
        image_width=width,
        slice_height=tile,
        slice_width=tile,
        overlap_height_ratio=overlap,
        overlap_width_ratio=overlap,
    )
    np.testing.assert_array_equal(windows(width, height, tile, overlap), np.array(theirs))


@given(width=st.integers(1, 3000), height=st.integers(1, 2000))
def test_windows_cover_every_pixel_and_stay_inside(width: int, height: int) -> None:
    grid = windows(width, height, 640, 0.2)
    covered = np.zeros((height, width), dtype=bool)
    for x0, y0, x1, y1 in grid:
        assert 0 <= x0 < x1 <= width
        assert 0 <= y0 < y1 <= height
        covered[y0:y1, x0:x1] = True
    assert covered.all()


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ((0, 10, 640, 0.2), "image size"),
        ((10, 10, 0, 0.2), "tile size"),
        ((10, 10, 64, 1.0), "overlap"),
    ],
)
def test_degenerate_grids_are_refused(args: tuple[int, int, int, float], message: str) -> None:
    with pytest.raises(VisionError, match=message):
        windows(*args)


def test_tile_detections_move_into_the_image_frame() -> None:
    on_tile = Detections.of([[10.0, 20, 30, 40]], [0.5], [3])
    moved = to_image(on_tile, np.array([512, 256, 1152, 896]))
    np.testing.assert_array_equal(moved.boxes, [[522.0, 276, 542, 296]])


def test_cropping_keeps_mostly_visible_boxes_in_the_tile_frame() -> None:
    boxes = np.array([[100.0, 100, 120, 120], [630, 100, 650, 120], [636, 100, 656, 120]])
    kept, mask = crop_to_window(boxes, (0, 0, 640, 640), min_visible=0.5)
    np.testing.assert_array_equal(mask, [True, True, False])  # 50% and 20% visible
    np.testing.assert_array_equal(kept, [[100.0, 100, 120, 120], [630, 100, 640, 120]])
    shifted, _ = crop_to_window(boxes[:1], (64, 32, 704, 672), min_visible=0.5)
    np.testing.assert_array_equal(shifted, [[36.0, 68, 56, 88]])


def test_iou_of_known_boxes() -> None:
    a = np.array([[0.0, 0, 10, 10]])
    b = np.array([[0.0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30], [0, 0, 0, 0]])
    np.testing.assert_allclose(iou(a, b), [[1.0, 50 / 150, 0.0, 0.0]])
    assert iou(a, np.zeros((0, 4))).shape == (1, 0)
