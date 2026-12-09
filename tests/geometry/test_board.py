"""The printed sheet, the board's frame, and corners found in a photo."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from geometry_scene import camera, overhead, photo

from edgeml.geometry import board, lens
from edgeml.geometry.contracts import BoardSpec, GeometryError


def test_the_sheet_is_a4_with_whole_pixel_squares_and_a_blank_band() -> None:
    spec, px_per_mm = BoardSpec(), 8.0
    page = board.sheet_image(spec, px_per_mm)
    assert page.shape == (round(297 * px_per_mm), round(210 * px_per_mm))
    x0, y0 = (round(v * px_per_mm) for v in board.board_origin_mm(spec))
    square = round(spec.square_mm * px_per_mm)
    # The board's first square is black and exactly one square wide.
    assert page[y0 + 1, x0 + 1] == 0
    assert page[y0 + 1, x0 + square - 1] == 0
    assert page[y0 + 1, x0 + square + 1] == 255
    band = board.measuring_area(spec)
    rows = slice(y0 + round(band.y0 * px_per_mm) + 1, y0 + round(band.y1 * px_per_mm) - 1)
    assert (page[rows, x0 : x0 + round(spec.width_mm * px_per_mm)] == 255).all()


def test_the_board_is_centred_on_the_sheet_and_the_band_is_its_blank_rows() -> None:
    spec = BoardSpec()
    assert board.board_origin_mm(spec) == pytest.approx((17.5, 11.0))
    band = board.measuring_area(spec)
    assert (band.x0, band.y0, band.x1, band.y1) == (0.0, 75.0, 175.0, 200.0)


def test_a_scale_that_splits_a_square_across_pixels_is_refused() -> None:
    with pytest.raises(GeometryError, match="whole"):
        board.sheet_image(BoardSpec(), 11.811)  # 300 dpi: 295.3 px squares


def test_a_board_larger_than_a4_is_refused() -> None:
    with pytest.raises(GeometryError, match="does not fit on A4"):
        board.board_origin_mm(BoardSpec(squares_y=12))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"squares_x": 2}, "3 x 3"),
        ({"marker_mm": 25.0}, "smaller than squares"),
        ({"blank_rows": (1, 8)}, "two printed rows"),
        ({"blank_rows": (3, 10)}, "two printed rows"),
        ({"blank_rows": (5, 5)}, "two printed rows"),
    ],
)
def test_an_impossible_board_is_refused(changes: dict[str, object], message: str) -> None:
    with pytest.raises(GeometryError, match=message):
        BoardSpec(**changes)  # type: ignore[arg-type]


def test_a_rescaled_board_keeps_its_proportions() -> None:
    spec = BoardSpec().scaled(24.5)
    assert (spec.square_mm, spec.marker_mm) == pytest.approx((24.5, 18.0 * 24.5 / 25))
    with pytest.raises(GeometryError, match="larger than 0"):
        BoardSpec().scaled(0.0)


def test_corners_are_found_where_the_camera_put_them() -> None:
    pose = overhead(tilt_deg=20.0)
    corners = board.find_corners(photo(pose), BoardSpec())
    assert len(corners.ids) == 24  # two rows of six above the band and two below
    assert set(corners.board_mm[:, 1]) == {25.0, 50.0, 225.0, 250.0}
    cam = camera()
    truth = lens.project(corners.board_mm, *pose, cam.matrix, cam.distortion)
    errors = np.linalg.norm(corners.image_px - truth, axis=1)
    assert np.sqrt(np.mean(errors**2)) < 0.12


def test_a_photo_without_the_board_is_refused() -> None:
    with pytest.raises(GeometryError, match="found 0 board corners"):
        board.find_corners(np.full((480, 640), 200, np.uint8), BoardSpec())
    with pytest.raises(GeometryError, match="8-bit grayscale"):
        board.find_corners(np.zeros((48, 64, 3), np.uint8), BoardSpec())


def test_the_refinement_window_stays_inside_the_white_margin() -> None:
    """Refining far-off corners must not drag them onto the markers: compare with OpenCV's own
    corners on a small, distant view."""
    pose = overhead(distance_mm=460.0, tilt_deg=30.0)
    image = photo(pose, blur_px=1.0)
    spec = BoardSpec()
    found, ids, _, _ = cv2.aruco.CharucoDetector(board.opencv_board(spec)).detectBoard(image)
    refined = board.refine_corners(image, found.reshape(-1, 2), ids.reshape(-1), spec)
    obj = board.opencv_board(spec).getChessboardCorners()[ids.reshape(-1)]
    cam = camera()
    truth = lens.project(obj.astype(np.float64), *pose, cam.matrix, cam.distortion)
    before = np.linalg.norm(found.reshape(-1, 2) - truth, axis=1).mean()
    after = np.linalg.norm(refined - truth, axis=1).mean()
    assert after <= before + 0.01
