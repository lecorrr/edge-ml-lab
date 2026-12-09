"""The measuring sheet: an A4 page with a ChArUco board whose middle rows are left blank.

Objects lie in the blank band; the board's corners above and below it give the plane. The same
function draws the sheet for printing and for the synthetic photographs, so the two cannot drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from edgeml.geometry.contracts import Area, BoardSpec, FloatArray, GeometryError

A4_MM = (210.0, 297.0)
MIN_MARGIN_MM = 5.0  # most printers cannot print closer to the edge
MIN_CORNERS = 6  # fewer and a pose is not trustworthy
TEXT_MM = 1.9  # height of the label in the top margin


def opencv_board(spec: BoardSpec) -> Any:
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec.dictionary))
    return cv2.aruco.CharucoBoard(
        (spec.squares_x, spec.squares_y), spec.square_mm, spec.marker_mm, dictionary
    )


def board_origin_mm(spec: BoardSpec) -> tuple[float, float]:
    """Where the board's top-left corner sits on the sheet: the board is centred on A4."""
    x, y = (A4_MM[0] - spec.width_mm) / 2, (A4_MM[1] - spec.height_mm) / 2
    if min(x, y) < MIN_MARGIN_MM:
        raise GeometryError(f"a {spec.width_mm} x {spec.height_mm} mm board does not fit on A4")
    return x, y


def measuring_area(spec: BoardSpec) -> Area:
    """The blank band, in board millimetres."""
    first, end = spec.blank_rows
    return Area(0.0, first * spec.square_mm, spec.width_mm, end * spec.square_mm)


def label(spec: BoardSpec) -> str:
    return (
        f"ChArUco {spec.squares_x}x{spec.squares_y}, {spec.square_mm:g} mm squares, "
        f"{spec.dictionary.removeprefix('DICT_')}. Print at 100%: the board is "
        f"{spec.width_mm:g} mm wide"
    )


def sheet_image(spec: BoardSpec, px_per_mm: float) -> np.ndarray:
    """The A4 sheet as an 8-bit grayscale image, `px_per_mm` pixels to the millimetre.

    A square must be a whole number of pixels, or the printed squares come out unequal.
    """
    square_px = spec.square_mm * px_per_mm
    if abs(square_px - round(square_px)) > 1e-9:
        raise GeometryError(
            f"{px_per_mm} px/mm makes a {spec.square_mm} mm square {square_px:g} px; choose a "
            "scale that makes it whole"
        )
    origin = board_origin_mm(spec)
    width, height = (round(side * px_per_mm) for side in A4_MM)
    page = np.full((height, width), 255, dtype=np.uint8)
    size = (round(spec.width_mm * px_per_mm), round(spec.height_mm * px_per_mm))
    board = opencv_board(spec).generateImage(size, marginSize=0, borderBits=1)
    first, end = spec.blank_rows
    board[round(first * square_px) : round(end * square_px), :] = 255
    x0, y0 = round(origin[0] * px_per_mm), round(origin[1] * px_per_mm)
    page[y0 : y0 + size[1], x0 : x0 + size[0]] = board
    scale = TEXT_MM * px_per_mm / 22  # Hershey simplex capitals are about 22 units tall
    thickness = max(1, round(scale * 1.5))
    text = label(spec)
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    baseline = round((origin[1] / 2) * px_per_mm + text_h / 2)
    cv2.putText(
        page,
        text,
        ((width - text_w) // 2, baseline),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        0,
        thickness,
        cv2.LINE_AA,
    )
    return page


@dataclass(frozen=True)
class Corners:
    """Chessboard corners found in one image: board coordinates and subpixel image positions."""

    ids: np.ndarray  # (N,)
    board_mm: FloatArray  # (N, 3), z = 0
    image_px: FloatArray  # (N, 2)


def find_corners(gray: np.ndarray, spec: BoardSpec) -> Corners:
    """ChArUco corners refined to a fraction of a pixel; raises if too few are found."""
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise GeometryError("corner detection takes an 8-bit grayscale image")
    board = opencv_board(spec)
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(gray)
    count = 0 if ids is None else len(ids)
    if count < MIN_CORNERS:
        raise GeometryError(f"found {count} board corners, need at least {MIN_CORNERS}")
    refined = refine_corners(gray, corners.reshape(-1, 2), ids.reshape(-1), spec)
    board_points, image_points = board.matchImagePoints(refined.reshape(-1, 1, 2), ids)
    return Corners(
        ids.reshape(-1).astype(np.int64),
        board_points.reshape(-1, 3).astype(np.float64),
        image_points.reshape(-1, 2).astype(np.float64),
    )


def refine_corners(
    gray: np.ndarray, corners: np.ndarray, ids: np.ndarray, spec: BoardSpec
) -> np.ndarray:
    """Each corner refined again with a window as wide as the white margin around the markers.

    OpenCV's own pass stops at 0.1 px of movement. A wider window would reach into a marker and
    pull the corner off; a fixed one is too wide for a distant board and too narrow for a near
    one. The margin is measured in pixels from the corner's grid neighbours; a corner with none
    keeps OpenCV's position. On synthetic frames this cut the corner error by a third at 1024 px
    across and left it unchanged at 512.
    """
    columns = spec.squares_x - 1
    grid = np.array([divmod(int(i), columns) for i in ids])
    margin = (spec.square_mm - spec.marker_mm) / (2 * spec.square_mm)
    points = corners.astype(np.float32)
    refined = points.copy()
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 100, 1e-4)
    for index in range(len(points)):
        neighbours = np.abs(grid - grid[index]).sum(axis=1) == 1
        if not neighbours.any():
            continue
        square_px = float(np.median(np.linalg.norm(points[neighbours] - points[index], axis=1)))
        half = int(np.clip(np.floor(margin * square_px), 2, 12))
        refined[index] = cv2.cornerSubPix(
            gray, points[index : index + 1].copy(), (half, half), (-1, -1), criteria
        )[0]
    return refined
