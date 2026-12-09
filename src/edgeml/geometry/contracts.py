"""Types of the geometry track. NumPy only.

Plane coordinates are millimetres in the board's frame: x to the right, y down, z away from the
camera, origin at the board's top-left corner. An object lying on the board has its top face at
z = -thickness.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


class GeometryError(Exception):
    """Base error of the geometry package."""


@dataclass(frozen=True)
class BoardSpec:
    """A ChArUco board as printed: squares across and down, their side, the markers' side, and
    the rows left blank in the middle, where objects are laid. Corners above and below the
    blank band put the measured objects between known points rather than beyond them."""

    squares_x: int = 7
    squares_y: int = 11
    square_mm: float = 25.0
    marker_mm: float = 18.0
    dictionary: str = "DICT_5X5_100"
    blank_rows: tuple[int, int] = (3, 8)  # rows [first, end) are not printed

    def __post_init__(self) -> None:
        if self.squares_x < 3 or self.squares_y < 3:
            raise GeometryError("a ChArUco board needs at least 3 x 3 squares")
        if not 0 < self.marker_mm < self.square_mm:
            raise GeometryError(f"markers ({self.marker_mm} mm) must be smaller than squares")
        first, end = self.blank_rows
        # Two printed rows on each side give one row of corners there.
        if not 2 <= first < end <= self.squares_y - 2:
            raise GeometryError(
                f"blank rows {self.blank_rows} must leave two printed rows above and below"
            )

    def scaled(self, square_mm: float) -> BoardSpec:
        """The same board printed at another scale: a printer that shrank 25 mm squares to
        24.6 mm shrank the markers with them."""
        if square_mm <= 0:
            raise GeometryError(f"a square must be larger than 0 mm, got {square_mm}")
        marker_mm = self.marker_mm * square_mm / self.square_mm
        return replace(self, square_mm=square_mm, marker_mm=marker_mm)

    @property
    def width_mm(self) -> float:
        return self.squares_x * self.square_mm

    @property
    def height_mm(self) -> float:
        return self.squares_y * self.square_mm


@dataclass(frozen=True)
class Area:
    """A rectangle of the board plane, in millimetres."""

    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        if not (self.x1 > self.x0 and self.y1 > self.y0):
            raise GeometryError(f"empty area {self}")


@dataclass(frozen=True)
class Camera:
    """A calibrated camera: intrinsics, OpenCV's 5-term distortion, the size it was made for."""

    matrix: FloatArray  # 3 x 3
    distortion: FloatArray  # k1, k2, p1, p2, k3
    width: int
    height: int
    rms_px: float = float("nan")  # reprojection error of the calibration
    views: int = 0

    def __post_init__(self) -> None:
        if self.matrix.shape != (3, 3) or not np.isfinite(self.matrix).all():
            raise GeometryError("the camera matrix must be a finite 3 x 3 array")
        zeros = self.matrix[[0, 1, 2, 2], [1, 0, 0, 1]]
        if np.any(zeros != 0) or self.matrix[2, 2] != 1:
            raise GeometryError(
                "the camera matrix must have OpenCV's form: no skew, last row 0 0 1"
            )
        if self.distortion.shape != (5,) or not np.isfinite(self.distortion).all():
            raise GeometryError("distortion must hold 5 finite terms: k1, k2, p1, p2, k3")
        if self.matrix[0, 0] <= 0 or self.matrix[1, 1] <= 0:
            raise GeometryError("focal lengths must be positive")

    def to_dict(self) -> dict[str, object]:
        return {
            "matrix": self.matrix.tolist(),
            "distortion": self.distortion.tolist(),
            "width": self.width,
            "height": self.height,
            "rms_px": self.rms_px,
            "views": self.views,
        }

    @staticmethod
    def from_dict(raw: dict[str, object]) -> Camera:
        known = {"matrix", "distortion", "width", "height", "rms_px", "views"}
        if unknown := set(raw) - known:
            raise GeometryError(f"unknown camera fields: {sorted(unknown)}")
        return Camera(
            np.asarray(raw["matrix"], dtype=np.float64),
            np.asarray(raw["distortion"], dtype=np.float64).reshape(-1),
            int(raw["width"]),  # type: ignore[call-overload]
            int(raw["height"]),  # type: ignore[call-overload]
            float(raw.get("rms_px", float("nan"))),  # type: ignore[arg-type]
            int(raw.get("views", 0)),  # type: ignore[call-overload]
        )


@dataclass(frozen=True)
class Measured:
    """One object's size on the plane."""

    kind: str  # "circle" or "rectangle"
    size_mm: tuple[float, ...]  # (diameter,) or (long side, short side)
    centre_mm: tuple[float, float]
    residual_mm: float  # RMS distance of the edge points from the fitted shape
    edge_points: int
    extra: dict[str, float] = field(default_factory=dict)
