"""Synthetic photographs of the sheet with objects of exactly known size.

The sheet is drawn once as a high-resolution texture in board millimetres; objects are drawn from
their signed distance, so a texel on the true outline is exactly half covered. Each output pixel
is traced through a known camera (intrinsics, lens distortion, pose) to the plane and samples the
texture there. A frame is rendered at a multiple of the resolution and averaged down, then blurred,
given noise and JPEG-compressed like a webcam frame. Every size in the scene is exact, so a
measurement's error can be read off directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from edgeml.geometry import board
from edgeml.geometry.contracts import BoardSpec, Camera, FloatArray, GeometryError

PAPER, TABLE, INK, OBJECT = 235.0, 70.0, 25.0, 45.0
TABLE_MM = 40.0  # table visible around the sheet


@dataclass(frozen=True)
class Shape:
    kind: str  # "circle" or "rectangle"
    centre_mm: tuple[float, float]
    size_mm: tuple[float, ...]  # (diameter,) or (width, height)
    angle_deg: float = 0.0
    corner_mm: float = 0.0  # radius of rounded corners

    def __post_init__(self) -> None:
        sizes = {"circle": 1, "rectangle": 2}
        if self.kind not in sizes or len(self.size_mm) != sizes[self.kind]:
            raise GeometryError(f"a {self.kind} takes {sizes.get(self.kind)} sizes")
        if min(self.size_mm) <= 2 * self.corner_mm:
            raise GeometryError("the corner radius must be under half the shorter side")

    def signed_distance(self, x_mm: FloatArray, y_mm: FloatArray) -> FloatArray:
        """Distance to the outline in millimetres, negative inside."""
        dx, dy = x_mm - self.centre_mm[0], y_mm - self.centre_mm[1]
        if self.kind == "circle":
            circle: FloatArray = np.hypot(dx, dy) - self.size_mm[0] / 2
            return circle
        angle = np.deg2rad(self.angle_deg)
        qx = np.abs(np.cos(angle) * dx + np.sin(angle) * dy) - self.size_mm[0] / 2 + self.corner_mm
        qy = np.abs(np.cos(angle) * dy - np.sin(angle) * dx) - self.size_mm[1] / 2 + self.corner_mm
        outside = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
        rectangle: FloatArray = outside + np.minimum(np.maximum(qx, qy), 0) - self.corner_mm
        return rectangle

    @property
    def reach_mm(self) -> float:
        """Radius of a circle around the centre that holds the whole shape."""
        if self.kind == "rectangle":
            return float(np.hypot(self.size_mm[0], self.size_mm[1]) / 2)
        return self.size_mm[0] / 2


@dataclass(frozen=True)
class Imaging:
    blur_px: float = 0.7  # Gaussian sigma of defocus and lens softness
    noise: float = 2.0  # sigma of sensor noise, grey levels
    jpeg_quality: int = 92


@dataclass(frozen=True)
class Sheet:
    """The sheet on a table as float32 grey levels: texel (i, j) is centred on board millimetre
    (origin_mm[0] + (j + 0.5) / px_per_mm, origin_mm[1] + (i + 0.5) / px_per_mm)."""

    image: np.ndarray
    px_per_mm: float
    origin_mm: tuple[float, float]

    def texel(self, x_mm: FloatArray, y_mm: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Board millimetres to texel coordinates as OpenCV's remap reads them."""
        column = (x_mm - self.origin_mm[0]) * self.px_per_mm - 0.5
        row = (y_mm - self.origin_mm[1]) * self.px_per_mm - 0.5
        return column, row


def draw_sheet(spec: BoardSpec, shapes: tuple[Shape, ...], px_per_mm: float) -> Sheet:
    """The printed sheet on a table with `shapes` lying on it, every outline exact to a fraction
    of a texel."""
    printed = board.sheet_image(spec, px_per_mm).astype(np.float32)
    pad = round(TABLE_MM * px_per_mm)
    image = np.full((printed.shape[0] + 2 * pad, printed.shape[1] + 2 * pad), TABLE, np.float32)
    image[pad:-pad, pad:-pad] = INK + (PAPER - INK) * printed / 255  # print contrast, not 0-255
    origin = board.board_origin_mm(spec)
    sheet = Sheet(image, px_per_mm, (-origin[0] - pad / px_per_mm, -origin[1] - pad / px_per_mm))
    for shape in shapes:
        _paint(sheet, shape)
    return sheet


def _paint(sheet: Sheet, shape: Shape) -> None:
    """Blend `shape` in with each texel's coverage, read off the signed distance at its centre."""
    s = sheet.px_per_mm
    reach = shape.reach_mm + 1.0
    columns = _texel_range(shape.centre_mm[0], reach, sheet.origin_mm[0], s, sheet.image.shape[1])
    rows = _texel_range(shape.centre_mm[1], reach, sheet.origin_mm[1], s, sheet.image.shape[0])
    x_mm = sheet.origin_mm[0] + (columns + 0.5) / s
    y_mm = sheet.origin_mm[1] + (rows + 0.5) / s
    distance = shape.signed_distance(x_mm[None, :], y_mm[:, None])
    coverage = np.clip(0.5 - distance * s, 0.0, 1.0).astype(np.float32)
    patch = sheet.image[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
    patch += coverage * (OBJECT - patch)


def _texel_range(centre: float, reach: float, origin: float, s: float, limit: int) -> np.ndarray:
    first = max(0, int(np.floor((centre - reach - origin) * s)))
    last = min(limit - 1, int(np.ceil((centre + reach - origin) * s)))
    if last < first:
        raise GeometryError("a shape lies outside the sheet")
    return np.arange(first, last + 1)


@dataclass
class Renderer:
    """Renders `sheet` as `camera` sees it, each pixel the mean of `supersample` squared rays.
    Rays depend only on the camera, so they are traced once."""

    sheet: Sheet
    camera: Camera
    supersample: int = 3
    _rays: FloatArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.supersample < 1:
            raise GeometryError("supersampling takes at least one ray per pixel")
        width, height = self.camera.width * self.supersample, self.camera.height * self.supersample
        u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
        pixels = np.column_stack([u.ravel(), v.ravel()]) / self.supersample - 0.5  # camera px
        # OpenCV runs 5 iterations unless told otherwise, too few at the corners of a wide lens.
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)
        rays = cv2.undistortPoints(
            pixels.reshape(-1, 1, 2), self.camera.matrix, self.camera.distortion, criteria=criteria
        )
        self._rays = np.column_stack([rays.reshape(-1, 2), np.ones(width * height)])

    def frame(
        self, pose: tuple[FloatArray, FloatArray], imaging: Imaging, rng: np.random.Generator
    ) -> np.ndarray:
        """One grayscale frame of the sheet from `pose`: the board's rvec and tvec in the camera."""
        rotation, _ = cv2.Rodrigues(np.asarray(pose[0], dtype=np.float64))
        centre = -rotation.T @ np.asarray(pose[1], dtype=np.float64)  # camera in board coordinates
        directions = self._rays @ rotation  # each row is R^T @ ray
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = -centre[2] / directions[:, 2]
        x_mm = centre[0] + depth * directions[:, 0]
        y_mm = centre[1] + depth * directions[:, 1]
        column, row = self.sheet.texel(x_mm, y_mm)
        shape = (self.camera.height * self.supersample, self.camera.width * self.supersample)
        behind = ~(depth > 0)
        column[behind], row[behind] = -1e6, -1e6  # off the texture: table colour
        big = cv2.remap(
            self.sheet.image,
            column.reshape(shape).astype(np.float32),
            row.reshape(shape).astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=TABLE,
        )
        frame = cv2.resize(
            big, (self.camera.width, self.camera.height), interpolation=cv2.INTER_AREA
        )
        if imaging.blur_px > 0:
            frame = cv2.GaussianBlur(frame, (0, 0), imaging.blur_px)
        noisy = frame + rng.normal(0.0, imaging.noise, frame.shape)
        return _jpeg(np.clip(np.rint(noisy), 0, 255).astype(np.uint8), imaging.jpeg_quality)


def _jpeg(image: np.ndarray, quality: int) -> np.ndarray:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise GeometryError("JPEG encoding failed")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if decoded is None:
        raise GeometryError("JPEG decoding failed")
    return decoded


def look_at(
    target_mm: tuple[float, float],
    distance_mm: float,
    tilt_deg: float,
    azimuth_deg: float,
    roll_deg: float,
) -> tuple[FloatArray, FloatArray]:
    """The pose of a camera `distance_mm` from a plane point, tilted `tilt_deg` off the plane's
    normal towards `azimuth_deg`. With no roll the image's x axis runs along the sheet's long
    side (board +y), the way a landscape camera frames a portrait sheet.

    Returns OpenCV's (rvec, tvec): the board's rotation and translation in the camera.
    """
    tilt, azimuth, roll = np.deg2rad([tilt_deg, azimuth_deg, roll_deg])
    lean = np.array([np.sin(tilt) * np.cos(azimuth), np.sin(tilt) * np.sin(azimuth), -np.cos(tilt)])
    target = np.array([target_mm[0], target_mm[1], 0.0])
    position = target + distance_mm * lean  # z < 0: above the sheet
    forward = -lean
    right = np.array([0.0, 1.0, 0.0]) - forward * forward[1]  # board +y, made perpendicular
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    right, down = (
        np.cos(roll) * right + np.sin(roll) * down,
        np.cos(roll) * down - np.sin(roll) * right,
    )
    rotation = np.vstack([right, down, forward])  # rows: camera axes in board coordinates
    rvec, _ = cv2.Rodrigues(rotation)
    tvec: FloatArray = -rotation @ position
    return rvec.reshape(3).astype(np.float64), tvec
