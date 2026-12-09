"""Camera calibration from views of the ChArUco board, with OpenCV's five-term lens model.

Views where the board is not found are skipped and counted. After a first solve, a view whose
own reprojection error is both over three times the median and over half a pixel (a blurred
frame, a misdetected corner) is dropped, and the camera is solved again, once. Both tests are
needed: a sharp set of views spreads from 0.02 to 0.08 px, and three times its median would
throw sound views away.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from edgeml.geometry.board import Corners, find_corners
from edgeml.geometry.contracts import BoardSpec, Camera, GeometryError

MIN_VIEWS = 8
OUTLIER_FACTOR = 3.0
OUTLIER_FLOOR_PX = 0.5


@dataclass(frozen=True)
class Calibration:
    camera: Camera
    used: int
    skipped: list[int]  # indices of the views without enough board corners
    dropped: list[int]  # indices of the views dropped as outliers
    per_view_rms_px: list[float]  # of the views used, in order


def calibrate(images: Sequence[np.ndarray], spec: BoardSpec) -> Calibration:
    """Solve the camera from grayscale views of one size."""
    sizes = {image.shape[:2] for image in images}
    if len(sizes) != 1:
        raise GeometryError(f"calibration views must share one size, got {sorted(sizes)}")
    height, width = sizes.pop()
    views: dict[int, Corners] = {}
    skipped = []
    for index, image in enumerate(images):
        try:
            views[index] = find_corners(image, spec)
        except GeometryError:
            skipped.append(index)
    camera, errors = _solve(list(views.values()), width, height)
    limit = max(OUTLIER_FACTOR * float(np.median(errors)), OUTLIER_FLOOR_PX)
    dropped = [index for index, error in zip(views, errors, strict=True) if error > limit]
    if dropped:
        kept = [corners for index, corners in views.items() if index not in dropped]
        camera, errors = _solve(kept, width, height)
    return Calibration(camera, len(views) - len(dropped), skipped, dropped, errors)


def _solve(views: list[Corners], width: int, height: int) -> tuple[Camera, list[float]]:
    if len(views) < MIN_VIEWS:
        raise GeometryError(f"{len(views)} usable views; calibration needs at least {MIN_VIEWS}")
    objects = [view.board_mm.astype(np.float32) for view in views]
    points = [view.image_px.astype(np.float32) for view in views]
    rms, matrix, distortion, rvecs, tvecs = cv2.calibrateCamera(
        objects, points, (width, height), None, None
    )
    errors = []
    for obj, img, rvec, tvec in zip(objects, points, rvecs, tvecs, strict=True):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, matrix, distortion)
        squared = np.sum((projected.reshape(-1, 2) - img) ** 2, axis=1)
        errors.append(float(np.sqrt(np.mean(squared))))
    terms = distortion.reshape(-1)[:5].astype(np.float64)
    camera = Camera(matrix.astype(np.float64), terms, width, height, float(rms), len(views))
    return camera, errors
