"""Synthetic scenes for the geometry tests: the study's sheet and camera at a smaller size."""

from __future__ import annotations

from functools import cache

import numpy as np

from edgeml.geometry import render, study
from edgeml.geometry.contracts import Camera
from edgeml.geometry.measure import Pose

SCALE = 0.75  # a 768 x 576 camera: big enough for every board corner, quick to render


@cache
def camera() -> Camera:
    return study.true_camera(SCALE)


@cache
def renderer() -> render.Renderer:
    sheet = render.draw_sheet(study.SPEC, study.SHAPES, study.SHEET_PX_PER_MM)
    return render.Renderer(sheet, camera(), supersample=2)


def overhead(distance_mm: float = 380.0, tilt_deg: float = 0.0, azimuth_deg: float = 30.0) -> Pose:
    return render.look_at(study.BOARD_CENTRE_MM, distance_mm, tilt_deg, azimuth_deg, 5.0)


def photo(pose: Pose, blur_px: float = 0.7, noise: float = 2.0, seed: int = 0) -> np.ndarray:
    return renderer().frame(pose, render.Imaging(blur_px, noise), np.random.default_rng(seed))
