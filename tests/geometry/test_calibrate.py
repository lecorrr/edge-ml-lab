"""Calibration recovers a known camera and keeps bad views out."""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
from geometry_scene import camera, photo

from edgeml.geometry import study
from edgeml.geometry.board import find_corners
from edgeml.geometry.calibrate import calibrate
from edgeml.geometry.contracts import GeometryError


@cache
def views() -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(3)
    config = study.GeometryStudyConfig(calibration_views=12)
    poses = study.calibration_poses(config, rng)
    return tuple(photo(pose, seed=index) for index, pose in enumerate(poses))


def test_calibration_recovers_the_camera() -> None:
    result = calibrate(list(views()), study.SPEC)
    true, found = camera(), result.camera
    assert result.used == 12
    assert (result.skipped, result.dropped) == ([], [])
    assert found.rms_px < 0.15
    assert found.matrix[0, 0] == pytest.approx(true.matrix[0, 0], rel=0.005)
    assert found.matrix[1, 1] == pytest.approx(true.matrix[1, 1], rel=0.005)
    assert found.matrix[:2, 2] == pytest.approx(true.matrix[:2, 2], abs=2.0)
    assert found.distortion[0] == pytest.approx(true.distortion[0], abs=0.01)
    assert len(result.per_view_rms_px) == 12


def test_a_view_without_the_board_is_skipped_and_a_bad_view_dropped() -> None:
    good = list(views())
    blank = np.full_like(good[0], 128)
    # Tear the frame through the board: half its corners move 5 px, which no pose explains.
    middle = int(np.median(find_corners(good[5], study.SPEC).image_px[:, 0]))
    torn = good[5].copy()
    torn[:, middle:] = np.roll(good[5], 5, axis=0)[:, middle:]
    result = calibrate([blank, *good[:5], torn, *good[6:]], study.SPEC)
    assert result.skipped == [0]
    assert result.dropped == [6]
    assert result.used == 11
    assert result.camera.rms_px < 0.15


def test_too_few_views_or_mixed_sizes_are_refused() -> None:
    with pytest.raises(GeometryError, match="at least 8"):
        calibrate(list(views()[:5]), study.SPEC)
    smaller = np.zeros((100, 100), np.uint8)
    with pytest.raises(GeometryError, match="share one size"):
        calibrate([*views()[:8], smaller], study.SPEC)
