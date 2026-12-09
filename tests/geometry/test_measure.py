"""Measuring objects on the sheet: the plane, the edges, the fits and the blur correction."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace

import cv2
import numpy as np
import pytest
from geometry_scene import camera, overhead, photo

from edgeml.geometry import fitting, measure, study
from edgeml.geometry.contracts import GeometryError, Measured


def errors_by_shape(objects: list[Measured]) -> list[float]:
    """Each true size's error, matched to the nearest object of its kind."""
    errors = []
    for shape in study.SHAPES:
        candidates = [m for m in objects if m.kind == shape.kind]
        found = min(candidates, key=lambda m: np.hypot(*np.subtract(m.centre_mm, shape.centre_mm)))
        errors += list(np.subtract(found.size_mm, sorted(shape.size_mm, reverse=True)))
    return errors


@pytest.mark.parametrize("height_mm", [0.0, 0.76, 5.0])
def test_back_projection_inverts_projection_on_the_lifted_plane(height_mm: float) -> None:
    view = measure.View(camera(), overhead(tilt_deg=30.0), height_mm)
    points = np.random.default_rng(0).uniform([0, 75], [175, 200], (500, 2))
    assert view.back_project(view.project(points)) == pytest.approx(points, abs=1e-9)


def test_lifting_the_plane_shrinks_sizes_by_the_ratio_of_depths() -> None:
    distance = 380.0
    pose = overhead(distance_mm=distance)
    pixels = measure.View(camera(), pose).project(np.array([[30.0, 100.0], [150.0, 180.0]]))
    on_board = np.diff(measure.View(camera(), pose, 0.0).back_project(pixels), axis=0)
    lifted = np.diff(measure.View(camera(), pose, 2.0).back_project(pixels), axis=0)
    assert np.linalg.norm(lifted) / np.linalg.norm(on_board) == pytest.approx(
        (distance - 2.0) / distance, rel=1e-9
    )


def test_a_ray_that_misses_the_plane_is_an_error() -> None:
    view = measure.View(camera(), overhead())
    behind = replace(view, pose=(view.pose[0], -view.pose[1]))  # the board behind the camera
    with pytest.raises(GeometryError, match="does not reach"):
        behind.back_project(np.array([[100.0, 100.0]]))


def erf_profile(edge: float, sigma: float, dark: float, bright: float) -> np.ndarray:
    """A blurred step as a camera samples it, every 0.1 px from -5 to 5."""
    offsets = np.arange(-5, 5.05, 0.1)
    rise = np.array([math.erf((t - edge) / (sigma * math.sqrt(2))) for t in offsets])
    return dark + (bright - dark) * 0.5 * (1 + rise)


@pytest.mark.parametrize("flip", [False, True])
def test_profile_crossings_find_the_edge_and_its_width(flip: bool) -> None:
    offsets = np.arange(-5, 5.05, 0.1)
    profile = erf_profile(0.73, 1.2, 40.0, 230.0)
    if flip:  # bright on the left: the half crossing is the same, the quartiles swap sides
        profile, edge = profile[::-1], -0.73
    else:
        edge = 0.73
    shifts, ok = measure.profile_crossings(profile[None, :], offsets)
    assert ok[0]
    assert shifts[0, 1] == pytest.approx(edge, abs=0.01)
    width = abs(shifts[0, 2] - shifts[0, 0])
    assert width == pytest.approx(measure.QUARTILE_WIDTH_PER_SIGMA * 1.2, rel=0.02)


def test_a_profile_without_contrast_or_a_crossing_is_rejected() -> None:
    offsets = np.arange(-5, 5.05, 0.1)
    faint = erf_profile(0.0, 1.0, 120.0, 130.0)
    flat = np.full_like(offsets, 200.0)
    _, ok = measure.profile_crossings(np.vstack([faint, flat]), offsets)
    assert not ok.any()


def test_every_object_is_measured_to_a_few_hundredths_of_a_millimetre() -> None:
    pose = overhead(tilt_deg=20.0)
    result = measure.measure(photo(pose), camera(), study.SPEC)
    assert result.corners == 24
    assert result.skipped == []
    assert len(result.objects) == len(study.SHAPES)
    assert np.abs(errors_by_shape(result.objects)) == pytest.approx(0.0, abs=0.05)


def test_with_the_true_pose_only_the_edges_are_left() -> None:
    pose = overhead(tilt_deg=20.0)
    result = measure.measure(photo(pose), camera(), study.SPEC, pose=pose)
    assert result.corners == 0
    assert np.abs(errors_by_shape(result.objects)) == pytest.approx(0.0, abs=0.03)


def test_the_blur_correction_removes_the_blur_bias_of_small_circles() -> None:
    pose = overhead(distance_mm=440.0)
    image = photo(pose, blur_px=1.6)
    plain = measure.MeasureSettings(blur_correction=False)
    corrected = measure.measure(image, camera(), study.SPEC, pose=pose).objects
    uncorrected = measure.measure(image, camera(), study.SPEC, plain, pose=pose).objects
    small = study.SHAPES.index(next(s for s in study.SHAPES if s.size_mm == (12.0,)))
    before, after = errors_by_shape(uncorrected), errors_by_shape(corrected)
    index = sum(len(s.size_mm) for s in study.SHAPES[:small])
    assert before[index] < -0.05  # the half-level contour of a blurred disc lies inside it
    assert abs(after[index]) < abs(before[index]) / 3
    circle = next(m for m in corrected if m.kind == "circle" and m.size_mm[0] < 15)
    assert circle.extra["edge_sigma_mm"] > 0
    assert circle.extra["blur_correction_mm"] == pytest.approx(-before[index], rel=0.4)


def test_an_unknown_shape_is_reported_not_measured() -> None:
    pose = overhead()
    image = photo(pose).copy()
    triangle = measure.View(camera(), pose).project(np.array([[20, 150], [50, 150], [35, 180.0]]))
    cv2.fillPoly(image, [np.round(triangle).astype(np.int32)], 45)
    result = measure.measure(image, camera(), study.SPEC, pose=pose)
    assert any("neither a circle nor a rectangle" in reason for reason in result.skipped)


def test_objects_that_cannot_be_fitted_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    pose = overhead()
    monkeypatch.setattr(fitting, "MIN_POINTS_PER_SIDE", 10**6)
    result = measure.measure(photo(pose), camera(), study.SPEC, pose=pose)
    assert {m.kind for m in result.objects} == {"circle"}
    assert sum("usable edge points" in reason for reason in result.skipped) == 2
    monkeypatch.setattr(measure, "MIN_EDGE_SHARE", 1.01)
    result = measure.measure(photo(pose), camera(), study.SPEC, pose=pose)
    assert result.objects == []
    assert all("under half of its outline" in reason for reason in result.skipped)


def test_a_photo_must_match_the_calibrated_camera() -> None:
    with pytest.raises(GeometryError, match="calibrated at 768x576"):
        measure.measure(np.zeros((480, 640), np.uint8), camera(), study.SPEC)
    with pytest.raises(GeometryError, match="8-bit grayscale"):
        measure.measure(np.zeros((576, 768), np.float32), camera(), study.SPEC)


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: measure.MeasureSettings(height_mm=-1.0), "thickness cannot be negative"),
        (lambda: measure.MeasureSettings(px_per_mm=0.0), "must be positive"),
        (lambda: measure.MeasureSettings(search_px=-2.0), "must be positive"),
    ],
)
def test_impossible_settings_are_refused(build: Callable[[], object], message: str) -> None:
    with pytest.raises(GeometryError, match=message):
        build()
