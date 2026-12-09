"""The synthetic camera: exact shapes on the sheet, poses that look where they are told."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from edgeml.geometry import lens, render, study
from edgeml.geometry.contracts import BoardSpec, GeometryError


@settings(max_examples=50, deadline=None)
@given(angle=st.floats(-90, 90), corner=st.floats(0, 5), t=st.floats(0, 1))
def test_a_rounded_rectangles_distance_is_zero_on_its_outline(
    angle: float, corner: float, t: float
) -> None:
    shape = render.Shape("rectangle", (10.0, 5.0), (40.0, 20.0), angle, corner)
    a = np.deg2rad(angle)
    # A point on the long top side, from one end of its straight part to the other.
    local = np.array([-20 + corner + t * (40 - 2 * corner), 10.0])
    rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    x, y = rotation @ local + [10.0, 5.0]
    assert shape.signed_distance(np.array(x), np.array(y)) == pytest.approx(0.0, abs=1e-9)
    assert shape.signed_distance(np.array(10.0), np.array(5.0)) == pytest.approx(-10.0)


def test_a_circles_distance_is_exact() -> None:
    shape = render.Shape("circle", (0.0, 0.0), (20.0,))
    x, y = np.array([10.0, 0.0, 3.0]), np.array([0.0, 0.0, 4.0])
    assert shape.signed_distance(x, y) == pytest.approx([0.0, -10.0, -5.0])


@pytest.mark.parametrize(
    ("kind", "size", "corner", "message"),
    [
        ("square", (10.0,), 0.0, "takes None sizes"),
        ("circle", (10.0, 5.0), 0.0, "takes 1 sizes"),
        ("rectangle", (10.0, 4.0), 2.0, "under half the shorter side"),
    ],
)
def test_an_impossible_shape_is_refused(
    kind: str, size: tuple[float, ...], corner: float, message: str
) -> None:
    with pytest.raises(GeometryError, match=message):
        render.Shape(kind, (0.0, 0.0), size, corner_mm=corner)


def test_a_drawn_circle_covers_its_exact_area_around_its_exact_centre() -> None:
    shape = render.Shape("circle", (100.0, 120.0), (12.0,))
    plain = render.draw_sheet(BoardSpec(), (), 10.0)
    drawn = render.draw_sheet(BoardSpec(), (shape,), 10.0)
    coverage = (plain.image - drawn.image) / (render.PAPER - render.OBJECT)
    assert coverage.sum() / 10.0**2 == pytest.approx(np.pi * 6.0**2, rel=1e-3)
    rows, columns = np.indices(coverage.shape)
    x_mm = drawn.origin_mm[0] + ((columns + 0.5) * coverage).sum() / coverage.sum() / 10.0
    y_mm = drawn.origin_mm[1] + ((rows + 0.5) * coverage).sum() / coverage.sum() / 10.0
    assert (x_mm, y_mm) == pytest.approx((100.0, 120.0), abs=1e-3)


def test_a_shape_off_the_sheet_is_refused() -> None:
    with pytest.raises(GeometryError, match="outside the sheet"):
        render.draw_sheet(BoardSpec(), (render.Shape("circle", (900.0, 0.0), (5.0,)),), 4.0)


def test_look_at_points_the_camera_at_the_target_from_the_distance() -> None:
    rvec, tvec = render.look_at((50.0, 60.0), 300.0, 25.0, 40.0, 0.0)
    target_in_camera = lens.rotation_matrix(rvec) @ np.array([50.0, 60.0, 0.0]) + tvec
    assert target_in_camera == pytest.approx([0.0, 0.0, 300.0], abs=1e-9)
    # With no roll an overhead camera's image x runs along the board's y.
    rvec, tvec = render.look_at((50.0, 60.0), 300.0, 0.0, 0.0, 0.0)
    rotation = lens.rotation_matrix(rvec)
    assert rotation @ np.array([0.0, 1.0, 0.0]) == pytest.approx([1.0, 0.0, 0.0], abs=1e-12)


def test_rendering_needs_at_least_one_ray_per_pixel() -> None:
    sheet = render.draw_sheet(BoardSpec(), (), 4.0)
    with pytest.raises(GeometryError, match="at least one ray"):
        render.Renderer(sheet, study.true_camera(0.1), supersample=0)


def test_a_rendered_frame_is_a_webcam_frame() -> None:
    sheet = render.draw_sheet(BoardSpec(), (), 4.0)
    renderer = render.Renderer(sheet, study.true_camera(0.25), supersample=1)
    pose = render.look_at(study.BOARD_CENTRE_MM, 400.0, 10.0, 0.0, 0.0)
    frame = renderer.frame(pose, render.Imaging(0.0, 0.0, 95), np.random.default_rng(0))
    assert frame.shape == (192, 256)
    assert frame.dtype == np.uint8
    assert frame.min() < render.INK + 20  # the board's black is in view
    assert frame.max() > render.PAPER - 20  # and so is the paper
