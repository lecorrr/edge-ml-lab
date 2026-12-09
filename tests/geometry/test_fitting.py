"""Circle, line and rectangle fits: exact on exact points, unbiased on noisy ones."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from edgeml.geometry.contracts import GeometryError
from edgeml.geometry.fitting import fit_circle, fit_line, fit_rectangle


def arc(
    centre: tuple[float, float], radius: float, start: float, span: float, n: int
) -> np.ndarray:
    angles = start + np.linspace(0, span, n)
    return np.column_stack(
        [centre[0] + radius * np.cos(angles), centre[1] + radius * np.sin(angles)]
    )


def rounded_rectangle(
    width: float, height: float, corner: float, angle: float, centre: tuple[float, float]
) -> np.ndarray:
    """Points along the outline of a rectangle with rounded corners, sides first."""
    hw, hh = width / 2, height / 2
    sx, sy = hw - corner, hh - corner
    n = 300
    pieces = [
        np.column_stack([np.linspace(-sx, sx, n), np.full(n, hh)]),
        np.column_stack([np.linspace(-sx, sx, n), np.full(n, -hh)]),
        np.column_stack([np.full(n, hw), np.linspace(-sy, sy, n)]),
        np.column_stack([np.full(n, -hw), np.linspace(-sy, sy, n)]),
    ]
    quarter = np.linspace(0, np.pi / 2, 40)
    for (cx, cy), start in (((sx, sy), 0.0), ((-sx, sy), 0.5), ((-sx, -sy), 1.0), ((sx, -sy), 1.5)):
        turn = start * np.pi + quarter
        pieces.append(np.column_stack([cx + corner * np.cos(turn), cy + corner * np.sin(turn)]))
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    outline: np.ndarray = np.vstack(pieces) @ rotation.T + np.asarray(centre)
    return outline


@settings(max_examples=60, deadline=None)
@given(
    cx=st.floats(-200, 200),
    cy=st.floats(-200, 200),
    radius=st.floats(2, 100),
    start=st.floats(0, 2 * np.pi),
    span=st.floats(np.pi / 3, 2 * np.pi),
)
def test_a_circle_is_recovered_exactly_from_any_arc(
    cx: float, cy: float, radius: float, start: float, span: float
) -> None:
    circle = fit_circle(arc((cx, cy), radius, start, span, 50))
    assert circle.cx == pytest.approx(cx, abs=1e-7)
    assert circle.cy == pytest.approx(cy, abs=1e-7)
    assert circle.radius == pytest.approx(radius, abs=1e-7)
    assert circle.residual < 1e-7


def test_the_geometric_fit_removes_the_algebraic_fits_bias_on_a_short_noisy_arc() -> None:
    rng = np.random.default_rng(0)
    radii = []
    for _ in range(200):
        points = arc((0, 0), 10.0, 0, np.pi / 2, 40) + rng.normal(0, 0.05, (40, 2))
        radii.append(fit_circle(points).radius)
    assert np.mean(radii) == pytest.approx(10.0, abs=0.01)


@pytest.mark.parametrize("points", [np.zeros((2, 2)), np.zeros((10, 3)), np.zeros(10)])
def test_a_circle_needs_three_two_dimensional_points(points: np.ndarray) -> None:
    with pytest.raises(GeometryError, match="at least 3 points"):
        fit_circle(points)


def test_a_line_fit_is_total_least_squares() -> None:
    rng = np.random.default_rng(1)
    t = np.linspace(-50, 50, 2000)
    direction = np.array([np.cos(0.3), np.sin(0.3)])
    normal = np.array([-direction[1], direction[0]])
    offsets = rng.normal(0, 0.1, t.size)
    points = np.array([5.0, -3.0]) + t[:, None] * direction + offsets[:, None] * normal
    centre, fitted, residual = fit_line(points)
    assert abs(fitted @ direction) == pytest.approx(1.0, abs=1e-5)
    assert abs((centre - [5.0, -3.0]) @ normal) < 0.01
    assert residual == pytest.approx(0.1, rel=0.05)


@settings(max_examples=40, deadline=None)
@given(
    width=st.floats(30, 120),
    aspect=st.floats(0.3, 0.95),
    corner_share=st.floats(0, 0.2),
    angle=st.floats(-np.pi / 2, np.pi / 2),
)
def test_a_rectangle_with_rounded_corners_is_recovered_exactly(
    width: float, aspect: float, corner_share: float, angle: float
) -> None:
    height = width * aspect
    corner = corner_share * height
    points = rounded_rectangle(width, height, corner, angle, (10.0, 20.0))
    rough_angle = angle + 0.05  # the outline's angle is only roughly known
    rect = fit_rectangle(points, (10.4, 19.7), rough_angle, corner_margin=corner + 2.0)
    assert rect.long_side == pytest.approx(width, abs=1e-6)
    assert rect.short_side == pytest.approx(height, abs=1e-6)
    assert (rect.cx, rect.cy) == pytest.approx((10.0, 20.0), abs=1e-6)
    turn = (rect.angle_rad - angle + np.pi / 2) % np.pi - np.pi / 2
    assert turn == pytest.approx(0.0, abs=1e-6)


def test_a_rectangle_side_without_enough_points_is_refused() -> None:
    points = rounded_rectangle(40.0, 25.0, 0.0, 0.0, (0.0, 0.0))
    keep = ~((points[:, 0] > 19.9) & (np.abs(points[:, 1]) < 12.0))  # remove most of one side
    with pytest.raises(GeometryError, match="usable edge points"):
        fit_rectangle(points[keep], (0.0, 0.0), 0.0, corner_margin=1.0)
