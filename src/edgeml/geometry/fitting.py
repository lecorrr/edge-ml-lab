"""Least-squares fits of circles, lines and rectangles to edge points. NumPy only.

The circle fit starts from the algebraic (Kasa) solution and then minimises the geometric
distances, which the algebraic fit biases towards smaller circles on short arcs and noise. The
rectangle is four total-least-squares lines; its sides are the distances between opposite lines,
so rounded corners (a bank card's are 3.18 mm) do not shrink it as long as the points near the
corners are left out.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from edgeml.geometry.contracts import FloatArray, GeometryError

MIN_POINTS_PER_SIDE = 8
NEWTON_STEPS = 20


@dataclass(frozen=True)
class Circle:
    cx: float
    cy: float
    radius: float
    residual: float  # RMS geometric distance of the points from the circle


@dataclass(frozen=True)
class Rectangle:
    cx: float
    cy: float
    angle_rad: float  # direction of the long sides, in [-pi/2, pi/2)
    long_side: float
    short_side: float
    residual: float  # RMS distance of the side points from their lines


def fit_circle(points: FloatArray) -> Circle:
    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] < 3:
        raise GeometryError(f"a circle needs at least 3 points (N, 2), got {points.shape}")
    x, y = points[:, 0], points[:, 1]
    design = np.column_stack([x, y, np.ones_like(x)])
    (d, e, f), *_ = np.linalg.lstsq(design, -(x**2 + y**2), rcond=None)
    cx, cy = -d / 2, -e / 2
    radius = float(np.sqrt(max(cx**2 + cy**2 - f, 0.0)))
    for _ in range(NEWTON_STEPS):  # Gauss-Newton on (|p - c| - r)
        dx, dy = x - cx, y - cy
        distance = np.hypot(dx, dy)
        if np.any(distance == 0):
            break
        jacobian = np.column_stack([-dx / distance, -dy / distance, -np.ones_like(x)])
        step, *_ = np.linalg.lstsq(jacobian, -(distance - radius), rcond=None)
        cx, cy, radius = cx + step[0], cy + step[1], radius + step[2]
        if np.abs(step).max() < 1e-12:
            break
    residual = float(np.sqrt(np.mean((np.hypot(x - cx, y - cy) - radius) ** 2)))
    return Circle(float(cx), float(cy), float(radius), residual)


def fit_line(points: FloatArray) -> tuple[FloatArray, FloatArray, float]:
    """Total least squares: a point on the line, its unit direction, and the RMS residual."""
    centre = points.mean(axis=0)
    _, singular, rows = np.linalg.svd(points - centre, full_matrices=False)
    direction = rows[0]
    residual = float(singular[1] / np.sqrt(points.shape[0])) if singular.size > 1 else 0.0
    return centre, direction, residual


def fit_rectangle(
    points: FloatArray, centre: tuple[float, float], angle_rad: float, corner_margin: float
) -> Rectangle:
    """Fit four lines to edge points of a rectangle whose rough centre and angle are known.

    Each point goes to the side it lies nearest to in the rectangle's own frame; points within
    `corner_margin` of a side's ends are left out, which keeps rounded corners out of the fit.
    The frame from a first fit sorts the points again for the second, so a rough angle a few
    degrees off does not let corner points onto the wrong side.
    """
    first = _fit_sides(points, np.asarray(centre, dtype=np.float64), angle_rad, corner_margin)
    return _fit_sides(points, np.array([first.cx, first.cy]), first.angle_rad, corner_margin)


def _fit_sides(
    points: FloatArray, centre: FloatArray, angle_rad: float, corner_margin: float
) -> Rectangle:
    cos, sin = np.cos(angle_rad), np.sin(angle_rad)
    to_local = np.array([[cos, sin], [-sin, cos]])
    local = (points - centre) @ to_local.T
    half_w = (np.percentile(local[:, 0], 99) - np.percentile(local[:, 0], 1)) / 2
    half_h = (np.percentile(local[:, 1], 99) - np.percentile(local[:, 1], 1)) / 2
    gaps = np.column_stack(
        [
            np.abs(local[:, 0] - half_w),
            np.abs(local[:, 0] + half_w),
            np.abs(local[:, 1] - half_h),
            np.abs(local[:, 1] + half_h),
        ]
    )
    side = np.argmin(gaps, axis=1)
    inside_x = np.abs(local[:, 1]) <= half_h - corner_margin  # along the sides at x = +-half_w
    inside_y = np.abs(local[:, 0]) <= half_w - corner_margin
    away_from_corners = np.where(side < 2, inside_x, inside_y)
    lines = []
    for index in range(4):
        chosen = local[(side == index) & away_from_corners]
        if chosen.shape[0] < MIN_POINTS_PER_SIDE:
            raise GeometryError(f"a rectangle side has {chosen.shape[0]} usable edge points")
        lines.append(fit_line(chosen))
    # The centre is the mean of the four corners where the sides meet: the points kept on each
    # side depend on the rough centre, so their mean would not be.
    corners = [_intersect(lines[a], lines[b]) for a in (0, 1) for b in (2, 3)]
    middle = np.mean(corners, axis=0) @ to_local + centre
    residual = float(np.sqrt(np.mean([line[2] ** 2 for line in lines])))
    width, height = _gap(lines[0], lines[1]), _gap(lines[2], lines[3])
    # Sides 2 and 3 run along the local x axis; their fitted directions refine the angle.
    along_x = [line[1] * np.sign(line[1][0] or 1.0) for line in lines[2:]]
    angle = angle_rad + float(np.arctan2(*np.mean(along_x, axis=0)[::-1]))
    if height > width:
        angle += np.pi / 2
    angle = (angle + np.pi / 2) % np.pi - np.pi / 2
    long_side, short_side = max(width, height), min(width, height)
    return Rectangle(float(middle[0]), float(middle[1]), angle, long_side, short_side, residual)


def _gap(a: tuple[FloatArray, FloatArray, float], b: tuple[FloatArray, FloatArray, float]) -> float:
    """Distance between two nearly parallel lines: each centre's distance to the other, averaged."""

    def distance(point: FloatArray, line: tuple[FloatArray, FloatArray, float]) -> float:
        origin, direction, _ = line
        offset = point - origin
        return float(abs(offset[0] * direction[1] - offset[1] * direction[0]))

    return (distance(a[0], b) + distance(b[0], a)) / 2


def _intersect(
    a: tuple[FloatArray, FloatArray, float], b: tuple[FloatArray, FloatArray, float]
) -> FloatArray:
    """Where two lines, each a point and a direction, cross."""
    (pa, da, _), (pb, db, _) = a, b
    t = np.linalg.solve(np.column_stack([da, -db]), pb - pa)
    crossing: FloatArray = pa + t[0] * da
    return crossing
