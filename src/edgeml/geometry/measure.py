"""Sizes of objects lying on the board's plane, in millimetres.

1. The board's corners give its pose in the calibrated camera (planar PnP, refined).
2. A metric orthophoto of the measuring band is sampled from the photo: each of its pixels is a
   plane point projected through the lens model. It is only used to find the objects: they are
   darker than the paper, so Otsu's threshold and the outer contours give each one's outline to
   about a pixel of the orthophoto.
3. Edges are measured in the photo itself, where the data is: each outline point is projected into
   the photo, the intensity profile across the edge is sampled there, and the edge is placed where
   the profile crosses halfway between the object's and the paper's level. That point is traced
   back to the plane through the lens model.
4. Circles get a geometric least-squares fit; rectangles four lines, leaving out rounded corners.
5. Blur moves the half-level contour of a curved edge inwards by sigma^2 / 2R (a straight edge
   stays put). Sigma comes from the edges themselves: circles fitted to the profiles' quarter and
   three-quarter crossings lie 1.349 sigma apart for a Gaussian blur, and each circle's radius
   gets sigma^2 / 2R back.

An object's top face is nearer the camera than the board by its thickness, so the plane can be
lifted by `height_mm`; a 0.76 mm card measured on the board's plane at 40 cm comes out 0.2% large.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from edgeml.geometry import lens
from edgeml.geometry.board import find_corners, measuring_area
from edgeml.geometry.contracts import Area, BoardSpec, Camera, FloatArray, GeometryError, Measured
from edgeml.geometry.fitting import fit_circle, fit_rectangle

CIRCULARITY = 0.80  # 4 pi area / perimeter^2: a circle is close to 1, a square 0.785
PROFILE_STEP_PX = 0.1
QUARTILE_WIDTH_PER_SIGMA = 1.349  # a Gaussian-blurred step rises from 25% to 75% over this
MIN_CONTRAST = 20.0  # grey levels between object and paper for an edge to count
MIN_EDGE_SHARE = 0.5  # an object needs subpixel edges along at least this share of its outline
# OpenCV undistorts points in 5 iterations unless told otherwise: too few at a wide lens's edge.
UNDISTORT_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)

Pose = tuple[FloatArray, FloatArray]  # the board's Rodrigues rotation and translation in the camera


@dataclass(frozen=True)
class MeasureSettings:
    height_mm: float = 0.0  # the objects' thickness: their top faces are this far above the board
    px_per_mm: float = 10.0  # orthophoto scale for finding objects
    inset_mm: float = 3.0  # keeps the board's squares out of the orthophoto
    min_area_mm2: float = 40.0  # smaller blobs are dust and noise
    corner_margin_mm: float = 5.0  # rectangle: edge points this close to a side's end are left out
    search_px: float = 5.0  # edge search in the photo, each way along the normal
    subpixel: bool = True  # False: the orthophoto's pixel contour, for comparison
    undistort: bool = True  # False: lens distortion ignored, for comparison
    blur_correction: bool = True  # False: circles keep the half-level radius, for comparison

    def __post_init__(self) -> None:
        if self.height_mm < 0:
            raise GeometryError(f"an object's thickness cannot be negative: {self.height_mm}")
        if self.px_per_mm <= 0 or self.search_px <= 0:
            raise GeometryError("the orthophoto scale and the edge search must be positive")


@dataclass(frozen=True)
class View:
    """The plane z = -height_mm as one photo shows it."""

    camera: Camera
    pose: Pose
    height_mm: float = 0.0

    def project(self, points_mm: FloatArray) -> FloatArray:
        """Plane points (N, 2) to photo pixels (N, 2) through the lens model."""
        plane = np.column_stack([points_mm, np.full(len(points_mm), -self.height_mm)])
        return lens.project(plane, *self.pose, self.camera.matrix, self.camera.distortion)

    def back_project(self, pixels: FloatArray) -> FloatArray:
        """Photo pixels (N, 2) to plane points (N, 2), in board millimetres."""
        camera = self.camera
        normalised = cv2.undistortPoints(
            pixels.reshape(-1, 1, 2), camera.matrix, camera.distortion, criteria=UNDISTORT_CRITERIA
        ).reshape(-1, 2)
        rotation = lens.rotation_matrix(self.pose[0])
        rays = np.column_stack([normalised, np.ones(len(normalised))]) @ rotation  # R^T @ ray
        origin = -rotation.T @ self.pose[1]  # the camera in board coordinates
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = (-self.height_mm - origin[2]) / rays[:, 2]
        if not np.all(np.isfinite(scale) & (scale > 0)):  # parallel to the plane, or behind
            raise GeometryError("a measured point's ray does not reach the board's plane")
        plane: FloatArray = origin[:2] + scale[:, None] * rays[:, :2]
        return plane


@dataclass(frozen=True)
class Measurement:
    objects: list[Measured]  # largest first
    skipped: list[str]  # why each object that was found could not be measured
    orthophoto: np.ndarray  # of `area`, at the settings' scale
    area: Area
    corners: int  # board corners the pose came from; 0 when the pose was given


def board_pose(corners_board_mm: FloatArray, corners_px: FloatArray, camera: Camera) -> Pose:
    """The board's pose in the camera from matched corners, refined by Levenberg-Marquardt."""
    ok, rvec, tvec = cv2.solvePnP(
        corners_board_mm, corners_px, camera.matrix, camera.distortion, flags=cv2.SOLVEPNP_IPPE
    )
    if not ok:
        raise GeometryError("no board pose fits the detected corners")
    rvec, tvec = cv2.solvePnPRefineLM(
        corners_board_mm, corners_px, camera.matrix, camera.distortion, rvec, tvec
    )
    return rvec.reshape(3).astype(np.float64), tvec.reshape(3).astype(np.float64)


def orthophoto(gray: np.ndarray, view: View, area: Area, px_per_mm: float) -> np.ndarray:
    """The plane over `area`; pixel (i, j) is centred on board millimetre
    (area.x0 + (j + 0.5) / px_per_mm, area.y0 + (i + 0.5) / px_per_mm)."""
    columns = round((area.x1 - area.x0) * px_per_mm)
    rows = round((area.y1 - area.y0) * px_per_mm)
    xs = area.x0 + (np.arange(columns) + 0.5) / px_per_mm
    ys = area.y0 + (np.arange(rows) + 0.5) / px_per_mm
    grid_x, grid_y = np.meshgrid(xs, ys)
    pixels = view.project(np.column_stack([grid_x.ravel(), grid_y.ravel()]))
    maps = pixels.reshape(rows, columns, 2).astype(np.float32)
    return cv2.remap(
        gray, maps[..., 0], maps[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def measure(
    gray: np.ndarray,
    camera: Camera,
    spec: BoardSpec,
    settings: MeasureSettings | None = None,
    pose: Pose | None = None,
) -> Measurement:
    """Every circle and rectangle in the sheet's measuring band. The board's pose is found in the
    photo unless given."""
    settings = settings or MeasureSettings()
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise GeometryError("measurement takes an 8-bit grayscale photo")
    if gray.shape != (camera.height, camera.width):
        raise GeometryError(
            f"the photo is {gray.shape[1]}x{gray.shape[0]}, the camera was calibrated at "
            f"{camera.width}x{camera.height}"
        )
    if not settings.undistort:
        camera = Camera(camera.matrix, np.zeros(5), camera.width, camera.height)
    corners = 0
    if pose is None:
        found_corners = find_corners(gray, spec)
        pose = board_pose(found_corners.board_mm, found_corners.image_px, camera)
        corners = len(found_corners.ids)
    view = View(camera, pose, settings.height_mm)
    band, inset = measuring_area(spec), settings.inset_mm
    area = Area(band.x0 + inset, band.y0 + inset, band.x1 - inset, band.y1 - inset)
    ortho = orthophoto(gray, view, area, settings.px_per_mm)
    objects, skipped = [], []
    for outline in find_outlines(ortho, settings.px_per_mm, settings.min_area_mm2):
        points_mm = np.asarray([area.x0, area.y0]) + (outline + 0.5) / settings.px_per_mm
        where = f"object at ({points_mm[:, 0].mean():.0f}, {points_mm[:, 1].mean():.0f}) mm"
        edges = Edges(points_mm, None, None)
        if settings.subpixel:
            edges = refine_edges(gray, points_mm, view, settings.search_px)
            if len(edges.half_mm) < MIN_EDGE_SHARE * len(outline):
                skipped.append(f"{where}: sharp edges along under half of its outline")
                continue
        try:
            result = classify_and_fit(outline, edges, settings)
        except GeometryError as error:
            skipped.append(f"{where}: {error}")
            continue
        if result is None:
            skipped.append(f"{where}: neither a circle nor a rectangle")
        else:
            objects.append(result)
    objects.sort(key=lambda m: -m.size_mm[0])
    return Measurement(objects, skipped, ortho, area, corners)


def find_outlines(ortho: np.ndarray, px_per_mm: float, min_area_mm2: float) -> list[np.ndarray]:
    """Outer contours (N, 2) of blobs darker than the paper that do not touch the border."""
    blurred = cv2.GaussianBlur(ortho, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    height, width = ortho.shape
    kept = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        touches = x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1
        if not touches and cv2.contourArea(contour) >= min_area_mm2 * px_per_mm**2:
            kept.append(contour.reshape(-1, 2))
    return kept


@dataclass(frozen=True)
class Edges:
    """Edge points in plane millimetres where each profile crosses half, a quarter and three
    quarters of the way from the object's level to the paper's. A pixel contour has only the
    first."""

    half_mm: FloatArray
    inner_mm: FloatArray | None
    outer_mm: FloatArray | None


def refine_edges(gray: np.ndarray, points_mm: FloatArray, view: View, search_px: float) -> Edges:
    """Outline points moved onto the edge as the photo shows it. Points whose profile has too
    little contrast or no crossing near the outline are dropped."""
    pixels = view.project(points_mm)
    # The outline is a pixel staircase; a chord over 8 points gives a steadier direction. A
    # normal a little off still crosses the edge at the right place, only less steeply.
    tangent = np.roll(pixels, -4, axis=0) - np.roll(pixels, 4, axis=0)
    length = np.linalg.norm(tangent, axis=1)
    usable = length > 0
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]]) / np.where(usable, length, 1)[:, None]
    offsets = np.arange(-search_px, search_px + PROFILE_STEP_PX / 2, PROFILE_STEP_PX)
    at = (pixels[:, None, :] + offsets[None, :, None] * normal[:, None, :]).astype(np.float32)
    image = gray.astype(np.float32)
    profiles = cv2.remap(
        image, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    shifts, ok = profile_crossings(profiles, offsets)
    keep = usable & ok

    def to_plane(shift: FloatArray) -> FloatArray:
        return view.back_project(pixels[keep] + shift[keep, None] * normal[keep])

    return Edges(to_plane(shifts[:, 1]), to_plane(shifts[:, 0]), to_plane(shifts[:, 2]))


def profile_crossings(profiles: np.ndarray, offsets: FloatArray) -> tuple[FloatArray, np.ndarray]:
    """Where each profile crosses 25%, 50% and 75% of the way from its dark end's level to its
    bright end's, as offsets (N, 3), and whether it has the contrast and all three crossings.

    The half crossing is the one nearest the profile's middle; the quarter crossings are the
    ones nearest the half crossing.
    """
    tail = max(3, len(offsets) // 8)
    start = np.median(profiles[:, :tail], axis=1)
    end = np.median(profiles[:, -tail:], axis=1)
    dark, bright = np.minimum(start, end), np.maximum(start, end)
    rows = np.arange(len(profiles))
    step = offsets[1] - offsets[0]
    gaps = np.arange(len(offsets) - 1) + 0.5  # a crossing between samples k and k + 1
    anchor = np.full(len(profiles), (len(offsets) - 1) / 2)
    shifts = np.zeros((len(profiles), 3))
    ok = bright - dark >= MIN_CONTRAST
    for column, fraction in ((1, 0.5), (0, 0.25), (2, 0.75)):
        level = dark + fraction * (bright - dark)
        above = profiles > level[:, None]
        flips = above[:, 1:] != above[:, :-1]
        distance = np.where(flips, np.abs(gaps[None, :] - anchor[:, None]), np.inf)
        index = np.argmin(distance, axis=1)
        ok &= np.isfinite(distance[rows, index])
        before, after = profiles[rows, index], profiles[rows, index + 1]
        span = np.where(after != before, after - before, 1.0)
        shifts[:, column] = offsets[index] + np.clip((level - before) / span, 0, 1) * step
        if column == 1:
            anchor = index + 0.5
    return shifts, ok


def classify_and_fit(
    outline: np.ndarray, edges: Edges, settings: MeasureSettings
) -> Measured | None:
    """A circle or a rectangle by the outline's shape, fitted to the edges; None for others."""
    contour = outline.reshape(-1, 1, 2).astype(np.int32)
    perimeter = cv2.arcLength(contour, closed=True)
    polygon = cv2.approxPolyDP(contour, 0.02 * perimeter, closed=True)
    points = edges.half_mm
    if len(polygon) == 4 and cv2.isContourConvex(polygon):
        _, _, angle_deg = cv2.minAreaRect(contour.astype(np.float32))
        centre = (float(np.mean(points[:, 0])), float(np.mean(points[:, 1])))
        angle = float(np.deg2rad(angle_deg))
        rect = fit_rectangle(points, centre, angle, settings.corner_margin_mm)
        sides = (rect.long_side, rect.short_side)
        extra = {"angle_deg": float(np.rad2deg(rect.angle_rad))}
        return Measured("rectangle", sides, (rect.cx, rect.cy), rect.residual, len(points), extra)
    if 4 * np.pi * cv2.contourArea(contour) / perimeter**2 < CIRCULARITY:
        return None
    circle = fit_circle(points)
    radius, extra = circle.radius, {}
    if edges.inner_mm is not None and edges.outer_mm is not None:
        width = fit_circle(edges.outer_mm).radius - fit_circle(edges.inner_mm).radius
        sigma = max(width, 0.0) / QUARTILE_WIDTH_PER_SIGMA
        correction = sigma**2 / (2 * circle.radius)
        extra = {"edge_sigma_mm": sigma, "blur_correction_mm": 2 * correction}
        if settings.blur_correction:
            radius += correction
    centre = (circle.cx, circle.cy)
    return Measured("circle", (2 * radius,), centre, circle.residual, len(points), extra)
