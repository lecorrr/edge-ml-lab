"""The synthetic measurement study: exact truth, realistic imaging, and what each step is worth.

A known camera (a webcam's resolution and field of view, a cheap lens's barrel distortion)
photographs the sheet with five objects of exact size: first the calibration views, then a grid
of test conditions (distance, tilt, blur, noise). The camera is calibrated from the calibration
views alone; every test frame is then measured six ways:

- `full`: the method as shipped, with the calibrated camera;
- `pixel contour`: the orthophoto's contour, without the subpixel step;
- `no lens model`: the calibrated intrinsics with the distortion terms set to zero;
- `no blur correction`: circles keep the radius of their half-level contour;
- `true camera`: the real intrinsics and distortion, the pose still found in the photo;
- `true pose`: the real camera and the real pose, so only edges and fits are left.

`true pose`, `true camera` and `full` add one source of error at a time: edges and fitting, then
the board's pose, then calibration.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from edgeml.geometry import render
from edgeml.geometry.calibrate import calibrate
from edgeml.geometry.contracts import BoardSpec, Camera, GeometryError, Measured
from edgeml.geometry.measure import Measurement, MeasureSettings, Pose, measure

SPEC = BoardSpec()
SHEET_PX_PER_MM = 20.0
BOARD_CENTRE_MM = (SPEC.width_mm / 2, SPEC.height_mm / 2)
MATCH_MM = 5.0  # a found object farther than this from a true one is not it
SHAPES = (
    # An ISO/IEC 7810 ID-1 card: 85.60 x 53.98 mm, corners rounded to 3.18 mm.
    render.Shape("rectangle", (54.0, 115.0), (85.60, 53.98), angle_deg=8.0, corner_mm=3.18),
    render.Shape("circle", (135.0, 100.0), (25.0,)),
    render.Shape("circle", (140.0, 150.0), (18.5,)),
    render.Shape("circle", (118.0, 178.0), (12.0,)),
    render.Shape("rectangle", (58.0, 175.0), (40.0, 25.0), angle_deg=-15.0),
)
METHODS = (
    "full",
    "pixel contour",
    "no lens model",
    "no blur correction",
    "true camera",
    "true pose",
)


def true_camera(scale: float) -> Camera:
    """A 1024 x 768 webcam with a 61-degree horizontal view and barrel distortion, at `scale`."""
    matrix = np.diag([880.0 * scale, 880.0 * scale, 1.0])
    matrix[:2, 2] = 512.0 * scale, 384.0 * scale
    distortion = np.array([-0.25, 0.08, 0.001, -0.0005, 0.0])
    return Camera(matrix, distortion, round(1024 * scale), round(768 * scale))


@dataclass(frozen=True)
class Condition:
    distance_mm: float
    tilt_deg: float
    blur_px: float
    noise: float


@dataclass(frozen=True)
class GeometryStudyConfig:
    camera_scale: float = 1.0
    supersample: int = 3
    calibration_views: int = 20
    distances_mm: tuple[float, ...] = (340.0, 440.0)
    tilts_deg: tuple[float, ...] = (0.0, 20.0, 35.0)
    blurs_px: tuple[float, ...] = (0.6, 1.4)
    noises: tuple[float, ...] = (2.0, 6.0)
    repeats: int = 3
    seed: int = 0
    bootstrap: int = 1000

    def conditions(self) -> list[Condition]:
        grid = itertools.product(self.distances_mm, self.tilts_deg, self.blurs_px, self.noises)
        return [Condition(*values) for values in grid]


def smoke() -> GeometryStudyConfig:
    """Seconds instead of minutes: a smaller camera, two conditions, one frame each."""
    return GeometryStudyConfig(
        camera_scale=0.75,
        supersample=2,
        calibration_views=12,
        distances_mm=(380.0,),
        tilts_deg=(0.0, 25.0),
        blurs_px=(0.8,),
        noises=(3.0,),
        repeats=1,
        bootstrap=100,
    )


PROFILES: dict[str, Callable[[], GeometryStudyConfig]] = {
    "full": GeometryStudyConfig,
    "smoke": smoke,
}


@dataclass(frozen=True)
class Examples:
    """What the study keeps besides numbers: a calibration view, a test frame, and the full
    method's measurement of that frame."""

    calibration: np.ndarray
    test: np.ndarray
    measured: Measurement | None


def run(config: GeometryStudyConfig, log: Callable[[str], None]) -> tuple[dict[str, Any], Examples]:
    """Calibrate on synthetic views, then measure every test frame by every method."""
    rng = np.random.default_rng(config.seed)
    camera = true_camera(config.camera_scale)
    sheet = render.draw_sheet(SPEC, SHAPES, SHEET_PX_PER_MM)
    renderer = render.Renderer(sheet, camera, config.supersample)
    imaging = render.Imaging()
    views = [renderer.frame(pose, imaging, rng) for pose in calibration_poses(config, rng)]
    calibration = calibrate(views, SPEC)
    rms = calibration.camera.rms_px
    log(f"calibrated on {calibration.used} of {len(views)} views, reprojection RMS {rms:.3f} px")
    rows: list[dict[str, Any]] = []
    examples = Examples(views[0], views[0], None)
    conditions = config.conditions()
    for index, condition in enumerate(conditions):
        for repeat in range(config.repeats):
            azimuth, roll = rng.uniform(0, 360), rng.uniform(-10, 10)
            pose = render.look_at(
                BOARD_CENTRE_MM, condition.distance_mm, condition.tilt_deg, azimuth, roll
            )
            frame = renderer.frame(pose, render.Imaging(condition.blur_px, condition.noise), rng)
            for method in METHODS:
                result = _measure(frame, method, calibration.camera, camera, pose)
                if index == repeat == 0 and method == "full":
                    measured = result if isinstance(result, Measurement) else None
                    examples = Examples(views[0], frame, measured)
                rows += _rows(result, method, condition, f"{index}-{repeat}")
        log(f"condition {index + 1}/{len(conditions)} measured: {condition}")
    record = {
        "camera": {"true": camera.to_dict(), "calibrated": calibration.camera.to_dict()},
        "calibration": {
            "views": len(views),
            "used": calibration.used,
            "skipped": calibration.skipped,
            "dropped": calibration.dropped,
            "per_view_rms_px": calibration.per_view_rms_px,
        },
        "shapes": [asdict(shape) for shape in SHAPES],
        "rows": rows,
    }
    return record, examples


def calibration_poses(config: GeometryStudyConfig, rng: np.random.Generator) -> list[Pose]:
    """Views that put the board in every part of the frame, near and far, tilted every way."""
    poses = []
    for _ in range(config.calibration_views):
        aim = (
            BOARD_CENTRE_MM[0] + rng.uniform(-60, 60),
            BOARD_CENTRE_MM[1] + rng.uniform(-70, 70),
        )
        distance, tilt = rng.uniform(280, 420), rng.uniform(0, 40)
        poses.append(render.look_at(aim, distance, tilt, rng.uniform(0, 360), rng.uniform(-30, 30)))
    return poses


def _measure(
    frame: np.ndarray, method: str, calibrated: Camera, true: Camera, pose: Pose
) -> Measurement | str:
    """One method's measurement of a frame, or why the frame could not be measured."""
    settings = MeasureSettings(
        subpixel=method != "pixel contour",
        undistort=method != "no lens model",
        blur_correction=method != "no blur correction",
    )
    camera = true if method in {"true camera", "true pose"} else calibrated
    known_pose = pose if method == "true pose" else None
    try:
        return measure(frame, camera, SPEC, settings, known_pose)
    except GeometryError as error:
        return str(error)


def _rows(
    result: Measurement | str, method: str, condition: Condition, frame: str
) -> list[dict[str, Any]]:
    """One row per true size (measured, missed, or the frame failed), one per stray object."""
    base = {"method": method, "frame": frame, **asdict(condition)}
    if isinstance(result, str):
        return [{**base, "shape": i, "failed": result} for i in range(len(SHAPES))]
    rows: list[dict[str, Any]] = []
    unused = list(result.objects)
    for index, shape in enumerate(SHAPES):
        match = _nearest(shape, unused)
        if match is None:
            rows.append({**base, "shape": index, "missed": True})
            continue
        unused.remove(match)
        truth = sorted(shape.size_mm, reverse=True)
        for size, (measured, true) in enumerate(zip(match.size_mm, truth, strict=True)):
            rows.append(
                {
                    **base,
                    "shape": index,
                    "kind": shape.kind,
                    "size": size,
                    "true_mm": true,
                    "measured_mm": measured,
                    "error_mm": measured - true,
                    "residual_mm": match.residual_mm,
                }
            )
    rows += [{**base, "stray": m.kind, "centre_mm": list(m.centre_mm)} for m in unused]
    return rows


def _nearest(shape: render.Shape, found: list[Measured]) -> Measured | None:
    """The found object of the same kind nearest to `shape`, if it is near enough to be it."""
    best, best_distance = None, MATCH_MM
    for candidate in found:
        if candidate.kind != shape.kind:
            continue
        dx = candidate.centre_mm[0] - shape.centre_mm[0]
        dy = candidate.centre_mm[1] - shape.centre_mm[1]
        if (distance := float(np.hypot(dx, dy))) <= best_distance:
            best, best_distance = candidate, distance
    return best
