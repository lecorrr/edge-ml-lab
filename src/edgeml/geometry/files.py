"""Reading and writing the geometry track's files: photos, the printable sheet, the camera, and
pictures of a measurement."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from edgeml.geometry.board import sheet_image
from edgeml.geometry.contracts import BoardSpec, Camera, GeometryError
from edgeml.geometry.measure import Measurement, MeasureSettings

if TYPE_CHECKING:
    from edgeml.geometry.study import Examples

MM_PER_INCH = 25.4
GREEN, ORANGE, WHITE = (60, 170, 60), (0, 140, 255), (255, 255, 255)


def read_gray(path: Path) -> np.ndarray:
    """A photo as 8-bit grayscale; raises if it cannot be read."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise GeometryError(f"{path}: not a readable image")
    return image


def write_sheet(path: Path, spec: BoardSpec, px_per_mm: float) -> None:
    """The printable sheet as a PNG that carries its resolution, so it prints at actual size."""
    ok, encoded = cv2.imencode(".png", sheet_image(spec, px_per_mm))
    if not ok:
        raise GeometryError("PNG encoding failed")
    path.write_bytes(with_resolution(encoded.tobytes(), px_per_mm))


def with_resolution(png: bytes, px_per_mm: float) -> bytes:
    """`png` with a pHYs chunk (pixels per metre) right after its header chunk."""
    signature_and_header = 8 + 4 + 4 + 13 + 4
    if png[:8] != b"\x89PNG\r\n\x1a\n" or png[12:16] != b"IHDR":
        raise GeometryError("not a PNG")
    per_metre = round(px_per_mm * 1000)
    body = b"pHYs" + struct.pack(">IIB", per_metre, per_metre, 1)
    chunk = struct.pack(">I", 9) + body + struct.pack(">I", zlib.crc32(body))
    return png[:signature_and_header] + chunk + png[signature_and_header:]


def save_camera(path: Path, camera: Camera) -> None:
    path.write_text(json.dumps(camera.to_dict(), indent=2) + "\n")


def load_camera(path: Path) -> Camera:
    try:
        raw = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise GeometryError(f"{path}: not a camera file ({error})") from error
    if not isinstance(raw, dict):
        raise GeometryError(f"{path}: a camera file holds one JSON object")
    try:
        return Camera.from_dict(raw)
    except (KeyError, TypeError, ValueError) as error:
        raise GeometryError(f"{path}: {error}") from error


def annotate(measurement: Measurement, px_per_mm: float) -> np.ndarray:
    """The orthophoto in colour with each fitted shape drawn over it and its size written."""
    picture = cv2.cvtColor(measurement.orthophoto, cv2.COLOR_GRAY2BGR)
    area = measurement.area

    def to_px(x_mm: float, y_mm: float) -> tuple[float, float]:
        return (x_mm - area.x0) * px_per_mm - 0.5, (y_mm - area.y0) * px_per_mm - 0.5

    for found in measurement.objects:
        centre = to_px(*found.centre_mm)
        if found.kind == "circle":
            radius = found.size_mm[0] / 2 * px_per_mm
            cv2.circle(picture, _fixed(centre), round(radius * 16), GREEN, 2, cv2.LINE_AA, 4)
            text = f"D {found.size_mm[0]:.2f}"
        else:
            sides = (found.size_mm[0] * px_per_mm, found.size_mm[1] * px_per_mm)
            box = (centre, sides, found.extra.get("angle_deg", 0.0))
            corners = cv2.boxPoints(box)
            cv2.polylines(
                picture, [np.round(corners).astype(np.int32)], True, GREEN, 2, cv2.LINE_AA
            )
            text = f"{found.size_mm[0]:.2f} x {found.size_mm[1]:.2f}"
        _label(picture, text, (round(centre[0]), round(centre[1])))
    return picture


def _fixed(point: tuple[float, float]) -> tuple[int, int]:
    return round(point[0] * 16), round(point[1] * 16)  # 4 fractional bits, as cv2.circle's shift


def _label(picture: np.ndarray, text: str, at: tuple[int, int]) -> None:
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2
    (width, height), _ = cv2.getTextSize(text, font, scale, thickness)
    origin = (at[0] - width // 2, at[1] + height // 2)
    cv2.putText(picture, text, origin, font, scale, WHITE, thickness + 3, cv2.LINE_AA)
    cv2.putText(picture, text, origin, font, scale, ORANGE, thickness, cv2.LINE_AA)


def write_image(path: Path, image: np.ndarray) -> None:
    try:
        written = cv2.imwrite(str(path), image)
    except cv2.error as error:  # an extension OpenCV has no writer for
        raise GeometryError(f"{path}: could not write the image") from error
    if not written:
        raise GeometryError(f"{path}: could not write the image")


def save_study(
    directory: Path, record: dict[str, Any], summary: dict[str, Any], examples: Examples
) -> dict[str, str]:
    """The study's rows, record, report and example pictures; returns the artifacts by name."""
    from edgeml.geometry import report

    artifacts = {}
    rows_path = directory / "rows.jsonl"
    rows_path.write_text("".join(json.dumps(row) + "\n" for row in record["rows"]))
    artifacts["rows"] = str(rows_path)
    study_path = directory / "study.json"
    rest = {key: value for key, value in record.items() if key != "rows"}
    study_path.write_text(json.dumps(rest, indent=2) + "\n")
    artifacts["study"] = str(study_path)
    report_path = directory / "report.md"
    report_path.write_text(report.markdown(record, summary))
    artifacts["report"] = str(report_path)
    pictures = {"calibration-view.png": examples.calibration, "test-frame.png": examples.test}
    if examples.measured is not None:
        pictures["test-frame-measured.png"] = annotate(
            examples.measured, MeasureSettings().px_per_mm
        )
    for name, picture in pictures.items():
        write_image(directory / name, picture)
        artifacts[name] = str(directory / name)
    return artifacts
