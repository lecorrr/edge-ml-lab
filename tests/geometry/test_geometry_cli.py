"""The geometry commands, end to end on files: sheet, calibrate, measure, study."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest
from geometry_scene import overhead, photo

from edgeml.cli import main
from edgeml.geometry import files, study
from edgeml.geometry.contracts import GeometryError


def test_the_sheet_prints_at_its_own_resolution(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "sheet.png"
    assert main(["geometry", "sheet", "--out", str(target), "--px-per-mm", "8"]) == 0
    data = target.read_bytes()
    at = data.index(b"pHYs")
    assert struct.unpack(">IIB", data[at + 4 : at + 13]) == (8000, 8000, 1)
    assert files.read_gray(target).shape == (2376, 1680)
    assert "175 mm wide" in capsys.readouterr().out


def test_calibrate_then_measure_from_photos_on_disk(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rng = np.random.default_rng(5)
    poses = study.calibration_poses(study.GeometryStudyConfig(calibration_views=10), rng)
    names = []
    for index, pose in enumerate(poses):
        names.append(str(tmp_path / f"view-{index}.png"))
        cv2.imwrite(names[-1], photo(pose, seed=index))
    camera_file = tmp_path / "camera.json"
    assert main(["geometry", "calibrate", *names, "--out", str(camera_file)]) == 0
    assert "10 of 10 photos used" in capsys.readouterr().out
    shot = tmp_path / "objects.png"
    cv2.imwrite(str(shot), photo(overhead(tilt_deg=15.0), seed=99))
    pictures = tmp_path / "measured"
    argv = [
        "geometry",
        "measure",
        str(shot),
        "--camera",
        str(camera_file),
        "--annotate",
        str(pictures),
    ]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "5 objects, pose from 24 board corners" in out
    assert "rectangle 85.6" in out
    assert "circle, diameter 12.0" in out
    picture = cv2.imread(str(pictures / "objects-measured.png"))
    assert picture is not None
    assert picture.ndim == 3


def test_a_rescaled_print_and_a_thickness_change_the_sizes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    camera_file = tmp_path / "camera.json"
    files.save_camera(camera_file, study.true_camera(0.75))
    shot = tmp_path / "objects.png"
    cv2.imwrite(str(shot), photo(overhead(), seed=7))

    def card_length(*extra: str) -> float:
        assert main(["geometry", "measure", str(shot), "--camera", str(camera_file), *extra]) == 0
        largest = capsys.readouterr().out.splitlines()[1]  # objects come largest first
        return float(largest.split("rectangle ")[1].split(" x ")[0])

    nominal = card_length()
    assert nominal == pytest.approx(85.6, abs=0.05)
    assert card_length("--board-width-mm", "173.25") == pytest.approx(nominal * 0.99, rel=2e-4)
    assert card_length("--thickness", "3.8") == pytest.approx(nominal * (380 - 3.8) / 380, rel=2e-3)


def test_a_failure_is_one_line_and_exit_code_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shot = tmp_path / "objects.png"
    cv2.imwrite(str(shot), np.zeros((10, 10), np.uint8))
    assert main(["geometry", "measure", str(shot), "--camera", str(tmp_path / "none.json")]) == 1
    assert "not a camera file" in capsys.readouterr().err


def test_bad_numbers_are_refused_before_anything_runs(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        main(["geometry", "measure", "x.png", "--thickness", "-1"])
    assert stop.value.code == 2
    assert "must be 0 or more" in capsys.readouterr().err


def test_the_smoke_study_records_a_run(tmp_path: Path) -> None:
    assert main(["geometry", "study", "--profile", "smoke", "--runs", str(tmp_path)]) == 0
    (run,) = tmp_path.iterdir()
    record = json.loads((run / "record.json").read_text())
    assert record["config"]["camera_scale"] == 0.75
    full = record["metrics"]["full"]
    assert full["missed"] == 0
    assert full["p95_abs_mm"] < 0.05
    report = (run / "report.md").read_text()
    assert "## Error budget" in report
    rows = [json.loads(line) for line in (run / "rows.jsonl").read_text().splitlines()]
    assert {row["method"] for row in rows} == set(study.METHODS)
    for name in ("calibration-view.png", "test-frame.png", "test-frame-measured.png"):
        assert (run / name).is_file()


def test_files_refuse_what_they_cannot_read(tmp_path: Path) -> None:
    junk = tmp_path / "junk.json"
    for text, message in (("{", "not a camera file"), ("[1]", "one JSON object"), ("{}", "matrix")):
        junk.write_text(text)
        with pytest.raises(GeometryError, match=message):
            files.load_camera(junk)
    with pytest.raises(GeometryError, match="not a readable image"):
        files.read_gray(junk)
    with pytest.raises(GeometryError, match="not a PNG"):
        files.with_resolution(b"GIF89a" + bytes(40), 8.0)
    for target in (tmp_path / "picture.unknown", tmp_path / "missing" / "picture.png"):
        with pytest.raises(GeometryError, match="could not write"):
            files.write_image(target, np.zeros((4, 4), np.uint8))
