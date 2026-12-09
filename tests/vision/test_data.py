"""VisDrone fetching and parsing, and the YOLO datasets written from it."""

from __future__ import annotations

import hashlib
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from edgeml.vision import visdrone, yolo_data
from edgeml.vision.config import SliceSettings
from edgeml.vision.contracts import VisionError

from vision_tree import make_archives, make_tree

COUNTS = {"train": 4, "val": 2, "test": 2}


@pytest.fixture
def archives(tmp_path: Path) -> dict[str, visdrone.Archive]:
    make_tree(tmp_path / "tree", COUNTS)
    return make_archives(tmp_path / "tree", tmp_path / "zips", COUNTS)


def test_fetch_unpacks_checks_and_is_idempotent(
    tmp_path: Path, archives: dict[str, visdrone.Archive]
) -> None:
    root = visdrone.fetch(tmp_path / "data", tmp_path / "zips", archives)
    assert sorted(p.name for p in root.iterdir()) == sorted(a.folder for a in archives.values())
    (tmp_path / "zips" / "VisDrone2019-DET-val.zip").unlink()  # the second call needs nothing
    assert visdrone.fetch(tmp_path / "data", tmp_path / "zips", archives) == root


def test_an_archive_with_the_wrong_hash_is_refused(
    tmp_path: Path, archives: dict[str, visdrone.Archive]
) -> None:
    bad = {**archives, "val": replace(archives["val"], sha256="0" * 64)}
    with pytest.raises(VisionError, match="SHA-256"):
        visdrone.fetch(tmp_path / "data", tmp_path / "zips", bad)
    assert not list((tmp_path / "data" / "downloads").glob("*.part"))


def test_a_member_escaping_its_folder_is_refused(
    tmp_path: Path, archives: dict[str, visdrone.Archive]
) -> None:
    evil = tmp_path / "zips" / "VisDrone2019-DET-val.zip"
    with zipfile.ZipFile(evil, "a") as zipped:
        zipped.writestr("VisDrone2019-DET-val/../../escaped.txt", "x")
    digest = hashlib.sha256(evil.read_bytes()).hexdigest()
    tampered = {**archives, "val": replace(archives["val"], sha256=digest)}
    with pytest.raises(VisionError, match="escapes"):
        visdrone.fetch(tmp_path / "data", tmp_path / "zips", tampered)


def test_parsing_follows_visdrone_and_the_toolkit() -> None:
    text = "10,20,30,40,1,4,0,0,\n0,0,50,50,0,0,0,0\n5,5,6,6,0,11,0,0\n7,7,0,6,1,4,0,0\n\n"
    truth, dropped = visdrone.parse_annotations(text, "img", 100, 80)
    np.testing.assert_array_equal(truth.boxes, [[10.0, 20, 40, 60]])
    np.testing.assert_array_equal(truth.classes, [3])  # category 4 (car) -> index 3
    np.testing.assert_array_equal(truth.ignore, [[0.0, 0, 50, 50]])
    assert dropped == 1  # the zero-width box; "others" is skipped without counting


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("1,2,3,4,1,4,0", "expected 8"),
        ("1,2,3,x,1,4,0,0", "invalid literal"),
        ("1,2,3,4,1,12,0,0", "category 12"),
    ],
)
def test_malformed_lines_name_the_file_and_line(line: str, message: str) -> None:
    with pytest.raises(VisionError, match=f"img:1: .*{message}"):
        visdrone.parse_annotations(line, "img", 100, 80)


def test_load_checks_the_image_count(tmp_path: Path, archives: dict[str, visdrone.Archive]) -> None:
    root = visdrone.fetch(tmp_path / "data", tmp_path / "zips", archives)
    split = visdrone.load(root, "train", archives)
    assert len(split.samples) == 4
    assert split.dropped_boxes == 4  # one zero-width box per image
    wrong = {**archives, "train": replace(archives["train"], images=5)}
    with pytest.raises(VisionError, match="4 images, the manifest expects 5"):
        visdrone.load(root, "train", wrong)
    with pytest.raises(VisionError, match="unknown split"):
        visdrone.load(root, "nope", archives)


def test_yolo_labels_are_normalised_centres_and_sizes() -> None:
    text = yolo_data.yolo_lines(np.array([[10.0, 20, 40, 60]]), np.array([3]), 100, 80)
    assert text == "3 0.250000 0.500000 0.300000 0.500000\n"


def test_full_and_sliced_datasets(tmp_path: Path, archives: dict[str, visdrone.Archive]) -> None:
    root = visdrone.fetch(tmp_path / "data", tmp_path / "zips", archives)
    splits = {s: visdrone.load(root, s, archives) for s in ("train", "val")}
    full = yolo_data.write_full(splits, tmp_path / "full")
    assert full.images == {"train": 4, "val": 2}
    assert (tmp_path / "full" / "images" / "train" / "train_0000.jpg").is_symlink()
    assert "names:\n  0: pedestrian" in full.yaml.read_text()
    tiles = yolo_data.write_slices(
        splits, tmp_path / "tiles", SliceSettings(tile=128, overlap=0.2), workers=1
    )
    # 320x256 frames in 128 px tiles sharing 25 px: 3 x 3 tiles, background tiles sampled.
    assert 0 < tiles.images["train"] <= 4 * 9
    assert tiles.boxes["train"] >= sum(len(s.truth.classes) for s in splits["train"].samples)
    label = next((tmp_path / "tiles" / "labels" / "train").glob("*.txt")).read_text()
    assert all(0 <= float(v) <= 1 for line in label.splitlines() for v in line.split()[1:])
    # Written once: the marker short-cuts a second call with the same settings.
    assert (
        yolo_data.write_slices(
            splits, tmp_path / "tiles", SliceSettings(tile=128, overlap=0.2), workers=1
        )
        == tiles
    )
