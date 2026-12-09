"""VisDrone2019-DET: download, verify and parse.

VisDrone's licence allows academic use only, so it is never committed: the archives are fetched
from Ultralytics' mirror at run time and accepted only if each matches the SHA-256 recorded in
visdrone_manifest.json.

An annotation line is `left,top,width,height,score,category,truncation,occlusion` in pixels.
Category 0 marks an ignored region, 1-10 the scored classes, 11 "others", which no class
covers and the toolkit never scores; boxes of zero width or height are dropped and counted.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np
from PIL import Image

from edgeml.vision.contracts import CLASSES, Truth, VisionError

DOWNLOAD_TIMEOUT_S = 120
CHUNK_BYTES = 1 << 20
IGNORED_REGION, OTHERS = 0, 11
FIELDS = 8


@dataclass(frozen=True)
class Archive:
    split: str
    folder: str
    url: str
    sha256: str
    bytes: int
    images: int

    @property
    def file_name(self) -> str:
        return self.folder + ".zip"


def manifest() -> dict[str, Archive]:
    text = resources.files("edgeml.vision").joinpath("visdrone_manifest.json").read_text()
    return {raw["split"]: Archive(**raw) for raw in json.loads(text)["archives"]}


@dataclass(frozen=True)
class Sample:
    image: Path
    truth: Truth


@dataclass(frozen=True)
class Split:
    name: str
    samples: list[Sample]
    dropped_boxes: int  # zero width or height


def fetch(
    destination: Path, source: Path | None = None, archives: dict[str, Archive] | None = None
) -> Path:
    """Unpack every split under destination/visdrone; archives come from `source` or the mirror."""
    root = destination / "visdrone"
    for archive in (archives or manifest()).values():
        folder = root / archive.folder
        marker = folder / ".complete"
        if marker.is_file() and marker.read_text().strip() == archive.sha256:
            continue
        zipped = destination / "downloads" / archive.file_name
        if not (zipped.is_file() and _sha256(zipped) == archive.sha256):
            origin = str(source / archive.file_name) if source is not None else archive.url
            _download(origin, zipped, archive.sha256)
        _extract(zipped, root, archive.folder)
        marker.write_text(archive.sha256 + "\n")
    return root


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _download(origin: str, target: Path, expected: str) -> None:
    """Stream to a .part file, check the hash, then rename: an interrupted run leaves no archive."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    if Path(origin).is_file():
        shutil.copyfile(origin, partial)
    elif origin.startswith("https://"):
        with (
            urllib.request.urlopen(origin, timeout=DOWNLOAD_TIMEOUT_S) as response,  # noqa: S310
            partial.open("wb") as out,
        ):
            shutil.copyfileobj(response, out, CHUNK_BYTES)
    else:
        raise VisionError(f"{origin}: neither a local file nor an HTTPS URL")
    actual = _sha256(partial)
    if actual != expected:
        partial.unlink()
        raise VisionError(f"{origin}: SHA-256 {actual}, the manifest expects {expected}")
    partial.rename(target)


def _extract(zipped: Path, root: Path, folder: str) -> None:
    """Unpack `folder` only, refusing members that would land outside it."""
    staging = root / (folder + ".part")
    shutil.rmtree(staging, ignore_errors=True)
    with zipfile.ZipFile(zipped) as archive:
        for member in archive.infolist():
            parts = Path(member.filename).parts
            if member.is_dir() or not parts or parts[0] != folder:
                continue
            target = (staging / Path(*parts[1:])).resolve()
            if not target.is_relative_to(staging.resolve()):
                raise VisionError(f"{zipped.name}: member {member.filename} escapes the folder")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, CHUNK_BYTES)
    shutil.rmtree(root / folder, ignore_errors=True)
    staging.rename(root / folder)


def parse_annotations(text: str, image_id: str, width: int, height: int) -> tuple[Truth, int]:
    """One annotation file as Truth, and how many zero-size boxes it dropped."""
    boxes, classes, ignore = [], [], []
    dropped = 0
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        values = _fields(line, f"{image_id}:{number}")
        left, top, w, h, category = values[0], values[1], values[2], values[3], values[5]
        if category == OTHERS:
            continue
        if w <= 0 or h <= 0:
            dropped += 1
            continue
        box = [left, top, left + w, top + h]
        if category == IGNORED_REGION:
            ignore.append(box)
        else:
            boxes.append(box)
            classes.append(category - 1)
    truth = Truth(
        image_id,
        width,
        height,
        np.array(boxes, dtype=np.float64).reshape(-1, 4),
        np.array(classes, dtype=np.int64),
        np.array(ignore, dtype=np.float64).reshape(-1, 4),
    )
    return truth, dropped


def _fields(line: str, where: str) -> list[int]:
    # 34 lines of the train split end with a comma.
    raw = line.strip().rstrip(",").split(",")
    if len(raw) != FIELDS:
        raise VisionError(f"{where}: expected {FIELDS} comma-separated fields, got {len(raw)}")
    try:
        values = [int(v) for v in raw]
    except ValueError as error:
        raise VisionError(f"{where}: {error}") from error
    if not 0 <= values[5] <= len(CLASSES) + 1:
        raise VisionError(f"{where}: category {values[5]} is not 0..{len(CLASSES) + 1}")
    return values


def load(root: Path, split: str, archives: dict[str, Archive] | None = None) -> Split:
    """A split's images in file-name order, each with its truth."""
    known = archives or manifest()
    archive = known.get(split)
    if archive is None:
        raise VisionError(f"unknown split {split!r}; expected one of {sorted(known)}")
    folder = root / archive.folder
    images = sorted((folder / "images").glob("*.jpg"))
    if len(images) != archive.images:
        raise VisionError(f"{folder}: {len(images)} images, the manifest expects {archive.images}")
    samples, dropped = [], 0
    for image in images:
        annotation = folder / "annotations" / (image.stem + ".txt")
        with Image.open(image) as opened:
            width, height = opened.size
        truth, lost = parse_annotations(annotation.read_text(), image.stem, width, height)
        samples.append(Sample(image, truth))
        dropped += lost
    return Split(split, samples, dropped)
