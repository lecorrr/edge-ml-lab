"""A small stand-in for VisDrone: the same folders and annotation format, a few drawn images."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import cv2
import numpy as np

from edgeml.vision.visdrone import Archive

FOLDERS = {
    "train": "VisDrone2019-DET-train",
    "val": "VisDrone2019-DET-val",
    "test": "VisDrone2019-DET-test-dev",
}
# Class index -> BGR colour of its drawn objects. Distinct colours make the toy task learnable.
COLOURS = {0: (40, 200, 40), 3: (40, 40, 220), 9: (220, 120, 30)}


def draw_image(rng: np.random.Generator, width: int, height: int) -> tuple[np.ndarray, list[str]]:
    image = np.full((height, width, 3), 90, dtype=np.uint8)
    image += rng.integers(0, 20, size=image.shape, dtype=np.uint8)
    lines = []
    for _ in range(int(rng.integers(3, 8))):
        cls = int(rng.choice(list(COLOURS)))
        w, h = (int(v) for v in rng.integers(10, 40, size=2))
        x, y = int(rng.integers(0, width - w)), int(rng.integers(0, height - h))
        cv2.rectangle(image, (x, y), (x + w, y + h), COLOURS[cls], thickness=-1)
        lines.append(f"{x},{y},{w},{h},1,{cls + 1},0,0")
    # One ignored region, one "others" box, a zero-width box and a trailing comma, as in VisDrone.
    lines.append(f"{width - 30},{height - 30},25,25,0,0,0,0")
    lines.append("5,5,6,6,0,11,0,0")
    lines.append("7,7,0,6,1,4,0,0")
    lines[0] += ","
    return image, lines


def make_tree(root: Path, counts: dict[str, int], size: tuple[int, int] = (320, 256)) -> None:
    rng = np.random.default_rng(0)
    for split, count in counts.items():
        folder = root / FOLDERS[split]
        (folder / "images").mkdir(parents=True)
        (folder / "annotations").mkdir(parents=True)
        for i in range(count):
            image, lines = draw_image(rng, *size)
            stem = f"{split}_{i:04d}"
            cv2.imwrite(str(folder / "images" / f"{stem}.jpg"), image)
            (folder / "annotations" / f"{stem}.txt").write_text("\n".join(lines) + "\n")


def make_archives(tree: Path, out: Path, counts: dict[str, int]) -> dict[str, Archive]:
    """Zip each split folder as VisDrone ships it and describe the zips like the manifest does."""
    out.mkdir(parents=True, exist_ok=True)
    archives = {}
    for split, count in counts.items():
        folder = FOLDERS[split]
        target = out / f"{folder}.zip"
        with zipfile.ZipFile(target, "w") as zipped:
            for path in sorted((tree / folder).rglob("*")):
                zipped.write(path, path.relative_to(tree).as_posix())
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        archives[split] = Archive(
            split, folder, "https://example.invalid/x.zip", digest, target.stat().st_size, count
        )
    return archives
