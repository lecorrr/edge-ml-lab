"""The package's only way to import Ultralytics; these settings must precede its first import.

- No installing at run time: Ultralytics pip-installs packages it finds missing or too old,
  which would quietly change the environment uv.lock describes. Off, a missing package fails.
- Offline: no telemetry, and no download anyone did not ask for. Weights come from `pretrained`,
  pinned by hash.

Also: the COCO-pretrained checkpoints the study starts from.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from edgeml.vision.contracts import VisionError

# None means the import is blocked (as tests do), not that Ultralytics is loaded.
if sys.modules.get("ultralytics") is not None:
    raise RuntimeError(
        "Ultralytics was imported before edgeml.vision.ultra, so its settings cannot take"
        " effect; import Ultralytics through edgeml.vision.ultra"
    )
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_OFFLINE"] = "true"

import ultralytics
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes

__all__ = [
    "PRETRAINED",
    "YOLO",
    "AutoBackend",
    "DetectionTrainer",
    "LetterBox",
    "non_max_suppression",
    "pretrained",
    "scale_boxes",
    "ultralytics",
]

DOWNLOAD_TIMEOUT_S = 120


@dataclass(frozen=True)
class Pretrained:
    url: str
    sha256: str


# COCO-pretrained YOLO26 from Ultralytics' release v8.4.0.
PRETRAINED = {
    "yolo26n.pt": Pretrained(
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt",
        "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",
    ),
    "yolo26s.pt": Pretrained(
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt",
        "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b",
    ),
}


def pretrained(name: str, cache: Path) -> Path:
    """A pinned checkpoint, downloaded once into `cache` and accepted only by its hash."""
    entry = PRETRAINED.get(name)
    if entry is None:
        raise VisionError(f"no pinned weights called {name!r}; known: {sorted(PRETRAINED)}")
    target = cache / name
    if target.is_file() and _sha256(target) == entry.sha256:
        return target
    cache.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(name + ".part")
    with (
        urllib.request.urlopen(entry.url, timeout=DOWNLOAD_TIMEOUT_S) as response,  # noqa: S310
        partial.open("wb") as out,
    ):
        shutil.copyfileobj(response, out)
    actual = _sha256(partial)
    if actual != entry.sha256:
        partial.unlink()
        raise VisionError(f"{entry.url}: SHA-256 {actual}, expected {entry.sha256}")
    partial.rename(target)
    return target


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
