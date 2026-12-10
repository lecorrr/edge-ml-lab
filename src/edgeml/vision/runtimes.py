"""Running a detector: every backend gets the same tensor, and tiles go in batches.

PyTorch checkpoints, ONNX files (in ONNX Runtime) and TensorRT engines all load through
Ultralytics' AutoBackend. Each image is letterboxed to the model size with full padding: the
Ultralytics predictor pads PyTorch inputs only to a stride multiple and ONNX inputs fully, which
would give two backends different inputs and blame the difference on precision. Boxes whose sides
cross are removed (`without_crossed`), then Ultralytics' NMS and box scaling map the output back
to the image.
"""

from __future__ import annotations

import functools
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

from edgeml.vision.config import DetectorSettings, Mode
from edgeml.vision.contracts import Detections, VisionError
from edgeml.vision.tiling import to_image, windows
from edgeml.vision.timing import Latency, summarize
from edgeml.vision.ultra import AutoBackend, LetterBox, non_max_suppression, scale_boxes

Image = np.ndarray  # BGR, uint8, (H, W, 3), as OpenCV reads it


class Detector:
    """One model file on one device; `detect` takes any number of images."""

    def __init__(
        self, weights: Path, device: str, settings: DetectorSettings, provider: str | None = None
    ) -> None:
        if not weights.is_file():
            raise VisionError(f"{weights}: no such model file")
        if weights.suffix == ".onnx" and device != "cpu":
            _load_cuda_libraries()
        self.name = weights.name
        self.settings = settings
        self.backend = AutoBackend(
            str(weights),
            device=device,
            fp16=settings.half,
            fuse=True,
            verbose=False,
            end2end=settings.end2end if weights.suffix == ".pt" else None,
        )
        if weights.suffix == ".pt":
            # A checkpoint keeps the box limit it was trained with (300); an export bakes in the
            # one it was given. Both get the same, so the backends return the same boxes.
            self.backend.model.model[-1].max_det = settings.max_det
        if bool(self.backend.end2end) != settings.end2end:
            raise VisionError(
                f"{weights.name} runs the {'NMS-free' if self.backend.end2end else 'NMS'} head,"
                f" the settings ask for the {'NMS-free' if settings.end2end else 'NMS'} one"
            )
        if provider is not None:
            _require_provider(self.backend, provider)
        self.letterbox = LetterBox((settings.imgsz, settings.imgsz), auto=False)
        self.device = self.backend.device
        # Kept on the device, so counting adds no wait for the GPU inside the timed path.
        self._crossed = torch.zeros((), dtype=torch.long, device=self.device)

    @property
    def crossed(self) -> int:
        """Boxes removed so far because their sides crossed: those that scored above `conf`."""
        return int(self._crossed)

    def detect(self, images: Sequence[Image]) -> list[Detections]:
        found: list[Detections] = []
        step = self.settings.max_batch
        for start in range(0, len(images), step):
            found.extend(self._detect_batch(images[start : start + step]))
        return found

    def _detect_batch(self, images: Sequence[Image]) -> list[Detections]:
        s = self.settings
        batch = np.stack([self.letterbox(image=image) for image in images])
        tensor = torch.from_numpy(batch[..., ::-1].transpose(0, 3, 1, 2).copy()).to(self.device)
        tensor = (tensor.half() if self.backend.fp16 else tensor.float()) / 255
        end2end = bool(self.backend.end2end)
        with torch.inference_mode():
            raw = self.backend(tensor)
            # A checkpoint returns (output, raw head tensors); an export returns the output alone.
            output = raw[0] if isinstance(raw, list | tuple) else raw
            output, crossed = without_crossed(output, s.conf, end2end)
            self._crossed = self._crossed + crossed
            kept = non_max_suppression(
                output,
                s.conf,
                s.iou,
                max_det=s.max_det,
                end2end=end2end,
                # The default gives up after 2 s plus 50 ms per image and returns no boxes for
                # the rest of the batch, with only a warning: a slow run would score empty images.
                max_time_img=math.inf,
            )
        result = []
        for image, found in zip(images, kept, strict=True):
            rows = found.float().cpu()
            # Checked before scaling, whose clipping to the image would turn infinity into an edge.
            if not torch.isfinite(rows[:, :4]).all():
                raise VisionError(f"{self.name}: a box with NaN or infinite sides; an overflow?")
            boxes = scale_boxes((s.imgsz, s.imgsz), rows[:, :4].clone(), image.shape[:2])
            result.append(
                Detections.of(boxes.numpy(), rows[:, 4].clamp(0, 1).numpy(), rows[:, 5].numpy())
            )
        return result


def without_crossed(
    output: torch.Tensor, conf: float, end2end: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """`output` with a score of 0 for every box whose sides cross, and how many scored above `conf`.

    YOLO26 regresses a box's four side distances directly (no DFL), and only anchors matched to an
    object get a box loss, so a weak anchor can put a box's right side left of its left side. Such
    a box covers nothing. Ultralytics would report it, SAHI drops it after NMS; here it goes before
    NMS, as torchvision's detectors remove empty boxes, so it takes no place in `max_det`. A box
    with NaN or infinite sides is not a weak anchor but an overflow: it is left for the detector
    to refuse.

    One-to-many head: (batch, 4 + classes, anchors), rows centre x, centre y, width, height, then
    class scores. One-to-one head: (batch, boxes, 6), columns x1, y1, x2, y2, score, class.
    """
    if output.ndim != 3 or output.shape[-1 if end2end else 1] < (6 if end2end else 5):
        head = "(batch, boxes, 6)" if end2end else "(batch, 4 + classes, anchors)"
        raise VisionError(f"the model returned {tuple(output.shape)}, not {head}")
    if end2end:
        finite = torch.isfinite(output[..., :4]).all(-1)
        crossed = (output[..., 2] <= output[..., 0]) | (output[..., 3] <= output[..., 1])
        best = output[..., 4]
        crossed &= finite
        scores = output[..., 4:5].masked_fill(crossed[..., None], 0)
        cleaned = torch.cat([output[..., :4], scores, output[..., 5:]], dim=-1)
    else:
        finite = torch.isfinite(output[:, :4]).all(1)
        crossed = (output[:, 2] <= 0) | (output[:, 3] <= 0)
        best = output[:, 4:].amax(1)
        crossed &= finite
        scores = output[:, 4:].masked_fill(crossed[:, None], 0)
        cleaned = torch.cat([output[:, :4], scores], dim=1)
    return cleaned, (crossed & (best > conf)).sum()


@functools.cache
def _load_cuda_libraries() -> None:
    """Load the CUDA libraries ONNX Runtime's CUDA provider links against, from the pip packages.

    Torch loads only the ones it uses itself. Without cuRAND the provider cannot load, and ONNX
    Runtime falls back to the CPU, which `_require_provider` turns into an error.
    """
    import onnxruntime

    onnxruntime.preload_dlls(cuda=True, cudnn=True, msvc=False)


def _require_provider(backend: AutoBackend, provider: str) -> None:
    """ONNX Runtime falls back to the CPU with only a warning; here that is an error."""
    session = getattr(backend, "session", None)
    if session is None:
        raise VisionError(f"{provider} requested, but this model does not run in ONNX Runtime")
    active = session.get_providers()[0]
    if active != provider:
        raise VisionError(
            f"ONNX Runtime runs on {active}, not the requested {provider} (with a GPU asked for,"
            " its log above says what it could not load)"
        )


def predict(image: Image, mode: Mode, tiles: Detector, frame: Detector) -> Detections:
    """Detections for one frame; `tiles` runs the tiles, `frame` the whole frame."""
    if mode.tile is None:
        return frame.detect([image])[0]
    height, width = image.shape[:2]
    grid = windows(width, height, mode.tile, mode.overlap)
    crops = [image[y0:y1, x0:x1] for x0, y0, x1, y1 in grid]
    parts = [
        to_image(found, window) for found, window in zip(tiles.detect(crops), grid, strict=True)
    ]
    if mode.full_frame:
        parts.append(frame.detect([image])[0])
    return merge(parts, mode.merge_iou)


def merge(parts: Sequence[Detections], iou: float) -> Detections:
    """Union of overlapping predictions: class-aware NMS, highest score first."""
    if not parts:
        return Detections.empty()
    boxes = np.concatenate([p.boxes for p in parts])
    scores = np.concatenate([p.scores for p in parts])
    classes = np.concatenate([p.classes for p in parts])
    if boxes.shape[0] == 0:
        return Detections.empty()
    keep = torchvision.ops.batched_nms(
        torch.from_numpy(boxes), torch.from_numpy(scores), torch.from_numpy(classes), iou
    ).numpy()
    return Detections(boxes[keep], scores[keep], classes[keep])


@dataclass(frozen=True)
class Timed:
    detections: list[Detections]
    latency: Latency  # per frame, from decoded pixels to detections


def warm_up(
    images: Sequence[Path], infer: Callable[[Image], Detections], sync: Callable[[], None]
) -> None:
    """Run `images` once, untimed, so lazy initialisation is not measured by `run_timed`."""
    for path in images:
        infer(_read(path))
    sync()


def run_timed(
    images: Sequence[Path],
    infer: Callable[[Image], Detections],
    sync: Callable[[], None],
    clock: Callable[[], float] = time.perf_counter,
) -> Timed:
    """Detections for every image, and the time each took once decoded; `warm_up` goes first.

    Decoding the JPEG is left out: a camera pipeline hands over decoded frames.
    """
    found, times_ms = [], []
    for path in images:
        image = _read(path)
        sync()
        started = clock()
        found.append(infer(image))
        sync()
        times_ms.append(1000 * (clock() - started))
    return Timed(found, summarize(times_ms))


def _read(path: Path) -> Image:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise VisionError(f"{path}: not a readable image")
    return image


def cuda_sync(device: torch.device) -> Callable[[], None]:
    """A function that waits for the GPU's queued work, so a clock reading covers it."""
    if device.type == "cuda":
        return lambda: torch.cuda.synchronize(device)
    return lambda: None
