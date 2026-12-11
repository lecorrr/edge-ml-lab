"""Score one model file, run one way, in one mode, on one split: detections, AP and latency.

Detections are saved before scoring, so a rerun after an interruption loads them instead of
running the model again; the timing recorded with them is the one measured when they were made.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch

from edgeml.vision.config import DetectorSettings, Mode
from edgeml.vision.contracts import Detections, VisionError
from edgeml.vision.evaluate import Evaluation, evaluate
from edgeml.vision.quiet import Probe, wait_for_quiet
from edgeml.vision.runtimes import (
    Detector,
    Image,
    Timed,
    cuda_sync,
    predict,
    run_timed,
    warm_up,
)
from edgeml.vision.selection import Scored
from edgeml.vision.store import Paths, load_detections, save_detections
from edgeml.vision.visdrone import Sample


@dataclass(frozen=True)
class Variant:
    """A model file and how it is run."""

    key: str  # file-safe, e.g. "trt-int8-entropy-headfp16"
    label: str  # for the report, e.g. "TensorRT INT8 (entropy, head FP16)"
    file: Path
    device: str  # "cpu" or a CUDA index such as "0"
    backend: str  # "PyTorch", "ONNX Runtime CPU", "ONNX Runtime CUDA", "TensorRT"
    precision: str  # "FP32", "FP16", "INT8"
    provider: str | None = None  # the ONNX Runtime provider that must be active
    half: bool = False  # FP16 PyTorch


@dataclass(frozen=True)
class Bench:
    """Where variants are scored: a split's images, the detector settings, the study's files."""

    split: str
    samples: Sequence[Sample]
    settings: DetectorSettings
    warmup: int
    paths: Paths

    @property
    def head(self) -> str:
        return "e2e" if self.settings.end2end else "nms"


def score(variant: Variant, model: str, mode: Mode, bench: Bench) -> tuple[Scored, Evaluation]:
    key = f"{model}__{variant.key}-{bench.head}__{mode.name}"
    # A subset of a split gets its own folder, so its detections never pass for the whole split's.
    path = bench.paths.scored(f"{bench.split}-{len(bench.samples)}", key)
    if path.is_file():
        detections, meta = load_detections(path)
        if meta["images"] != len(bench.samples):
            raise VisionError(f"{path} holds {meta['images']} images, not {len(bench.samples)}")
    else:
        detections, meta = _run(variant, mode, bench)
        save_detections(path, detections, meta)
        gc.collect()  # the detectors are gone: give their GPU memory back
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    evaluation = evaluate([s.truth for s in bench.samples], detections)
    extra = {
        "label": variant.label,
        "backend": variant.backend,
        "precision": variant.precision,
        "head": "NMS-free" if bench.settings.end2end else "NMS",
        "device": meta["device"],
        # Files saved before this count existed hold none: the detections contract refused them.
        "crossed_boxes": int(meta.get("crossed_boxes", 0)),
        "machine": meta.get("machine"),  # how busy the CPU was; None for files saved before
    }
    variant_key = f"{variant.key}-{bench.head}"
    scored = Scored(
        key, model, variant_key, mode.name, evaluation.metrics(), meta["latency"], extra
    )
    return scored, evaluation


def _run(variant: Variant, mode: Mode, bench: Bench) -> tuple[list[Detections], dict[str, Any]]:
    settings = replace(bench.settings, half=variant.half)
    if variant.file.suffix != ".pt" and mode.frame_imgsz != settings.imgsz:
        raise VisionError(f"{variant.file.name} takes {settings.imgsz} px inputs, not {mode.name}")
    tiles = Detector(variant.file, variant.device, settings, variant.provider)
    frame = tiles
    if mode.frame_imgsz != settings.imgsz:
        frame = Detector(variant.file, variant.device, replace(settings, imgsz=mode.frame_imgsz))
    detectors = [tiles] if frame is tiles else [tiles, frame]
    images = [s.image for s in bench.samples]
    sync = cuda_sync(tiles.device)

    def infer(image: Image) -> Detections:
        return predict(image, mode, tiles, frame)

    warm_up([s.image for s in warmup_samples(bench.samples, bench.warmup)], infer, sync)
    # The warm-up frames are scored again in the timed pass: count their boxes there only.
    warmup_crossed = sum(d.crossed for d in detectors)
    timed, machine = timed_on_quiet_machine(images, infer, sync)
    meta = {
        "images": len(bench.samples),
        "latency": asdict(timed.latency),
        "variant": asdict(variant),
        "mode": asdict(mode),
        "settings": asdict(settings),
        "device": _device_name(tiles.device),
        "crossed_boxes": sum(d.crossed for d in detectors) - warmup_crossed,
        "machine": machine,
    }
    return timed.detections, meta


def warmup_samples(samples: Sequence[Sample], count: int) -> list[Sample]:
    """The first `count` samples and one more of each image size they leave out; none if 0.

    One image's tiles go in one batch, so every image size is its own input shape, and a
    backend's first call with a new shape (cuDNN's algorithm search, ONNX Runtime's memory
    plan) must not land in the timed pass.
    """
    if count == 0:
        return []
    chosen = list(samples[:count])
    sizes = {(s.truth.width, s.truth.height) for s in chosen}
    for sample in samples[count:]:
        size = (sample.truth.width, sample.truth.height)
        if size not in sizes:
            sizes.add(size)
            chosen.append(sample)
    return chosen


def timed_on_quiet_machine(
    images: Sequence[Path], infer: Callable[[Image], Detections], sync: Callable[[], None]
) -> tuple[Timed, dict[str, float | None]]:
    """`run_timed` once the machine is quiet, with how busy it was before and during."""
    quiet = wait_for_quiet()
    probe = Probe.start()
    timed = run_timed(images, infer, sync)
    return timed, {"waited_s": quiet.waited_s, "busy_before": quiet.busy_share, **probe.stop()}


def _device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return str(torch.cuda.get_device_name(device))
    return "cpu"
