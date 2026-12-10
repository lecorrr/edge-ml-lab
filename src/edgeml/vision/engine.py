"""TensorRT engines from ONNX. Needs an NVIDIA GPU and TensorRT 11 (the `gpu` extra).

The network is strongly typed, as TensorRT 11 requires, so each layer runs in the precision its
ONNX graph gives it (see export.py). The optimisation profile fixes the image size and lets the
batch vary, so one engine runs a whole frame or all of a frame's tiles in one call. The engine
file starts with Ultralytics' header (a 4-byte length, then JSON metadata), which AutoBackend
reads; the rest is TensorRT's serialised engine.

An engine belongs to the GPU and the TensorRT version that built it: build it again on the
target (a Jetson, another card), never copy it. Its header also records the SHA-256 of the ONNX
file it came from, so a study that resumes after a power cut or a new export rebuilds exactly the
engines whose source changed.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from edgeml.vision.contracts import VisionError

MIN_TENSORRT_MAJOR = 11
SOURCE_KEY = "onnx_sha256"  # header key: the ONNX file the engine was built from


@dataclass(frozen=True)
class Profile:
    """The input shapes an engine accepts: square images of `imgsz`, batches min..max."""

    imgsz: int = 640
    batches: tuple[int, int, int] = (1, 8, 16)  # min, the size to optimise for, max
    workspace_gib: float = 4.0

    def __post_init__(self) -> None:
        low, best, high = self.batches
        if not 1 <= low <= best <= high:
            raise VisionError(f"batch profile must satisfy 1 <= min <= opt <= max: {self.batches}")


@dataclass(frozen=True)
class EngineFacts:
    engine_bytes: int
    build_seconds: float
    tensorrt: str
    batches: tuple[int, int, int]  # the profile's min, optimum and max batch


def build(
    onnx_file: Path, engine_file: Path, metadata: dict[str, str], profile: Profile
) -> EngineFacts:
    import tensorrt as trt

    major = int(trt.__version__.split(".", 1)[0])
    if major < MIN_TENSORRT_MAJOR:
        raise VisionError(f"TensorRT {trt.__version__}: this project needs 11 or newer")
    low, best, high = profile.batches
    imgsz = profile.imgsz
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_file)):
        errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise VisionError(f"{onnx_file}: TensorRT could not parse it: {errors}")
    config = builder.create_builder_config()
    workspace = int(profile.workspace_gib * (1 << 30))
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace)
    shapes = builder.create_optimization_profile()
    name = network.get_input(0).name
    shapes.set_shape(name, (low, 3, imgsz, imgsz), (best, 3, imgsz, imgsz), (high, 3, imgsz, imgsz))
    config.add_optimization_profile(shapes)
    started = time.monotonic()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise VisionError(f"{onnx_file}: TensorRT failed to build an engine; see its log above")
    seconds = time.monotonic() - started
    save(engine_file, metadata, onnx_file, serialized)
    return EngineFacts(serialized.nbytes, round(seconds, 1), trt.__version__, profile.batches)


def save(engine_file: Path, metadata: dict[str, str], onnx_file: Path, serialized: Any) -> None:
    """Write the engine file: Ultralytics' header with the source's hash added, then the engine."""
    header = json.dumps({**metadata, SOURCE_KEY: sha256(onnx_file)}).encode()
    length = len(header).to_bytes(4, byteorder="little", signed=True)
    write_atomically(engine_file, [length, header, serialized])


def is_current(engine_file: Path, onnx_file: Path) -> bool:
    """Whether `engine_file` exists, is whole, and was built from `onnx_file` as it is now."""
    try:
        with engine_file.open("rb") as f:
            length = int.from_bytes(f.read(4), byteorder="little", signed=True)
            header = json.loads(f.read(length)) if length > 0 else None
    except (OSError, ValueError):
        return False
    return isinstance(header, dict) and header.get(SOURCE_KEY) == sha256(onnx_file)


def write_atomically(path: Path, parts: Sequence[Any]) -> None:
    """Write `parts` to `path` so that a power cut leaves the old file or the new one, never half
    of one: into a neighbour first, flushed to disk, then renamed over `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    try:
        with partial.open("wb") as out:
            for part in parts:
                out.write(part)
            out.flush()
            os.fsync(out.fileno())
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()
