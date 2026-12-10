"""A checkpoint as ONNX, then FP16 or INT8 versions of that ONNX for TensorRT 11.

TensorRT 11 builds strongly typed networks only: it has no FP16 or INT8 builder flags and no
INT8 calibrator, so the precision has to be in the ONNX graph. FP16 comes from ModelOpt's
AutoCast, INT8 from ModelOpt's explicit quantisation (Q/DQ nodes with calibrated ranges).
Every ONNX file keeps a dynamic batch, so one engine serves a whole frame (batch 1) and its
tiles (one call for all of them).
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx

from edgeml.vision.contracts import VisionError
from edgeml.vision.ultra import YOLO

FLOAT16_MAX = float(np.finfo(np.float16).max)


def to_onnx(weights: Path, target: Path, imgsz: int, end2end: bool, max_det: int) -> Path:
    """FP32 ONNX with a dynamic batch; Ultralytics' exporter writes its metadata into it.

    `end2end` picks the head: the one-to-one head needs no NMS (Ultralytics' nms=False), the
    one-to-many head leaves NMS to the caller (nms=None). The one-to-one head's graph ends in a
    TopK that keeps `max_det` boxes, so an input must offer at least that many anchors.
    """
    produced = Path(
        YOLO(str(weights)).export(
            format="onnx",
            imgsz=imgsz,
            dynamic=True,
            simplify=True,
            nms=False if end2end else None,
            max_det=max_det,
            device="cpu",
        )
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(produced, target)
    return target


def metadata(path: Path) -> dict[str, str]:
    """The Ultralytics metadata of an exported ONNX file (names, stride, imgsz, ...)."""
    model = onnx.load(str(path), load_external_data=False)
    found = {p.key: p.value for p in model.metadata_props}
    if "names" not in found or "stride" not in found:
        raise VisionError(f"{path}: no Ultralytics metadata; was it exported by to_onnx?")
    return found


def head_pattern(path: Path) -> str:
    """A regex for the head's output convolutions: the layers INT8 hurts most.

    The head is the highest-numbered `/model.<i>/` block; its output convolutions are the bare
    `Conv` nodes, not those inside its `Conv` (conv + norm + activation) blocks.
    """
    graph = onnx.load(str(path), load_external_data=False).graph
    indices = [int(m[1]) for n in graph.node if (m := re.search(r"/model\.(\d+)/", n.name))]
    if not indices:
        raise VisionError(f"{path}: no /model.<i>/ node names; not an Ultralytics export")
    return rf".*/model\.{max(indices)}/((?!.*/conv/).*/Conv$|dfl/)"


@dataclass(frozen=True)
class Int8Settings:
    method: str  # "entropy" or "max": how ModelOpt turns observed activations into ranges
    keep_head_float: bool  # leave the head's output convolutions out of INT8

    def __post_init__(self) -> None:
        if self.method not in {"entropy", "max"}:
            raise VisionError(f"calibration method must be entropy or max, got {self.method}")


def to_fp16(source: Path, target: Path, sample: np.ndarray) -> Path:
    """Mixed FP16 with ModelOpt AutoCast; inputs and outputs stay FP32.

    AutoCast keeps a node in FP32 when its activations on `sample` exceed `data_max`. The limit is
    FP16's own maximum, so only values FP16 cannot hold keep a node in FP32. `sample` should be a
    real frame: noise inflates the early activations.
    """
    from modelopt.onnx.autocast import convert_to_mixed_precision

    converted = convert_to_mixed_precision(
        str(source),
        low_precision_type="fp16",
        data_max=FLOAT16_MAX,
        keep_io_types=True,
        calibration_data={_input_name(source): sample.astype(np.float32)},
    )
    onnx.save(_with_metadata(_without_shape_record(converted), source), str(target))
    return target


def _without_shape_record(model: onnx.ModelProto) -> onnx.ModelProto:
    """`model` without its record of intermediate tensor shapes; the runtimes infer their own.

    AutoCast records every dimension it cannot work out under the one name `unk`. ONNX Runtime
    reads one name as one size, so its memory planner handed the buffer of a (batch, 2, anchors)
    tensor to a (batch, 10, anchors) one and failed at run time.
    """
    del model.graph.value_info[:]
    return model


def to_int8(source: Path, target: Path, calibration: np.ndarray, settings: Int8Settings) -> Path:
    """Explicit INT8 quantisation with ModelOpt: Q/DQ nodes with ranges from `calibration`.

    Calibration runs on the CPU: ModelOpt's pinned onnxruntime-gpu can load a cuDNN other than
    the one torch loaded and crash the process, and the ranges do not depend on the device.
    Layers left in float run in FP16.
    """
    from modelopt.onnx.quantization import quantize

    if calibration.ndim != 4 or calibration.dtype != np.float32:
        raise VisionError(f"calibration must be float32 (N, 3, H, W), got {calibration.shape}")
    name = _input_name(source)
    batch_shape = "x".join(str(d) for d in (1, *calibration.shape[1:]))
    quantize(
        str(source),
        quantize_mode="int8",
        calibration_data={name: calibration},
        calibration_method=settings.method,
        calibration_eps=["cpu"],
        calibration_shapes=f"{name}:{batch_shape}",
        nodes_to_exclude=[head_pattern(source)] if settings.keep_head_float else None,
        high_precision_dtype="fp16",
        output_path=str(target),
        log_level="WARNING",
    )
    onnx.save(_with_metadata(onnx.load(str(target)), source), str(target))
    return target


def _with_metadata(model: onnx.ModelProto, source: Path) -> onnx.ModelProto:
    """`model` with `source`'s metadata: Ultralytics' class names, stride, image size and head.

    ModelOpt's FP16 and INT8 outputs drop it, and both the engine header and AutoBackend read it.
    """
    del model.metadata_props[:]
    for prop in onnx.load(str(source), load_external_data=False).metadata_props:
        model.metadata_props.add(key=prop.key, value=prop.value)
    return model


def count_ops(path: Path, op_type: str) -> int:
    graph = onnx.load(str(path), load_external_data=False).graph
    return sum(node.op_type == op_type for node in graph.node)


def _input_name(path: Path) -> str:
    graph = onnx.load(str(path), load_external_data=False).graph
    return str(graph.input[0].name)
