"""The GPU paths on a real GPU, with a tiny untrained model: TensorRT engines in FP32, FP16 and
INT8, and ONNX Runtime's CUDA provider, for both heads.

CI has no GPU, so these skip there; `make check-gpu` runs them on the desktop and fails instead
of skipping when the GPU or TensorRT is missing.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from edgeml.vision import export
from edgeml.vision.config import DetectorSettings
from edgeml.vision.runtimes import Detector
from edgeml.vision.ultra import YOLO

pytestmark = pytest.mark.gpu
SIZE = 64


def require_gpu() -> None:
    reason = None
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
        # edgeml.sensors.tfenv runs TensorFlow on the CPU by hiding every GPU from its process.
        reason = "the GPU is hidden in this process by TensorFlow's CPU-only set-up: make check-gpu"
    elif not torch.cuda.is_available():
        reason = "no CUDA device"
    else:
        try:
            import tensorrt  # noqa: F401
        except ImportError:
            reason = "TensorRT is not installed (uv sync --extra gpu)"
    if reason is None:
        return
    if os.environ.get("EDGEML_REQUIRE_GPU") == "1":
        pytest.fail(reason)
    pytest.skip(reason)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    require_gpu()
    root = tmp_path_factory.mktemp("gpu")
    weights = root / "tiny.pt"
    YOLO("yolo26n.yaml").save(str(weights))
    return weights, export.to_onnx(weights, root / "fp32.onnx", SIZE, end2end=False, max_det=50)


@pytest.fixture(scope="module")
def fp16(tiny: tuple[Path, Path]) -> Path:
    _, fp32 = tiny
    sample = np.random.default_rng(1).random((1, 3, SIZE, SIZE), dtype=np.float32)
    return export.to_fp16(fp32, fp32.with_name("fp16.onnx"), sample)


def frames(count: int = 3) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [rng.integers(0, 255, size=(SIZE, SIZE, 3), dtype=np.uint8) for _ in range(count)]


def build(onnx_file: Path) -> Path:
    from edgeml.vision import engine

    target = onnx_file.with_suffix(".engine")
    facts = engine.build(
        onnx_file, target, export.metadata(onnx_file), engine.Profile(SIZE, (1, 2, 4))
    )
    assert facts.engine_bytes > 0
    return target


def settings() -> DetectorSettings:
    return replace(DetectorSettings(imgsz=SIZE), max_batch=4, max_det=50)


def test_an_fp32_engine_matches_pytorch(tiny: tuple[Path, Path]) -> None:
    weights, fp32 = tiny
    engine_file = build(fp32)
    reference = Detector(weights, "0", settings()).detect(frames())
    found = Detector(engine_file, "0", settings()).detect(frames())
    for a, b in zip(reference, found, strict=True):
        top = min(len(a), len(b), 20)
        np.testing.assert_allclose(np.sort(a.scores)[-top:], np.sort(b.scores)[-top:], atol=2e-3)


def test_onnx_runtime_runs_on_cuda_and_matches_pytorch(tiny: tuple[Path, Path], fp16: Path) -> None:
    weights, fp32 = tiny
    reference = Detector(weights, "0", settings()).detect(frames(8))
    # Refused unless the CUDA provider really runs it: no quiet fallback to the CPU.
    found = Detector(fp32, "0", settings(), "CUDAExecutionProvider").detect(frames(8))
    for a, b in zip(reference, found, strict=True):
        top = min(len(a), len(b), 20)
        np.testing.assert_allclose(np.sort(a.scores)[-top:], np.sort(b.scores)[-top:], atol=2e-3)
    # The FP16 file is where ONNX Runtime's CUDA provider once failed: two full batches of four.
    half = Detector(fp16, "0", settings(), "CUDAExecutionProvider").detect(frames(8))
    assert len(half) == 8


def test_the_nms_free_head_runs_in_tensorrt_and_onnx_runtime_cuda(
    tiny: tuple[Path, Path],
) -> None:
    # The study picks the head from val scores, so the one-to-one head may reach the GPU too.
    weights, fp32_nms = tiny
    fp32 = export.to_onnx(weights, fp32_nms.with_name("e2e-fp32.onnx"), SIZE, True, max_det=50)
    sample = np.random.default_rng(1).random((8, 3, SIZE, SIZE), dtype=np.float32)
    fp16 = export.to_fp16(fp32, fp32.with_name("e2e-fp16.onnx"), sample[:1])
    int8 = export.to_int8(
        fp32,
        fp32.with_name("e2e-int8.onnx"),
        sample,
        export.Int8Settings("entropy", keep_head_float=True),
    )
    nms_free = replace(settings(), end2end=True)
    for onnx_file in (fp32, fp16, int8):
        assert len(Detector(build(onnx_file), "0", nms_free).detect(frames(8))) == 8
    found = Detector(fp16, "0", nms_free, "CUDAExecutionProvider").detect(frames(8))
    assert len(found) == 8


def test_fp16_and_int8_engines_build_and_run(tiny: tuple[Path, Path], fp16: Path) -> None:
    _, fp32 = tiny
    sample = np.random.default_rng(1).random((8, 3, SIZE, SIZE), dtype=np.float32)
    int8 = export.to_int8(
        fp32,
        fp32.with_name("int8.onnx"),
        sample,
        export.Int8Settings("entropy", keep_head_float=True),
    )
    assert export.count_ops(int8, "QuantizeLinear") > 0
    for onnx_file in (fp16, int8):
        found = Detector(build(onnx_file), "0", settings()).detect(frames())
        assert len(found) == 3
