"""Both heads through the whole export, on the CPU: the FP32, FP16 and INT8 files run in ONNX
Runtime as written, and the detector reads them.

The study picks the head from the val scores, so either may reach the export; the GPU side of
the same files is in test_gpu.py.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import onnxruntime
import pytest

from edgeml.vision import export
from edgeml.vision.config import DetectorSettings
from edgeml.vision.runtimes import Detector
from edgeml.vision.ultra import YOLO

SIZE = 64  # 84 anchors: enough for the one-to-one head's TopK of `MAX_DET`
MAX_DET = 50


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    weights = tmp_path_factory.mktemp("heads") / "tiny.pt"
    YOLO("yolo26n.yaml").save(str(weights))
    return weights


def run_as_written(path: Path, batch: int) -> None:
    # Graph optimisations off: ONNX Runtime then plans memory from the file's own shape record.
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    images = np.random.default_rng(0).random((batch, 3, SIZE, SIZE), dtype=np.float32)
    session.run(None, {session.get_inputs()[0].name: images})


@pytest.mark.parametrize("end2end", [False, True], ids=["nms-head", "nms-free-head"])
def test_each_head_exports_to_fp32_fp16_and_int8_files_that_run(
    tiny: Path, tmp_path: Path, end2end: bool
) -> None:
    fp32 = export.to_onnx(tiny, tmp_path / "fp32.onnx", SIZE, end2end, MAX_DET)
    sample = np.random.default_rng(1).random((8, 3, SIZE, SIZE), dtype=np.float32)
    fp16 = export.to_fp16(fp32, tmp_path / "fp16.onnx", sample[:1])
    int8 = export.to_int8(
        fp32, tmp_path / "int8.onnx", sample, export.Int8Settings("entropy", keep_head_float=True)
    )
    for path in (fp32, fp16, int8):
        run_as_written(path, batch=4)
    settings = replace(DetectorSettings(imgsz=SIZE), end2end=end2end, max_det=MAX_DET, max_batch=4)
    frames = [np.zeros((SIZE, SIZE, 3), np.uint8)] * 6
    for path in (fp32, fp16):
        found = Detector(path, "cpu", settings, "CPUExecutionProvider").detect(frames)
        assert len(found) == len(frames)
