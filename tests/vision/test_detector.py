"""The detector's post-processing on fixed model outputs: no model file, no GPU."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import torch

from edgeml.vision import runtimes, ultra
from edgeml.vision.bench import Bench, Variant, score
from edgeml.vision.config import MODES, DetectorSettings
from edgeml.vision.contracts import Truth, VisionError
from edgeml.vision.runtimes import Detector, without_crossed
from edgeml.vision.store import Paths
from edgeml.vision.visdrone import Sample

IMAGE = np.zeros((640, 640, 3), np.uint8)  # the model size: letterboxing and scaling change nothing
BOX = [90.0, 95.0, 110.0, 105.0]

# One-to-many head, two classes, one column per anchor: centre x, centre y, width, height, then a
# score per class. The second anchor's width is negative: its right side is left of its left side.
ONE_TO_MANY = torch.tensor(
    [[100.0, 300.0], [100.0, 300.0], [20.0, -4.0], [10.0, 10.0], [0.9, 0.8], [0.1, 0.1]]
)
# One-to-one head, one row per box: x1, y1, x2, y2, score, class. The second box's bottom is above
# its top.
ONE_TO_ONE = torch.tensor([[*BOX, 0.9, 0.0], [290.0, 305.0, 310.0, 295.0, 0.8, 1.0]])
HEADS = pytest.mark.parametrize(("output", "end2end"), [(ONE_TO_MANY, False), (ONE_TO_ONE, True)])


class FakeBackend:
    """Stands in for AutoBackend: every image of a batch gets the same output."""

    def __init__(self, output: torch.Tensor, end2end: bool) -> None:
        self.output, self.end2end = output, end2end
        self.fp16 = False
        self.device = torch.device("cpu")

    def __call__(self, batch: torch.Tensor) -> list[Any]:
        # A checkpoint's shape: the output, then the raw head tensors for the loss.
        return [self.output.expand(len(batch), *self.output.shape).clone(), {}]


def fake_detector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output: torch.Tensor, end2end: bool
) -> Detector:
    weights = tmp_path / "fake.onnx"
    weights.write_bytes(b"")
    backend = FakeBackend(output, end2end)
    monkeypatch.setattr(runtimes, "AutoBackend", lambda *_, **__: backend)
    return Detector(weights, "cpu", DetectorSettings(end2end=end2end))


@HEADS
def test_boxes_whose_sides_cross_are_removed_and_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output: torch.Tensor, end2end: bool
) -> None:
    detector = fake_detector(tmp_path, monkeypatch, output, end2end)
    found = detector.detect([IMAGE, IMAGE])
    for detections in found:
        np.testing.assert_allclose(detections.boxes, [BOX])
        np.testing.assert_allclose(detections.scores, [0.9])
        assert detections.classes.tolist() == [0]
    assert detector.crossed == 2  # one per image


@HEADS
@pytest.mark.parametrize("value", [torch.nan, torch.inf, -torch.inf])
def test_boxes_with_nan_or_infinite_sides_fail_loudly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    output: torch.Tensor,
    end2end: bool,
    value: float,
) -> None:
    broken = output.clone()
    if end2end:
        broken[0, 2] = value  # x2
    else:
        broken[2, 0] = value  # width
    with pytest.raises(VisionError, match="NaN or infinite"):
        fake_detector(tmp_path, monkeypatch, broken, end2end).detect([IMAGE])


@HEADS
def test_only_crossed_boxes_above_the_threshold_are_counted(
    output: torch.Tensor, end2end: bool
) -> None:
    faint, removed = output.clone(), output.clone()
    if end2end:
        faint[1, 4], removed[1, 4] = 0.0005, 0
    else:
        faint[4:, 1], removed[4:, 1] = 0.0005, 0
    cleaned, count = without_crossed(faint[None], conf=0.001, end2end=end2end)
    assert int(count) == 0
    assert torch.equal(cleaned[0], removed)  # its score is gone all the same; nothing else moved


@pytest.mark.parametrize(
    ("shape", "end2end"), [((2, 6), True), ((1, 300, 5), True), ((1, 4, 100), False)]
)
def test_an_output_of_another_shape_is_refused(shape: tuple[int, ...], end2end: bool) -> None:
    with pytest.raises(VisionError, match="the model returned"):
        without_crossed(torch.zeros(shape), conf=0.001, end2end=end2end)


def test_a_slow_nms_still_returns_every_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Clock:
        """Each reading 100 s later than the last: far past Ultralytics' default time limit."""

        def __init__(self) -> None:
            self.now = 0.0

        def time(self) -> float:
            self.now += 100
            return self.now

    nms_module = sys.modules[ultra.non_max_suppression.__module__]
    monkeypatch.setattr(nms_module, "time", Clock())
    found = fake_detector(tmp_path, monkeypatch, ONE_TO_MANY, end2end=False).detect([IMAGE] * 3)
    assert [len(d) for d in found] == [1, 1, 1]


def test_a_scored_run_counts_the_crossed_boxes_of_its_timed_pass_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    samples = []
    for name in ("a", "b", "c"):
        image = tmp_path / f"{name}.png"
        cv2.imwrite(str(image), IMAGE)
        truth = Truth(name, 640, 640, np.array([BOX]), np.array([0]), np.zeros((0, 4)))
        samples.append(Sample(image, truth))
    weights = fake_detector(tmp_path, monkeypatch, ONE_TO_MANY, end2end=False).name
    variant = Variant("fake", "Fake", tmp_path / weights, "cpu", "ONNX Runtime CPU", "FP32")
    paths = Paths(data=tmp_path / "data", study=tmp_path / "study")
    bench = Bench("val", samples, DetectorSettings(), warmup=2, paths=paths)
    scored, _ = score(variant, "m", MODES["full-640"], bench)
    assert scored.extra["crossed_boxes"] == 3  # one per image; the two warm-up frames not again
    reloaded, _ = score(variant, "m", MODES["full-640"], bench)  # from the saved detections
    assert reloaded.extra["crossed_boxes"] == 3


@pytest.mark.parametrize(
    ("suffix", "device", "loads"),
    [(".onnx", "0", True), (".onnx", "cpu", False), (".engine", "0", False)],
)
def test_onnx_on_a_gpu_loads_the_cuda_libraries_before_its_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str, device: str, loads: bool
) -> None:
    events: list[str] = []
    backend = FakeBackend(ONE_TO_MANY, end2end=False)

    def make_backend(*_: object, **__: object) -> FakeBackend:
        events.append("session")
        return backend

    monkeypatch.setattr(runtimes, "_load_cuda_libraries", lambda: events.append("cuda libraries"))
    monkeypatch.setattr(runtimes, "AutoBackend", make_backend)
    weights = tmp_path / f"fake{suffix}"
    weights.write_bytes(b"")
    Detector(weights, device, DetectorSettings())
    assert events == (["cuda libraries", "session"] if loads else ["session"])
