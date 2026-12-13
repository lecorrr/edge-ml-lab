"""Validation and error paths of the vision package's small parts."""

from __future__ import annotations

import hashlib
import io
import urllib.request
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from edgeml.vision import config, export, report, store, timing, ultra
from edgeml.vision.contracts import Detections, Truth, VisionError
from edgeml.vision.runtimes import merge
from edgeml.vision.selection import Scored, fastest_within, most_accurate
from edgeml.vision.train import TrainSpec

BOX = np.array([[0.0, 0, 10, 10]])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"width": 0}, "image size"),
        ({"boxes": np.zeros((1, 3))}, r"shape \(N, 4\)"),
        ({"boxes": np.array([[0.0, 0, np.nan, 1]])}, "NaN"),
        ({"boxes": np.array([[5.0, 0, 1, 1]])}, "x2 < x1"),
        ({"classes": np.array([0, 1])}, "1 boxes but"),
        ({"classes": np.array([10])}, "class index"),
    ],
)
def test_truth_refuses_what_it_cannot_hold(change: dict[str, object], message: str) -> None:
    fields: dict[str, object] = {
        "image_id": "a",
        "width": 20,
        "height": 20,
        "boxes": BOX,
        "classes": np.array([0]),
        "ignore": np.zeros((0, 4)),
    }
    with pytest.raises(VisionError, match=message):
        Truth(**{**fields, **change})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("scores", "classes", "message"),
    [([0.5, 0.5], [0], "but"), ([1.5], [0], "within 0..1"), ([0.5], [12], "class index")],
)
def test_detections_refuse_bad_scores_and_classes(
    scores: list[float], classes: list[int], message: str
) -> None:
    with pytest.raises(VisionError, match=message):
        Detections(BOX, np.array(scores), np.array(classes))


def test_detections_select_and_length() -> None:
    found = Detections.of([[0, 0, 1, 1], [2, 2, 3, 3]], [0.9, 0.1], [1, 2])
    assert len(found.select(found.scores > 0.5)) == 1
    assert len(Detections.empty()) == 0


def test_merge_keeps_the_best_of_overlapping_boxes_per_class() -> None:
    a = Detections.of([[0, 0, 10, 10]], [0.9], [1])
    b = Detections.of([[1, 1, 10, 10], [0, 0, 10, 10]], [0.8, 0.7], [1, 2])
    merged = merge([a, b], iou=0.5)
    assert sorted(merged.scores.tolist()) == [0.7, 0.9]  # the class-2 box survives
    assert len(merge([], 0.5)) == 0
    assert len(merge([Detections.empty()], 0.5)) == 0


@pytest.mark.parametrize(("times", "message"), [([], "no timed"), ([1.0, 0.0], "positive")])
def test_latency_needs_real_measurements(times: list[float], message: str) -> None:
    with pytest.raises(VisionError, match=message):
        timing.summarize(times)


def test_latency_summary() -> None:
    latency = timing.summarize([10.0, 20.0, 30.0])
    assert latency.median_ms == 20.0
    assert latency.fps == 50.0


def row(key: str, ap: float, ms: float) -> Scored:
    return Scored(key, "m", "v", "x", {"ap": ap}, {"median_ms": ms})


def test_selection_rules() -> None:
    reference, fast_close, fast_far = row("ref", 30.0, 10.0), row("a", 29.5, 4.0), row("b", 25, 1)
    assert fastest_within([fast_close, fast_far], reference, 1.0) is fast_close
    assert fastest_within([fast_far], reference, 1.0) is reference
    assert most_accurate([fast_close, reference]) is reference
    assert most_accurate([row("x", 30.0, 9.0), reference]).key == "x"  # equal AP: faster wins
    with pytest.raises(VisionError, match="nothing to choose"):
        most_accurate([])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"fraction": 0.0}, "fraction"),
        ({"prune_ratio": 1.0}, "prune_ratio"),
        ({"engine_batches": (1, 2, 4)}, "largest batch"),
    ],
)
def test_study_settings_are_checked(change: dict[str, object], message: str) -> None:
    with pytest.raises(VisionError, match=message):
        replace(config.StudyConfig(), **change)  # type: ignore[arg-type]


def test_profiles_and_modes() -> None:
    assert config.PROFILES["full"]("0", 8).profile == "full"
    assert config.PROFILES["smoke"]("cpu", 2).val_images == 20
    with pytest.raises(VisionError, match="full_frame only"):
        config.Mode("x", full_frame=True)


@pytest.mark.parametrize(
    ("change", "message"),
    [({"augment": "x"}, "augment"), ({"epochs": 0}, "positive"), ({"fraction": 2.0}, "fraction")],
)
def test_train_spec_is_checked(change: dict[str, object], message: str) -> None:
    base = TrainSpec("r", Path("w.pt"), Path("d.yaml"), 640, 1, 8, 0)
    with pytest.raises(VisionError, match=message):
        replace(base, **change)  # type: ignore[arg-type]


def test_int8_settings_and_metadata_errors(tmp_path: Path) -> None:
    with pytest.raises(VisionError, match="entropy or max"):
        export.Int8Settings("percentile", keep_head_float=True)
    import onnx
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"], name="relu")],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    path = tmp_path / "plain.onnx"
    onnx.save(helper.make_model(graph), str(path))
    with pytest.raises(VisionError, match="no Ultralytics metadata"):
        export.metadata(path)
    with pytest.raises(VisionError, match="not an Ultralytics export"):
        export.head_pattern(path)
    with pytest.raises(VisionError, match="float32"):
        export.to_int8(
            path, tmp_path / "q.onnx", np.zeros((1, 3, 4)), export.Int8Settings("max", True)
        )


def test_damaged_detection_files_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "d.npz"
    np.savez(
        path,
        counts=np.array([2]),
        boxes=np.zeros((1, 4)),
        scores=np.zeros(1),
        classes=np.zeros(1),
        meta=np.array("{}"),
    )
    with pytest.raises(VisionError, match="damaged"):
        store.load_detections(path)


def test_detections_round_trip(tmp_path: Path) -> None:
    found = [Detections.of([[0, 0, 1, 1]], [0.5], [3]), Detections.empty()]
    store.save_detections(tmp_path / "x.npz", found, {"a": 1})
    loaded, meta = store.load_detections(tmp_path / "x.npz")
    assert meta == {"a": 1}
    assert [len(d) for d in loaded] == [1, 0]
    np.testing.assert_array_equal(loaded[0].boxes, found[0].boxes)


def test_loading_detections_keeps_one_copy_of_the_saved_arrays(tmp_path: Path) -> None:
    # Reading saved["boxes"] inside the per-frame loop decompressed the whole file once per frame,
    # and each frame kept its copy alive: rescoring test-dev's 1,610 frames ran out of memory.
    import tracemalloc

    rng = np.random.default_rng(0)
    frames, per_frame = 200, 50
    corners = rng.random((frames, per_frame, 2)) * 100
    boxes = np.concatenate([corners, corners + 10], axis=2)
    found = [Detections.of(b, rng.random(per_frame), np.zeros(per_frame)) for b in boxes]
    store.save_detections(tmp_path / "x.npz", found, {"images": frames})
    in_memory = frames * per_frame * (4 * 8 + 8 + 8)  # boxes, scores and classes as saved
    tracemalloc.start()
    loaded, _ = store.load_detections(tmp_path / "x.npz")
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert len(loaded) == frames
    np.testing.assert_array_equal(loaded[-1].boxes, found[-1].boxes)
    assert peak < 5 * in_memory


def test_report_writes_missing_numbers_as_na() -> None:
    assert report._f(float("nan")) == "n/a"
    assert report._f(None) == "n/a"


def test_report_names_the_runs_that_had_crossed_boxes() -> None:
    rows = [
        {"key": "a", "extra": {"crossed_boxes": 0}},
        {"key": "b", "extra": {"crossed_boxes": 7}},
        {"key": "c", "extra": {}},  # scored before the count existed
    ]
    note = report.crossed_note(rows)
    assert "`b` 7" in note
    assert "`a`" not in note
    assert "`c`" not in note
    assert report.crossed_note(rows[:1]) == ""


def test_report_lists_the_tiler_first_then_sahi_by_tiles_per_call() -> None:
    def row(ap: float, ms: float) -> dict[str, dict[str, float]]:
        return {
            "metrics": {"ap": ap, "ap50": ap + 10, "ap_small": ap - 5},
            "latency": {"median_ms": ms, "p99_ms": ms + 1},
        }

    rows = {
        "sahi-batch16": row(27.9, 35.2),
        "sahi-batch1": row(27.8, 61.0),
        "tiler": row(28.0, 15.8),
    }
    text = report.sahi_table({"images": 100, "rows": rows})
    assert text.index("tiler") < text.index("1 tile per call") < text.index("16 tiles per call")
    assert "| SAHI, 16 tiles per call | 27.9 | 37.9 | 22.9 | 35.2 | 36.2 |" in text


def test_report_gives_each_resampled_row_its_interval() -> None:
    rows = [{"key": "a", "metrics": {"ap": 23.4, "ap_small": 13.1}}]
    text = report.intervals_table(rows, {"a": {"ap": [22.0, 24.9], "ap_small": [12.0, 14.2]}})
    assert "| `a` | 23.4 | 22.0 to 24.9 | 13.1 | 12.0 to 14.2 |" in text


def test_pretrained_weights_are_checked_by_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(VisionError, match="no pinned weights"):
        ultra.pretrained("yolo99.pt", tmp_path)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(b"bad"))
    with pytest.raises(VisionError, match="SHA-256"):
        ultra.pretrained("yolo26n.pt", tmp_path)
    assert not list(tmp_path.iterdir())  # nothing half-downloaded stays


def test_pretrained_weights_already_present_are_reused(tmp_path: Path) -> None:
    body = b"weights"
    digest = hashlib.sha256(body).hexdigest()
    (tmp_path / "yolo26n.pt").write_bytes(body)
    pinned = {"yolo26n.pt": ultra.Pretrained("https://example.invalid/w.pt", digest)}
    original = dict(ultra.PRETRAINED)
    ultra.PRETRAINED.clear()
    ultra.PRETRAINED.update(pinned)
    try:
        assert ultra.pretrained("yolo26n.pt", tmp_path) == tmp_path / "yolo26n.pt"
    finally:
        ultra.PRETRAINED.clear()
        ultra.PRETRAINED.update(original)
