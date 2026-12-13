"""The whole vision study on a stand-in VisDrone, on the CPU: every stage runs and resumes.

One epoch on a few drawn images measures nothing; this proves the wiring. TensorRT and QAT need
CUDA, so their stages record why they were skipped.
"""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from edgeml.vision import config, export, study
from edgeml.vision.config import Fit, SliceSettings
from edgeml.vision.contracts import VisionError
from edgeml.vision.store import Paths, read_json
from edgeml.vision.ultra import YOLO

from vision_tree import make_archives, make_tree

COUNTS = {"train": 8, "val": 3, "test": 2}


def toy_config() -> config.StudyConfig:
    one = Fit(epochs=1, batch=4, imgsz=64, close_mosaic=0)
    return replace(
        config.smoke("cpu", 0),
        full=one,
        tiles=one,
        teacher=one,
        pruned=one,
        qat=replace(one, lr0=1e-4, warmup_epochs=0.0),
        fraction=1.0,
        slices=SliceSettings(tile=128),
        val_images=None,
        test_images=None,
        calibration_tiles=4,
        bootstrap=5,
        warmup=0,
        sahi_images=2,
    )


def toy_context(root: Path, settings: config.StudyConfig, log: list[str]) -> study.Context:
    if not (root / "zips").exists():
        make_tree(root / "tree", COUNTS)
    archives = make_archives(root / "tree", root / "zips", COUNTS)
    weights = {}
    for name, yaml in (("yolo26n.pt", "yolo26n.yaml"), ("yolo26s.pt", "yolo26s.yaml")):
        target = root / "weights" / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            YOLO(yaml).save(str(target))  # untrained: nothing is downloaded
        weights[name] = target
    paths = Paths(root / "data", root / "study")
    return study.Context(settings, paths, log.append, archives, root / "zips", weights)


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    root = tmp_path_factory.mktemp("vision")
    log: list[str] = []
    study.run_study(toy_context(root, toy_config(), log))
    return root, log


def stage(root: Path, name: str) -> dict:  # type: ignore[type-arg]
    return read_json(root / "study" / "stages" / f"{name}.json")  # type: ignore[no-any-return]


def test_every_stage_finishes_and_records_its_environment(finished: tuple[Path, list[str]]) -> None:
    root, log = finished
    for name in study.STAGES:
        record = stage(root, name)
        assert record["config"]["profile"] == "smoke"
        assert {"git", "versions", "machine"} <= set(record)
    assert stage(root, "engines")["result"]["skipped"].startswith("no CUDA")
    assert "SPPF" in stage(root, "qat")["result"]["skipped"]
    assert f"{study.STAGES[-1]}: finished" in log


def test_choices_come_from_val_and_name_trained_models(finished: tuple[Path, list[str]]) -> None:
    root, _ = finished
    modes = stage(root, "modes")["result"]
    assert modes["mode"] in config.MODES
    assert modes["student"] in {"n-tiles", "n-tiles-distilled"}
    assert all(row["key"].count("__") == 2 for row in modes["rows"])
    compare = stage(root, "compare")["result"]
    assert compare["deployed"] == compare["reference"]  # without a GPU nothing else may ship


def test_export_writes_fp32_fp16_and_int8_with_qdq(finished: tuple[Path, list[str]]) -> None:
    root, _ = finished
    facts = stage(root, "export")["result"]["facts"]
    assert facts["student"]["fp32"]["quantize_nodes"] == 0
    assert facts["student"]["int8-entropy-headfp16"]["quantize_nodes"] > 0
    assert set(facts) == {"student", "pruned"}  # no QAT model on a CPU
    files = stage(root, "export")["result"]["files"]["student"]
    reference = export.metadata(Path(files["fp32"]))
    for name in ("fp16", "int8-entropy-headfp16"):
        assert (
            export.metadata(Path(files[name])) == reference
        )  # ModelOpt drops it; export copies it


def test_exported_files_run_in_onnx_runtime_as_written(finished: tuple[Path, list[str]]) -> None:
    # With its graph optimisations off ONNX Runtime plans memory from the file's own shape record,
    # as its CUDA provider does for the FP16 file: a wrong record fails here as it did there.
    import onnxruntime

    root, _ = finished
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    for group in stage(root, "export")["result"]["files"].values():
        for path in group.values():
            size = ast.literal_eval(export.metadata(Path(path))["imgsz"])
            session = onnxruntime.InferenceSession(
                path, options, providers=["CPUExecutionProvider"]
            )
            batch = np.random.default_rng(0).random((4, 3, *size), dtype=np.float32)
            session.run(None, {session.get_inputs()[0].name: batch})


def test_pruning_shrinks_the_model_and_training_keeps_it_small(
    finished: tuple[Path, list[str]],
) -> None:
    root, _ = finished
    facts = stage(root, "prune")["result"]["facts"]
    assert facts["macs_after"] < facts["macs_before"]
    assert facts["params_after"] < facts["params_before"]
    pruned = YOLO(stage(root, "prune")["result"]["runs"]["n-pruned"]["weights"]).model
    assert sum(p.numel() for p in pruned.parameters()) < facts["params_before"]


def test_report_has_every_section(finished: tuple[Path, list[str]]) -> None:
    root, _ = finished
    text = (root / "study" / "report.md").read_text()
    for heading in (
        "## Data",
        "## Training runs",
        "## Inference modes",
        "## Backends",
        "## SAHI",
        "## Test-dev",
        "| Test-dev row |",
    ):
        assert heading in text


def test_a_rerun_skips_finished_stages(finished: tuple[Path, list[str]]) -> None:
    root, _ = finished
    log: list[str] = []
    study.run_study(toy_context(root, toy_config(), log))
    assert all(line.endswith("finished earlier") for line in log)


def test_other_settings_in_the_same_directory_are_refused(finished: tuple[Path, list[str]]) -> None:
    root, _ = finished
    changed = replace(toy_config(), prune_ratio=0.5)
    with pytest.raises(VisionError, match="started with other settings"):
        study.run_study(toy_context(root, changed, []))


def test_an_unknown_stage_is_refused(tmp_path: Path) -> None:
    with pytest.raises(VisionError, match="unknown stage"):
        study.run_study(toy_context(tmp_path, toy_config(), []), until="nope")


@pytest.mark.parametrize("end2end", [False, True])
def test_onnx_agrees_with_pytorch_for_either_head(
    finished: tuple[Path, list[str]], end2end: bool, tmp_path: Path
) -> None:
    import cv2
    import numpy as np

    from edgeml.vision.export import to_onnx
    from edgeml.vision.runtimes import Detector

    root, _ = finished
    weights = Path(stage(root, "train")["result"]["runs"]["n-tiles"]["weights"])
    # The export's own input size, as in the study: the NMS-free head's TopK keeps 500 boxes,
    # more than the anchors of a much smaller input.
    settings = replace(config.DetectorSettings(), end2end=end2end)
    onnx_file = to_onnx(weights, tmp_path / "fp32.onnx", settings.imgsz, end2end, settings.max_det)
    image = cv2.imread(str(next((root / "data" / "visdrone").rglob("val_0000.jpg"))))
    assert image is not None
    torch_found = Detector(weights, "cpu", settings).detect([image])[0]
    onnx_found = Detector(onnx_file, "cpu", settings, "CPUExecutionProvider").detect([image])[0]
    assert len(torch_found) == len(onnx_found)
    np.testing.assert_allclose(np.sort(torch_found.scores), np.sort(onnx_found.scores), atol=1e-4)


def test_a_detector_fails_loudly_instead_of_falling_back(finished: tuple[Path, list[str]]) -> None:
    from edgeml.vision.runtimes import Detector

    root, _ = finished
    fp32 = Path(stage(root, "export")["result"]["files"]["student"]["fp32"])
    head = bool(stage(root, "modes")["result"]["end2end"])
    settings = replace(config.DetectorSettings(imgsz=64), end2end=head)
    with pytest.raises(VisionError, match="not the requested CUDAExecutionProvider"):
        Detector(fp32, "cpu", settings, "CUDAExecutionProvider")
    with pytest.raises(VisionError, match="head, the settings ask for"):
        Detector(fp32, "cpu", replace(settings, end2end=not head))
    with pytest.raises(VisionError, match="no such model file"):
        Detector(root / "missing.onnx", "cpu", settings)


def test_a_finished_run_without_its_marker_is_not_trained_again(
    finished: tuple[Path, list[str]],
) -> None:
    import json

    from edgeml.vision.train import DONE, train

    root, _ = finished
    run = root / "study" / "train" / "n-full-default-aug"
    before = json.loads((run / DONE).read_text())
    weights_time = (run / "weights" / "best.pt").stat().st_mtime
    (run / DONE).unlink()  # as if the power went between the last epoch and the marker
    plan = study.training_plan(toy_context(root, toy_config(), []))
    result = train(next(s for s in plan if s.name == run.name), root / "study" / "train", "cpu")
    assert (result.weights, result.epochs) == (before["weights"], before["epochs"])
    assert (run / "weights" / "best.pt").stat().st_mtime == weights_time  # not retrained


def test_the_test_stage_holds_only_the_evaluations_it_compares(
    finished: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    # An evaluation holds every scored detection's matches at all ten IoU thresholds: until the
    # stage ends, only those that a comparison or an interval resamples may stay.
    import gc
    import weakref

    from edgeml.vision.bench import score
    from edgeml.vision.evaluate import Evaluation

    root, _ = finished
    evaluations: list[weakref.ref[Evaluation]] = []
    held: list[int] = []
    differences = study._differences

    def watched_score(*args: Any, **kwargs: Any) -> Any:
        scored, evaluation = score(*args, **kwargs)
        evaluations.append(weakref.ref(evaluation))
        return scored, evaluation

    def counting_differences(*args: Any, **kwargs: Any) -> Any:
        gc.collect()
        held.append(sum(ref() is not None for ref in evaluations))
        return differences(*args, **kwargs)

    monkeypatch.setattr(study, "score", watched_score)
    monkeypatch.setattr(study, "_differences", counting_differences)
    result = study.stage_test(toy_context(root, toy_config(), []))
    mode = config.MODES[stage(root, "modes")["result"]["mode"]]
    pairs = study._comparisons(mode, stage(root, "compare")["result"])
    compared = {key for pair in pairs.values() for key in pair}
    rows = {row["key"] for row in result["rows"]}
    assert len(rows) > len(compared & rows)  # the stage also scores models it does not compare
    assert held == [len(compared & rows)]


def test_keeping_every_evaluation_changes_no_test_result(
    finished: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    root, _ = finished
    context = toy_context(root, toy_config(), [])
    lean = study.stage_test(context)
    every = frozenset(row["key"] for row in lean["rows"])
    monkeypatch.setattr(study, "_resampled", lambda mode, choices: every)
    # As text, the way the stage record keeps it: a class absent from test scores NaN, never equal.
    assert json.dumps(study.stage_test(context), sort_keys=True) == json.dumps(lean, sort_keys=True)
