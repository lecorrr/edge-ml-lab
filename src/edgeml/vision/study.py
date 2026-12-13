"""The vision study: its stages in order, each one resumable.

data -> train -> modes -> prune -> qat -> export -> engines -> compare -> sahi -> test -> report

Every choice (inference mode, head, student, deployed variant) is made on VisDrone's val split;
test-dev is scored once, in the `test` stage, after all of them. A stage's record in
<study>/stages/ marks it finished, and a rerun continues from the first unfinished stage.
"""

from __future__ import annotations

import json
import platform
from collections.abc import Callable, Collection, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from edgeml import runs
from edgeml.vision import export, quiet, report, ultra, visdrone, yolo_data
from edgeml.vision.bench import Bench, Variant, score, timed_on_quiet_machine, warmup_samples
from edgeml.vision.boxes import areas
from edgeml.vision.config import MODES, Fit, Mode, StudyConfig
from edgeml.vision.contracts import VisionError
from edgeml.vision.evaluate import Evaluation, paired_difference
from edgeml.vision.prune import prune_checkpoint
from edgeml.vision.selection import Scored, fastest_within, most_accurate
from edgeml.vision.store import Paths, read_json, write_json
from edgeml.vision.train import TrainSpec, train_in_own_process

STAGES = (
    "data",
    "train",
    "modes",
    "prune",
    "qat",
    "export",
    "engines",
    "compare",
    "sahi",
    "test",
    "report",
)
CPU_ONNX = "CPUExecutionProvider"
CUDA_ONNX = "CUDAExecutionProvider"
QAT_NEEDS_CUDA = (
    "QAT is calibrated on CUDA only: on a CPU, Ultralytics' SPPF pools through F.max_pool2d"
    " instead of its MaxPool2d module, so that module's quantizer never sees data and the"
    " Q/DQ export refuses the uncalibrated range"
)
FULL_FRAME_BASELINE = "n-full-s0__pt-fp32-nms__full-640"
Job = tuple[str, Variant, Mode]  # trained run, how it runs, inference mode


@dataclass
class Context:
    config: StudyConfig
    paths: Paths
    log: Callable[[str], None]
    # Tests swap in a small stand-in dataset and untrained starting weights.
    archives: dict[str, visdrone.Archive] | None = None
    source: Path | None = None
    starting_weights: dict[str, Path] | None = None
    _splits: dict[str, visdrone.Split] = field(default_factory=dict)

    @property
    def gpu(self) -> bool:
        return self.config.device != "cpu" and torch.cuda.is_available()

    @property
    def device(self) -> str:
        return self.config.device if self.gpu else "cpu"

    def pretrained(self, name: str) -> Path:
        if self.starting_weights is not None:
            return self.starting_weights[name]
        return ultra.pretrained(name, self.paths.weights)

    def result(self, stage: str) -> dict[str, Any]:
        path = self.paths.stage(stage)
        if not path.is_file():
            raise VisionError(f"stage {stage} has not run; run the study from the start")
        value: dict[str, Any] = read_json(path)["result"]
        return value

    def split(self, name: str) -> visdrone.Split:
        if name not in self._splits:
            root = self.paths.data / "visdrone"
            self._splits[name] = visdrone.load(root, name, self.archives)
        return self._splits[name]

    def bench(self, split: str, end2end: bool, limit: int | None) -> Bench:
        """All images of a split, or `limit` of them spread evenly over its file order."""
        samples = self.split(split).samples
        if limit is not None and limit < len(samples):
            picks = np.linspace(0, len(samples) - 1, limit).round().astype(int)
            samples = [samples[i] for i in picks]
        settings = replace(self.config.detector, end2end=end2end)
        return Bench(split, samples, settings, self.config.warmup, self.paths)

    def weights(self, run: str) -> Path:
        """best.pt of a finished training run, from whichever stage trained it."""
        for stage in ("train", "prune", "qat"):
            path = self.paths.stage(stage)
            if path.is_file():
                done = read_json(path)["result"].get("runs", {})
                if run in done:
                    return Path(done[run]["weights"])
        raise VisionError(f"no trained model called {run}")

    def pytorch(self, run: str) -> Variant:
        return Variant("pt-fp32", "PyTorch FP32", self.weights(run), self.device, "PyTorch", "FP32")


def run_study(context: Context, until: str | None = None) -> None:
    if until is not None and until not in STAGES:
        raise VisionError(f"unknown stage {until!r}; stages: {', '.join(STAGES)}")
    for name in STAGES:
        path = context.paths.stage(name)
        if path.is_file():
            _check_same_config(context, read_json(path), name)
            context.log(f"{name}: finished earlier")
        else:
            context.log(f"{name}: starting")
            started = _now()
            result = STAGE_RUNNERS[name](context)
            write_json(path, _record(context, name, started, result))
            context.log(f"{name}: finished")
        if name == until:
            return


def _check_same_config(context: Context, record: dict[str, Any], name: str) -> None:
    if _comparable(asdict(context.config)) != _comparable(record["config"]):
        raise VisionError(
            f"{context.paths.study} was started with other settings (see stage {name}); "
            "use another study directory, or delete this one to start over"
        )


def _comparable(config: dict[str, Any]) -> dict[str, Any]:
    """The settings that change results; the worker count does not."""
    plain: dict[str, Any] = json.loads(json.dumps(config, default=str))
    plain.pop("workers", None)
    return plain


def _record(context: Context, name: str, started: str, result: Any) -> dict[str, Any]:
    return {
        "stage": name,
        "started": started,
        "finished": _now(),
        "git": runs.git_state(),
        "versions": runs.versions(),
        "machine": _machine(),
        "config": asdict(context.config),
        "result": result,
    }


def _machine() -> dict[str, Any]:
    found: dict[str, Any] = {"platform": platform.platform(), "python": platform.python_version()}
    if torch.cuda.is_available():
        found["gpu"] = torch.cuda.get_device_name(0)
        found["cuda"] = torch.version.cuda
        try:
            import pynvml

            pynvml.nvmlInit()
            found["driver"] = pynvml.nvmlSystemGetDriverVersion()
        except (ImportError, OSError, RuntimeError) as error:
            found["driver"] = f"unknown ({error})"
    return found


def _now() -> str:
    return datetime.now(tz=UTC).isoformat(timespec="seconds")


def _scored(
    context: Context, bench: Bench, jobs: Sequence[Job], keep: Collection[str] = frozenset()
) -> tuple[list[Scored], dict[str, Evaluation]]:
    """Score each job once, in order; a job that repeats an earlier one is not scored again.

    Every job gets a row; only the keys in `keep` also keep their evaluation, since one holds
    every scored detection's matches at all ten IoU thresholds.
    """
    rows: dict[str, Scored] = {}
    kept: dict[str, Evaluation] = {}
    for model, variant, mode in jobs:
        scored, evaluation = score(variant, model, mode, bench)
        if scored.key not in rows:
            rows[scored.key] = scored
            if scored.key in keep:
                kept[scored.key] = evaluation
            crossed = scored.extra["crossed_boxes"]
            context.log(
                f"{bench.split} {scored.key}: AP {scored.ap:.2f},"
                f" AP small {scored.metrics['ap_small']:.2f}, {scored.median_ms:.1f} ms per frame"
                + (f", {crossed} boxes with crossed sides removed" if crossed else "")
                + (", timed on a busy machine" if quiet.busy(scored.extra["machine"]) else "")
            )
        del evaluation  # gone before the next job builds its own
    return list(rows.values()), kept


# Stage: data -----------------------------------------------------------------------------------


def stage_data(context: Context) -> dict[str, Any]:
    root = visdrone.fetch(context.paths.data, context.source, context.archives)
    splits = {s: visdrone.load(root, s, context.archives) for s in ("train", "val", "test")}
    context._splits.update(splits)
    trainable = {name: splits[name] for name in ("train", "val")}
    out, cut = context.paths.visdrone_yolo, context.config.slices
    full = yolo_data.write_full(trainable, out / "full")
    workers = max(1, context.config.workers)
    tiles = yolo_data.write_slices(trainable, out / f"tiles{cut.tile}", cut, workers, context.log)
    return {
        "full_yaml": str(full.yaml),
        "tiles_yaml": str(tiles.yaml),
        "splits": {name: _split_facts(split) for name, split in splits.items()},
        "tiles": {"images": tiles.images, "boxes": tiles.boxes, "background": tiles.background},
    }


def _split_facts(split: visdrone.Split) -> dict[str, Any]:
    sizes = np.concatenate([areas(s.truth.boxes) for s in split.samples])
    return {
        "images": len(split.samples),
        "objects": int(sizes.size),
        "small_share": round(float((sizes < 32**2).mean()), 4),
        "ignored_regions": sum(int(s.truth.ignore.shape[0]) for s in split.samples),
        "dropped_zero_size": split.dropped_boxes,
    }


# Stage: train ----------------------------------------------------------------------------------


def _spec(context: Context, name: str, start: Path, data: Path, fit: Fit, **more: Any) -> TrainSpec:
    c = context.config
    return TrainSpec(
        name,
        start,
        data,
        fit.imgsz,
        fit.epochs,
        fit.batch,
        more.pop("seed", 0),
        lr0=fit.lr0,
        warmup_epochs=fit.warmup_epochs,
        close_mosaic=fit.close_mosaic,
        fraction=c.fraction,
        workers=c.workers,
        **more,
    )


def training_plan(context: Context) -> list[TrainSpec]:
    """The trained models, in order: the teacher before its student."""
    c, data = context.config, context.result("data")
    nano, small = context.pretrained("yolo26n.pt"), context.pretrained("yolo26s.pt")
    full, tiles = Path(data["full_yaml"]), Path(data["tiles_yaml"])
    plan = [_spec(context, f"n-full-s{seed}", nano, full, c.full, seed=seed) for seed in c.seeds]
    plan.append(_spec(context, "n-full-default-aug", nano, full, c.full, augment="default"))
    plan.append(_spec(context, "n-tiles", nano, tiles, c.tiles))
    plan.append(_spec(context, "s-tiles", small, tiles, c.teacher))
    teacher = context.paths.train / "s-tiles" / "weights" / "best.pt"
    plan.append(_spec(context, "n-tiles-distilled", nano, tiles, c.tiles, teacher=teacher))
    return plan


def stage_train(context: Context) -> dict[str, Any]:
    results = {}
    for spec in training_plan(context):
        context.log(f"train {spec.name}: {spec.epochs} epochs on {spec.data.parent.name}")
        results[spec.name] = asdict(train_in_own_process(spec, context.paths.train, context.device))
    return {"runs": results}


# Stage: modes ----------------------------------------------------------------------------------


def stage_modes(context: Context) -> dict[str, Any]:
    """Mode, student and head for deployment, each chosen by val AP."""
    c, pt = context.config, context.pytorch
    bench = context.bench("val", end2end=False, limit=c.val_images)
    jobs: list[Job] = [(f"n-full-s{s}", pt(f"n-full-s{s}"), MODES["full-640"]) for s in c.seeds]
    jobs.append(("n-full-default-aug", pt("n-full-default-aug"), MODES["full-640"]))
    jobs.append(("n-full-s0", pt("n-full-s0"), MODES["full-1280"]))
    tile_modes = ("full-640", "tiles-640", "tiles-640+full")
    jobs += [("n-tiles", pt("n-tiles"), MODES[m]) for m in tile_modes]
    rows, _ = _scored(context, bench, jobs)
    mode = most_accurate([r for r in rows if r.model == "n-tiles"]).mode
    rivals = [(m, pt(m), MODES[mode]) for m in ("s-tiles", "n-tiles-distilled")]
    rows += _scored(context, bench, rivals)[0]
    students = [r for r in rows if r.mode == mode and r.model in {"n-tiles", "n-tiles-distilled"}]
    with_nms = most_accurate(students)
    nms_free_bench = context.bench("val", end2end=True, limit=c.val_images)
    job = (with_nms.model, pt(with_nms.model), MODES[mode])
    (nms_free,), _ = _scored(context, nms_free_bench, [job])
    rows.append(nms_free)
    end2end = most_accurate([with_nms, nms_free]) is nms_free
    return {
        "rows": [asdict(r) for r in rows],
        "mode": mode,
        "student": with_nms.model,
        "end2end": end2end,
    }


# Stages: prune and qat -------------------------------------------------------------------------


def stage_prune(context: Context) -> dict[str, Any]:
    c = context.config
    start = context.paths.variants / "n-pruned" / "pruned-start.pt"
    student = context.weights(context.result("modes")["student"])
    facts = prune_checkpoint(student, start, c.prune_ratio, c.pruned.imgsz)
    context.log(f"pruned {c.prune_ratio:.0%}: {facts.macs_before:,} -> {facts.macs_after:,} MACs")
    tiles = Path(context.result("data")["tiles_yaml"])
    spec = _spec(context, "n-pruned", start, tiles, c.pruned, keep_architecture=True)
    result = train_in_own_process(spec, context.paths.train, context.device)
    return {"facts": asdict(facts), "runs": {"n-pruned": asdict(result)}}


def stage_qat(context: Context) -> dict[str, Any]:
    if not context.gpu:
        return {"skipped": QAT_NEEDS_CUDA, "runs": {}}
    return _train_qat(context)  # pragma: no cover (needs CUDA)


def _train_qat(context: Context) -> dict[str, Any]:  # pragma: no cover (needs CUDA)
    student = context.weights(context.result("modes")["student"])
    tiles = Path(context.result("data")["tiles_yaml"])
    spec = _spec(context, "n-qat", student, tiles, context.config.qat, qat=True)
    return {
        "runs": {"n-qat": asdict(train_in_own_process(spec, context.paths.train, context.device))}
    }


# Stage: export ---------------------------------------------------------------------------------

INT8_PTQ = {
    "int8-entropy-headfp16": export.Int8Settings("entropy", keep_head_float=True),
    "int8-entropy-allint8": export.Int8Settings("entropy", keep_head_float=False),
    "int8-max-headfp16": export.Int8Settings("max", keep_head_float=True),
    "int8-max-allint8": export.Int8Settings("max", keep_head_float=False),
}
DEFAULT_PTQ = "int8-entropy-headfp16"


def stage_export(context: Context) -> dict[str, Any]:
    modes = context.result("modes")
    end2end, detector = bool(modes["end2end"]), context.config.detector
    runs_by_role = {"student": modes["student"], "pruned": "n-pruned"}
    if "skipped" not in context.result("qat"):
        runs_by_role["qat"] = "n-qat"
    files: dict[str, dict[str, Path]] = {}
    for role, run in runs_by_role.items():
        target = context.paths.variants / run / "fp32.onnx"
        weights = context.weights(run)
        onnx_file = export.to_onnx(weights, target, detector.imgsz, end2end, detector.max_det)
        files[role] = {"fp32": onnx_file}
    calibration = _calibration(context)
    for role in ("student", "pruned"):
        fp32 = files[role]["fp32"]
        files[role]["fp16"] = export.to_fp16(fp32, fp32.with_name("fp16.onnx"), calibration[:1])
    smoke = context.config.profile == "smoke"
    student_ptq = {DEFAULT_PTQ: INT8_PTQ[DEFAULT_PTQ]} if smoke else INT8_PTQ
    for role, variants in (
        ("student", student_ptq),
        ("pruned", {DEFAULT_PTQ: INT8_PTQ[DEFAULT_PTQ]}),
    ):
        fp32 = files[role]["fp32"]
        for name, settings in variants.items():
            target = fp32.with_name(f"{name}.onnx")
            files[role][name] = export.to_int8(fp32, target, calibration, settings)
    if "qat" in files:
        files["qat"]["int8-qat"] = files["qat"].pop("fp32")  # its Q/DQ nodes come from training
    return {
        "files": {role: {k: str(v) for k, v in group.items()} for role, group in files.items()},
        "facts": {role: {k: _onnx_facts(v) for k, v in g.items()} for role, g in files.items()},
        "calibration_tiles": int(calibration.shape[0]),
    }


def _onnx_facts(path: Path) -> dict[str, int]:
    return {
        "bytes": path.stat().st_size,
        "quantize_nodes": export.count_ops(path, "QuantizeLinear"),
    }


def _calibration(context: Context) -> np.ndarray:
    """Training tiles, letterboxed exactly as the detector does, as a float32 NCHW batch."""
    folder = Path(context.result("data")["tiles_yaml"]).parent / "images" / "train"
    tiles = sorted(folder.glob("*.jpg"))
    count = min(context.config.calibration_tiles, len(tiles))
    picks = sorted(np.random.default_rng(0).choice(len(tiles), size=count, replace=False))
    size = context.config.detector.imgsz
    letterbox = ultra.LetterBox((size, size), auto=False)
    batch = np.empty((count, 3, size, size), dtype=np.float32)
    for i, pick in enumerate(picks):
        image = cv2.imread(str(tiles[pick]), cv2.IMREAD_COLOR)
        if image is None:
            raise VisionError(f"{tiles[pick]}: unreadable calibration tile")
        batch[i] = letterbox(image=image)[..., ::-1].transpose(2, 0, 1) / 255.0
    return batch


# Stage: engines --------------------------------------------------------------------------------


def stage_engines(context: Context) -> dict[str, Any]:
    if not context.gpu:
        return {"skipped": "no CUDA device: TensorRT engines are built and run on the GPU only"}
    return _build_engines(context)  # pragma: no cover (needs CUDA)


def _build_engines(context: Context) -> dict[str, Any]:  # pragma: no cover (needs CUDA)
    from edgeml.vision import engine

    c = context.config
    profile = engine.Profile(c.detector.imgsz, c.engine_batches)
    built: dict[str, dict[str, Any]] = {}
    for role, group in context.result("export")["files"].items():
        meta = export.metadata(Path(group.get("fp32", group.get("int8-qat", ""))))
        for name, onnx_file in group.items():
            target = Path(onnx_file).with_suffix(".engine")
            if engine.is_current(target, Path(onnx_file)):  # built before a power cut or a stop
                built[f"{role}/{name}"] = {"engine_bytes": target.stat().st_size}
                continue
            context.log(f"engine {role}/{name}: building")
            built[f"{role}/{name}"] = asdict(engine.build(Path(onnx_file), target, meta, profile))
    return {"engines": built}


# Stage: compare --------------------------------------------------------------------------------


def deployment_variants(context: Context) -> list[tuple[str, Variant]]:
    """Every way the student, the pruned and the QAT model run on this machine."""
    student, files = context.result("modes")["student"], context.result("export")["files"]
    fp32 = Path(files["student"]["fp32"])
    found = [
        (student, context.pytorch(student)),
        (
            student,
            Variant(
                "ort-cpu-fp32",
                "ONNX Runtime CPU FP32",
                fp32,
                "cpu",
                "ONNX Runtime CPU",
                "FP32",
                CPU_ONNX,
            ),
        ),
        ("n-pruned", context.pytorch("n-pruned")),
    ]
    if not context.gpu:
        return found
    return found + _gpu_variants(context, student, files)  # pragma: no cover (needs CUDA)


def _gpu_variants(
    context: Context, student: str, files: dict[str, dict[str, str]]
) -> list[tuple[str, Variant]]:  # pragma: no cover (needs CUDA)
    fp32 = Path(files["student"]["fp32"])
    dev, weights, fp16 = context.device, context.weights(student), Path(files["student"]["fp16"])
    found = [
        (student, Variant("pt-fp16", "PyTorch FP16", weights, dev, "PyTorch", "FP16", half=True)),
        (
            student,
            Variant(
                "ort-cuda-fp32",
                "ONNX Runtime CUDA FP32",
                fp32,
                dev,
                "ONNX Runtime CUDA",
                "FP32",
                CUDA_ONNX,
            ),
        ),
        (
            student,
            Variant(
                "ort-cuda-fp16",
                "ONNX Runtime CUDA FP16",
                fp16,
                dev,
                "ONNX Runtime CUDA",
                "FP16",
                CUDA_ONNX,
            ),
        ),
    ]
    runs_by_role = {"student": student, "pruned": "n-pruned", "qat": "n-qat"}
    for role, group in files.items():
        for name, onnx_file in group.items():
            precision = "INT8" if name.startswith("int8") else name.upper()
            label = f"TensorRT {precision}" + (f" ({name[5:]})" if precision == "INT8" else "")
            engine_file = Path(onnx_file).with_suffix(".engine")
            variant = Variant(f"trt-{name}", label, engine_file, dev, "TensorRT", precision)
            found.append((runs_by_role[role], variant))
    return found


def stage_compare(context: Context) -> dict[str, Any]:
    c, modes = context.config, context.result("modes")
    bench = context.bench("val", bool(modes["end2end"]), c.val_images)
    mode = MODES[modes["mode"]]
    jobs = [(model, variant, mode) for model, variant in deployment_variants(context)]
    rows, _ = _scored(context, bench, jobs)
    reference = next(
        r for r in rows if r.model == modes["student"] and r.variant.startswith("pt-fp32")
    )
    # Without a GPU only the reference may ship; with one, the fastest variant close enough to it.
    candidates = [r for r in rows if r is not reference and r.extra["device"] != "cpu"]
    deployed = fastest_within(candidates, reference, c.deploy_tolerance_ap)
    return {"rows": [asdict(r) for r in rows], "reference": reference.key, "deployed": deployed.key}


# Stage: sahi -----------------------------------------------------------------------------------


def stage_sahi(context: Context) -> dict[str, Any]:
    """SAHI's own pipeline against the batched tiler: same weights, same images, NMS head."""
    from edgeml.vision.evaluate import evaluate
    from edgeml.vision.runtimes import cuda_sync, warm_up
    from edgeml.vision.sahi_ref import SahiDetector

    c, student = context.config, context.result("modes")["student"]
    mode = MODES["tiles-640"]
    bench = context.bench("val", end2end=False, limit=c.sahi_images)
    (mine,), _ = _scored(context, bench, [(student, context.pytorch(student), mode)])
    sahi = SahiDetector(context.weights(student), context.device, bench.settings)
    sync = cuda_sync(torch.device("cuda" if context.gpu else "cpu"))
    rows: dict[str, Any] = {"tiler": asdict(mine)}
    for batch in (1, c.detector.max_batch):

        def infer(image: np.ndarray, size: int = batch) -> Any:
            return sahi.predict(image, mode.tile or c.slices.tile, mode.overlap, size)

        warm_up([s.image for s in warmup_samples(bench.samples, c.warmup)], infer, sync)
        timed, machine = timed_on_quiet_machine([s.image for s in bench.samples], infer, sync)
        metrics = evaluate([s.truth for s in bench.samples], timed.detections).metrics()
        rows[f"sahi-batch{batch}"] = {
            "metrics": metrics,
            "latency": asdict(timed.latency),
            "machine": machine,
        }
        context.log(
            f"SAHI batch {batch}: AP {metrics['ap']:.2f}, {timed.latency.median_ms:.1f} ms"
            + (", timed on a busy machine" if quiet.busy(machine) else "")
        )
    return {"images": len(bench.samples), "rows": rows}


# Stage: test -----------------------------------------------------------------------------------


def stage_test(context: Context) -> dict[str, Any]:
    c, modes, choices = context.config, context.result("modes"), context.result("compare")
    mode, pt = MODES[modes["mode"]], context.pytorch
    jobs: list[Job] = [(f"n-full-s{s}", pt(f"n-full-s{s}"), MODES["full-640"]) for s in c.seeds]
    jobs += [
        ("n-full-default-aug", pt("n-full-default-aug"), MODES["full-640"]),
        ("n-full-s0", pt("n-full-s0"), MODES["full-1280"]),
        ("n-tiles", pt("n-tiles"), MODES["full-640"]),
    ]
    jobs += [(m, pt(m), mode) for m in ("n-tiles", "s-tiles", "n-tiles-distilled")]
    needed = _resampled(mode, choices)
    trained_bench = context.bench("test", False, c.test_images)
    trained, evaluations = _scored(context, trained_bench, jobs, needed)
    deploy = [(m, v, mode) for m, v in deployment_variants(context)]
    deployed_bench = context.bench("test", bool(modes["end2end"]), c.test_images)
    # A key scored in both lists reads the same detections file: its first evaluation serves.
    deployed, more = _scored(context, deployed_bench, deploy, needed.difference(evaluations))
    evaluations |= more
    return {
        "rows": [asdict(s) for s in trained + deployed],
        "differences": _differences(evaluations, _comparisons(mode, choices), c.bootstrap),
        "intervals": {
            key: evaluations[key].bootstrap(np.random.default_rng(0), c.bootstrap)
            for key in _interval_keys(choices)
            if key in evaluations
        },
    }


def _interval_keys(choices: dict[str, Any]) -> tuple[str, ...]:
    """Test rows that get a bootstrap interval of their own."""
    return tuple(dict.fromkeys((choices["reference"], choices["deployed"], FULL_FRAME_BASELINE)))


def _resampled(mode: Mode, choices: dict[str, Any]) -> frozenset[str]:
    """Test rows whose evaluation a comparison or an interval resamples."""
    compared = (key for pair in _comparisons(mode, choices).values() for key in pair)
    return frozenset(compared).union(_interval_keys(choices))


def _comparisons(mode: Mode, choices: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """Pairs of test rows whose AP difference gets a paired-bootstrap interval."""
    tiles = f"n-tiles__pt-fp32-nms__{mode.name}"
    return {
        "slice training and tiling vs whole frames": (FULL_FRAME_BASELINE, tiles),
        "tiling at inference, same model": ("n-tiles__pt-fp32-nms__full-640", tiles),
        "distillation": (tiles, f"n-tiles-distilled__pt-fp32-nms__{mode.name}"),
        "aerial augmentations vs Ultralytics' defaults": (
            "n-full-default-aug__pt-fp32-nms__full-640",
            FULL_FRAME_BASELINE,
        ),
        "deployed vs FP32 reference": (choices["reference"], choices["deployed"]),
    }


def _differences(
    evaluations: dict[str, Evaluation], pairs: dict[str, tuple[str, str]], replicates: int
) -> dict[str, Any]:
    result = {}
    for name, (a, b) in pairs.items():
        if a in evaluations and b in evaluations and a != b:
            change, interval = paired_difference(evaluations[a], evaluations[b], 0, replicates)
            result[name] = {"from": a, "to": b, "ap_change": change, "interval": interval}
    return result


# Stage: report ---------------------------------------------------------------------------------


def stage_report(context: Context) -> dict[str, Any]:
    records = {name: read_json(context.paths.stage(name)) for name in STAGES if name != "report"}
    target = context.paths.study / "report.md"
    target.write_text(report.markdown(records))
    return {"report": str(target)}


STAGE_RUNNERS: dict[str, Callable[[Context], dict[str, Any]]] = {
    "data": stage_data,
    "train": stage_train,
    "modes": stage_modes,
    "prune": stage_prune,
    "qat": stage_qat,
    "export": stage_export,
    "engines": stage_engines,
    "compare": stage_compare,
    "sahi": stage_sahi,
    "test": stage_test,
    "report": stage_report,
}
