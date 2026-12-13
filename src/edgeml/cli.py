"""edgeml command line: argument parsing and wiring only."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from edgeml import __version__
from edgeml.geometry.contracts import GeometryError
from edgeml.sensors.contracts import SensorsError
from edgeml.vision.contracts import VisionError

if TYPE_CHECKING:
    from edgeml.runs import Run
    from edgeml.sensors.contracts import ResultRow
    from edgeml.sensors.study import StudyConfig, StudyResult

EXIT_OK = 0
EXIT_FAILED = 1


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"must be above 0, got {text}")
    return value


def _non_negative_float(text: str) -> float:
    value = float(text)
    if not value >= 0:
        raise argparse.ArgumentTypeError(f"must be 0 or more, got {text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="edgeml", description=__doc__)
    parser.add_argument("--version", action="version", version=f"edgeml {__version__}")
    groups = parser.add_subparsers(dest="group", required=True)
    sensors = groups.add_parser("sensors", help="sensor anomaly detection for microcontrollers")
    commands = sensors.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch", help="download SKAB and check it against the manifest")
    fetch.add_argument("--data", type=Path, default=Path("data"))
    fetch.add_argument("--source", help="a local SKAB clone, or an HTTPS archive URL")

    export = commands.add_parser("export", help="write a recorded run's model for the firmware")
    export.add_argument("--run", type=Path, required=True, help="a run directory from `study`")
    export.add_argument("--out", type=Path, default=Path("firmware/esp32s3/main/model"))

    study = commands.add_parser("study", help="train, compress, score and export")
    study.add_argument("--data", type=Path, default=Path("data"))
    study.add_argument("--runs", type=Path, default=Path("runs"))
    study.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    study.add_argument("--epochs", type=_positive_int, help="cap every fit, for a quick run")
    study.add_argument("--export", type=Path, help="write the deployed model's firmware files here")

    cortexm = commands.add_parser(
        "cortexm", help="run the Cortex-M builds in QEMU and record their results and footprints"
    )
    cortexm.add_argument("--build", type=Path, default=Path("build/cortexm"))
    cortexm.add_argument("--deps", type=Path, default=Path("build/deps/cortexm"))
    cortexm.add_argument("--model", type=Path, default=Path("firmware/esp32s3/main/model"))
    cortexm.add_argument("--runs", type=Path, default=Path("runs"))
    _add_vision(groups)
    _add_geometry(groups)
    return parser


def _add_vision(groups: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    vision = groups.add_parser(
        "vision", help="small objects in aerial frames, compressed for a GPU"
    )
    commands = vision.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="download VisDrone and check it against the manifest")
    fetch.add_argument("--data", type=Path, default=Path("data"))
    fetch.add_argument("--source", type=Path, help="a folder holding the three VisDrone zips")
    study = commands.add_parser("study", help="train, compress and score; resumes where it stopped")
    study.add_argument("--data", type=Path, default=Path("data"))
    study.add_argument("--study", type=Path, help="default: runs/vision-<profile>")
    study.add_argument("--profile", choices=("full", "smoke"), default="full")
    study.add_argument("--device", default="0", help='a CUDA index, or "cpu"')
    study.add_argument("--workers", type=_positive_int, default=8)
    study.add_argument("--until", help="stop after this stage")
    report = commands.add_parser("report", help="write report.md from a study's records")
    report.add_argument("--study", type=Path, required=True)


def _add_geometry(groups: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    geometry = groups.add_parser(
        "geometry", help="sizes of flat objects from one calibrated camera"
    )
    commands = geometry.add_subparsers(dest="command", required=True)
    sheet = commands.add_parser("sheet", help="write the printable measuring sheet")
    sheet.add_argument("--out", type=Path, default=Path("geometry-sheet.png"))
    sheet.add_argument("--px-per-mm", type=_positive_float, default=24.0)
    calibrate = commands.add_parser("calibrate", help="calibrate a camera from photos of the sheet")
    calibrate.add_argument("photos", type=Path, nargs="+")
    calibrate.add_argument("--out", type=Path, default=Path("camera.json"))
    measure = commands.add_parser("measure", help="measure the objects lying on the sheet")
    measure.add_argument("photos", type=Path, nargs="+")
    measure.add_argument("--camera", type=Path, default=Path("camera.json"))
    measure.add_argument(
        "--thickness", type=_non_negative_float, default=0.0, help="the objects' thickness, mm"
    )
    measure.add_argument(
        "--board-width-mm",
        type=_positive_float,
        help="the printed board's width as measured, if the printer scaled it (nominal 175)",
    )
    measure.add_argument("--annotate", type=Path, help="write a picture of each measurement here")
    study = commands.add_parser("study", help="the synthetic accuracy study")
    study.add_argument("--profile", choices=("full", "smoke"), default="full")
    study.add_argument("--runs", type=Path, default=Path("runs"))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    commands = {
        ("sensors", "fetch"): _fetch,
        ("sensors", "export"): _export,
        ("sensors", "study"): _study,
        ("sensors", "cortexm"): _cortexm,
        ("vision", "fetch"): _vision_fetch,
        ("vision", "study"): _vision_study,
        ("vision", "report"): _vision_report,
        ("geometry", "sheet"): _geometry_sheet,
        ("geometry", "calibrate"): _geometry_calibrate,
        ("geometry", "measure"): _geometry_measure,
        ("geometry", "study"): _geometry_study,
    }
    try:
        return commands[(args.group, args.command)](args)
    except (SensorsError, VisionError, GeometryError) as error:
        print(f"edgeml: {error}", file=sys.stderr)
        return EXIT_FAILED


def _vision_fetch(args: argparse.Namespace) -> int:
    from edgeml.vision import visdrone

    root = visdrone.fetch(args.data, args.source)
    for split in ("train", "val", "test"):
        loaded = visdrone.load(root, split)
        objects = sum(len(s.truth.classes) for s in loaded.samples)
        print(f"{split}: {len(loaded.samples)} images, {objects} objects")
    return EXIT_OK


def _vision_study(args: argparse.Namespace) -> int:
    from edgeml.vision import config, study
    from edgeml.vision.store import Paths

    settings = config.PROFILES[args.profile](args.device, args.workers)
    paths = Paths(args.data, args.study or Path("runs") / f"vision-{args.profile}")

    def log(message: str) -> None:
        print(f"edgeml vision: {message}", flush=True)
        paths.study.mkdir(parents=True, exist_ok=True)
        with (paths.study / "log.txt").open("a") as handle:
            handle.write(message + "\n")

    from edgeml.runs import git_state

    commit = git_state()
    log(f"edgeml {__version__}, commit {commit['commit']}, uncommitted changes: {commit['dirty']}")
    if stopped_first_if_memory_runs_out():
        log(
            f"oom_score_adj {OOM_SCORE_ADJ}: if the kernel's OOM killer runs, this study goes first"
        )
    study.run_study(study.Context(settings, paths, log), args.until)
    return EXIT_OK


OOM_SCORE_ADJ = 500  # above a browser's tabs (300), so the study goes before the desktop


def stopped_first_if_memory_runs_out(path: Path = Path("/proc/self/oom_score_adj")) -> bool:
    """Ask the kernel's OOM killer to end this process, and the workers that inherit the
    setting, before the desktop's programs: a stopped study resumes. Only the kernel's killer
    reads it, and it may act only after the desktop has stalled; systemd-oomd ignores it. False
    where Linux offers no such setting. A higher value already set is kept."""
    try:
        current = int(path.read_text())
    except FileNotFoundError:
        return False
    if current < OOM_SCORE_ADJ:
        path.write_text(f"{OOM_SCORE_ADJ}\n")
    return True


def _vision_report(args: argparse.Namespace) -> int:
    from edgeml.vision import report
    from edgeml.vision.store import read_json

    records = {p.stem: read_json(p) for p in sorted((args.study / "stages").glob("*.json"))}
    if not records:
        raise VisionError(f"{args.study}: no finished stages")
    target = args.study / "report.md"
    target.write_text(report.markdown(records))
    print(target)
    return EXIT_OK


def _geometry_sheet(args: argparse.Namespace) -> int:
    from edgeml.geometry import board, files
    from edgeml.geometry.contracts import BoardSpec

    spec = BoardSpec()
    files.write_sheet(args.out, spec, args.px_per_mm)
    print(f"{args.out}: {board.label(spec)}; if it is not, pass the width to measure")
    return EXIT_OK


def _geometry_calibrate(args: argparse.Namespace) -> int:
    from edgeml.geometry import files
    from edgeml.geometry.calibrate import calibrate
    from edgeml.geometry.contracts import BoardSpec

    result = calibrate([files.read_gray(path) for path in args.photos], BoardSpec())
    camera = result.camera
    for index in result.skipped:
        print(f"{args.photos[index]}: not enough of the board found")
    for index in result.dropped:
        print(f"{args.photos[index]}: dropped, its reprojection error is far above the others'")
    used = f"{result.used} of {len(args.photos)} photos used"
    print(f"{used}, reprojection RMS {camera.rms_px:.3f} px")
    k = camera.matrix
    terms = ", ".join(f"{term:.5f}" for term in camera.distortion)
    print(f"fx {k[0, 0]:.1f}, fy {k[1, 1]:.1f}, cx {k[0, 2]:.1f}, cy {k[1, 2]:.1f}; lens {terms}")
    files.save_camera(args.out, camera)
    print(args.out)
    return EXIT_OK


def _geometry_measure(args: argparse.Namespace) -> int:
    from edgeml.geometry import files, report
    from edgeml.geometry.contracts import BoardSpec
    from edgeml.geometry.measure import MeasureSettings, measure

    camera = files.load_camera(args.camera)
    spec = BoardSpec()
    if args.board_width_mm is not None:
        spec = spec.scaled(args.board_width_mm / spec.squares_x)
    settings = MeasureSettings(height_mm=args.thickness)
    if args.annotate is not None:
        args.annotate.mkdir(parents=True, exist_ok=True)
    for path in args.photos:
        result = measure(files.read_gray(path), camera, spec, settings)
        print(f"{path}: {len(result.objects)} objects, pose from {result.corners} board corners")
        for found in result.objects:
            print(f"  {report.describe(asdict(found))}")
        for reason in result.skipped:
            print(f"  not measured: {reason}")
        if args.annotate is not None:
            target = args.annotate / f"{path.stem}-measured.png"
            files.write_image(target, files.annotate(result, settings.px_per_mm))
    return EXIT_OK


def _geometry_study(args: argparse.Namespace) -> int:
    from edgeml.geometry import files, report, study
    from edgeml.runs import start_run

    config = study.PROFILES[args.profile]()
    run = start_run(args.runs, f"geometry-{args.profile}", asdict(config), seed=config.seed)

    def log(message: str) -> None:
        print(f"edgeml geometry: {message}", flush=True)
        with run.path("log.txt").open("a") as handle:
            handle.write(message + "\n")

    record, examples = study.run(config, log)
    summary = report.summarise(record["rows"], config.bootstrap, config.seed)
    run.finish(summary, files.save_study(run.directory, record, summary, examples))
    log(f"report: {run.path('report.md')}")
    return EXIT_OK


def _fetch(args: argparse.Namespace) -> int:
    from edgeml.sensors import skab

    root = skab.fetch(args.data, args.source)
    dataset = skab.load(root)
    print(f"{root}: {len(dataset.experiments)} experiments, {dataset.normal.shape[0]} normal rows")
    return EXIT_OK


def _export(args: argparse.Namespace) -> int:
    from edgeml.sensors import export

    record_path = args.run / "record.json"
    if not record_path.is_file():
        raise SensorsError(f"{args.run} is not a run directory: no record.json")
    record = json.loads(record_path.read_text())
    if "metrics" not in record:
        raise SensorsError(f"{args.run} has not finished: its record has no metrics")
    deployed = record["metrics"]["deployed"]
    # Look the model up by file name inside --run, so a moved run directory still works.
    model_path = args.run / Path(record["artifacts"][deployed["name"]]).name
    facts = export.write_firmware_files(
        args.out, model_path.read_bytes(), int(deployed["extra"]["arena_bytes"])
    )
    print(f"{args.out}: {deployed['name']}, model {facts.version}, ops {', '.join(facts.ops)}")
    return EXIT_OK


def _study(args: argparse.Namespace) -> int:
    from edgeml.runs import start_run
    from edgeml.sensors import skab, study

    root = skab.fetch(args.data)
    config = study.StudyConfig(seeds=tuple(args.seeds))
    if args.epochs:
        config = study.capped(config, args.epochs)
    run = start_run(args.runs, "sensors-study", _jsonable(config), seed=None)

    def log(message: str) -> None:
        print(message, flush=True)
        with run.path("log.txt").open("a") as handle:
            handle.write(message + "\n")

    def keep(row: ResultRow) -> None:
        with run.path("rows.jsonl").open("a") as handle:
            handle.write(json.dumps(asdict(row)) + "\n")

    result = study.run_study(study.prepare(skab.load(root)), config, log, keep)
    log(_save(run, result, args.export))
    return EXIT_OK


def _cortexm(args: argparse.Namespace) -> int:
    from edgeml.runs import start_run
    from edgeml.sensors import cortexm

    config_header = args.model / "model_config.h"
    if not config_header.is_file():
        raise SensorsError(f"{args.model} has no model_config.h: export a model first")
    version = re.search(r'MODEL_VERSION "([0-9a-f]+)"', config_header.read_text())
    config = {
        "build": str(args.build),
        "model_version": version.group(1) if version else None,
        "toolchain": cortexm.toolchain(),
        "deps": cortexm.dependency_commits(args.deps),
    }
    run = start_run(args.runs, "cortexm", config, seed=None)
    emulated, parts = cortexm.collect(args.build)
    table = cortexm.markdown(emulated, parts)
    run.path("report.md").write_text(table)
    metrics = {"emulated": [asdict(e) for e in emulated], "parts": [asdict(p) for p in parts]}
    run.finish(metrics, {"report": str(run.path("report.md"))})
    print(table)
    failed = [f"{e.cpu} with {e.kernels}" for e in emulated if not e.passed]
    if failed:
        print(f"edgeml: the replay check failed on {', '.join(failed)}", file=sys.stderr)
        return EXIT_FAILED
    return EXIT_OK


def _save(run: Run, result: StudyResult, firmware_dir: Path | None) -> str:
    """Write the int8 models, the report and optionally the firmware files; return the report."""
    from edgeml.sensors import export, report

    artifacts = {}
    for name, model in result.int8_models.items():
        path = run.path(file_name(name) + ".tflite")
        path.write_bytes(model)
        artifacts[name] = str(path)
    table = report.markdown(result.rows, result.deployed.name)
    run.path("report.md").write_text(table)
    artifacts["report"] = str(run.path("report.md"))
    summary: dict[str, object] = {"deployed": asdict(result.deployed)}
    if firmware_dir is not None:
        arena = int(result.deployed.extra["arena_bytes"])
        facts = export.write_firmware_files(firmware_dir, result.deployed_model, arena)
        artifacts["firmware"] = str(firmware_dir)
        summary["model_version"] = facts.version
    run.finish(summary, artifacts)
    return table


def file_name(row_name: str) -> str:
    """'pruned 50% + int8 PTQ' -> 'pruned-50-int8-ptq'."""
    return re.sub(r"[^a-z0-9]+", "-", row_name.lower()).strip("-")


def _jsonable(config: StudyConfig) -> dict[str, object]:
    return dict(json.loads(json.dumps(asdict(config))))


if __name__ == "__main__":
    raise SystemExit(main())
