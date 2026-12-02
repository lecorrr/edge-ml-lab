"""edgeml: command-line entry point. Parses arguments and wires the modules; holds no logic."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from edgeml import __version__
from edgeml.sensors.contracts import SensorsError

if TYPE_CHECKING:
    from edgeml.sensors.contracts import ResultRow
    from edgeml.sensors.study import StudyConfig

EXIT_OK = 0
EXIT_FAILED = 1


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="edgeml", description=__doc__)
    parser.add_argument("--version", action="version", version=f"edgeml {__version__}")
    tracks = parser.add_subparsers(dest="track", required=True)
    sensors = tracks.add_parser("sensors", help="sensor anomaly detection for microcontrollers")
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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        commands = {"fetch": _fetch, "export": _export, "study": _study}
        return commands[args.command](args)
    except SensorsError as error:
        print(f"edgeml: {error}", file=sys.stderr)
        return EXIT_FAILED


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
    # The file name as recorded, looked up inside the given directory, so a moved run still works.
    model_path = args.run / Path(record["artifacts"][deployed["name"]]).name
    facts = export.write_firmware_files(
        args.out, model_path.read_bytes(), int(deployed["extra"]["arena_bytes"])
    )
    print(f"{args.out}: {deployed['name']}, model {facts.version}, ops {', '.join(facts.ops)}")
    return EXIT_OK


def _study(args: argparse.Namespace) -> int:
    from edgeml.runs import start_run
    from edgeml.sensors import export, report, skab, study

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

    data = study.prepare(skab.load(root))
    result = study.run_study(data, config, log, keep)
    artifacts = {}
    for name, model in result.int8_models.items():
        path = run.path(file_name(name) + ".tflite")
        path.write_bytes(model)
        artifacts[name] = str(path)
    table = report.markdown(result.rows, result.deployed.name)
    run.path("report.md").write_text(table)
    artifacts["report"] = str(run.path("report.md"))
    summary: dict[str, object] = {"deployed": asdict(result.deployed)}
    if args.export:
        arena = int(result.deployed.extra["arena_bytes"])
        facts = export.write_firmware_files(args.export, result.deployed_model, arena)
        artifacts["firmware"] = str(args.export)
        summary["model_version"] = facts.version
    run.finish(summary, artifacts)
    log(table)
    return EXIT_OK


def file_name(row_name: str) -> str:
    """'pruned 50% + int8 PTQ' -> 'pruned-50-int8-ptq'."""
    return re.sub(r"[^a-z0-9]+", "-", row_name.lower()).strip("-")


def _jsonable(config: StudyConfig) -> dict[str, object]:
    return dict(json.loads(json.dumps(asdict(config))))


if __name__ == "__main__":
    raise SystemExit(main())
