"""Training runs through Ultralytics, each one resumable after an interruption.

A run lives in runs_dir/<name>. It is finished when done.json exists; otherwise a last.pt that
still holds its optimizer state is resumed where it stopped, and anything else starts over.
The study trains each run in a process of its own (`train_in_own_process`).
"""

from __future__ import annotations

import csv
import json
import multiprocessing
import os
import shutil
import signal
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any

import torch

from edgeml.vision.augment import aerial_transforms
from edgeml.vision.contracts import VisionError
from edgeml.vision.ultra import YOLO, DetectionTrainer

DONE = "done.json"
SELF_STOP_S = 5.0  # a stopped child may already have its own Ctrl+C: time to act on it alone
STOP_GRACE_S = 120.0  # then, after one from us, time to close its workers and exit


@dataclass(frozen=True)
class TrainSpec:
    name: str
    weights: Path  # a pretrained or earlier checkpoint
    data: Path  # dataset.yaml
    imgsz: int
    epochs: int
    batch: int
    seed: int
    augment: str = "aerial"  # "aerial": augment.aerial_transforms; "default": Ultralytics' own
    teacher: Path | None = None  # distil from this checkpoint
    qat: bool = False  # INT8 quantisation-aware training (ModelOpt fake-quantisation)
    keep_architecture: bool = False  # train the loaded module as it is (pruned models)
    lr0: float | None = None
    warmup_epochs: float | None = None
    close_mosaic: int = 10
    fraction: float = 1.0
    workers: int = 8

    def __post_init__(self) -> None:
        if self.augment not in {"aerial", "default"}:
            raise VisionError(f"{self.name}: augment must be 'aerial' or 'default'")
        if self.epochs < 1 or self.batch < 1 or self.imgsz < 32:
            raise VisionError(f"{self.name}: epochs, batch and imgsz must be positive")
        if not 0 < self.fraction <= 1:
            raise VisionError(f"{self.name}: fraction must be in (0, 1]")


@dataclass(frozen=True)
class TrainResult:
    weights: str  # best.pt, chosen by Ultralytics on the validation split
    epochs: int
    seconds: float
    val_map50_95: float  # Ultralytics' own validation metric, for monitoring only
    val_map50: float


class KeepArchitectureTrainer(DetectionTrainer):  # type: ignore[misc]
    """Trains the loaded module instead of rebuilding it from its YAML.

    Ultralytics builds a fresh model from the checkpoint's YAML and copies matching weights into
    it, which for a pruned model would silently restore the original widths.
    """

    def get_model(self, cfg: Any = None, weights: Any = None, verbose: bool = True) -> Any:
        if weights is None:
            raise VisionError("a pruned model must be trained from its own checkpoint")
        if int(weights.nc) != int(self.data["nc"]):
            raise VisionError(f"checkpoint has {weights.nc} classes, the data {self.data['nc']}")
        return weights


def train_in_own_process(
    spec: TrainSpec, runs_dir: Path, device: str, plots: bool = False
) -> TrainResult:
    """`train` in a fresh process, so that nothing one run leaves behind reaches the next.

    Ultralytics forks its data-loading workers from the training process, and each worker comes
    to copy part of that process's memory. Run after run in one process, the full study's second
    run took the desktop to the end of its RAM and swap within 13 minutes. In a process of its
    own, every run starts as small as the first, and all it held is freed when it exits.
    """
    run_in_own_process(train, (spec, runs_dir, device, plots), f"training run {spec.name}")
    return finished(runs_dir / spec.name)


def run_in_own_process(target: Callable[..., object], args: tuple[Any, ...], label: str) -> None:
    """Call `target(*args)` in a fresh Python process and wait; a failure there is an error here.

    If this process is stopped while it waits (Ctrl+C, or SIGINT from pkill), the child is
    stopped the same way first, so a training run closes its workers and keeps its last epoch.
    """
    child = multiprocessing.get_context("spawn").Process(target=target, args=args, name=label)
    child.start()
    try:
        child.join()
    except BaseException:
        stop(child)
        raise
    code = child.exitcode
    if code != 0:
        how = f"was killed by signal {-code}" if code is not None and code < 0 else f"exited {code}"
        raise VisionError(f"{label} {how} in its own process; its output is above")


def stop(child: BaseProcess) -> None:
    """Stop a child as Ctrl+C would, then harder if it does not exit in time."""
    child.join(SELF_STOP_S)
    if child.is_alive() and child.pid is not None:
        os.kill(child.pid, signal.SIGINT)
        child.join(STOP_GRACE_S)
    if child.is_alive():
        child.terminate()
        child.join(10)
    if child.is_alive():
        child.kill()
        child.join()


def finished(run: Path) -> TrainResult:
    """What `train` recorded in the run's done.json."""
    done = run / DONE
    if not done.is_file():
        raise VisionError(f"{run}: training ended without writing {DONE}")
    return TrainResult(**json.loads(done.read_text()))


def train(spec: TrainSpec, runs_dir: Path, device: str, plots: bool = False) -> TrainResult:
    run = runs_dir / spec.name
    if (run / DONE).is_file():
        return finished(run)
    started = time.monotonic()
    last, best = run / "weights" / "last.pt", run / "weights" / "best.pt"
    trainer = KeepArchitectureTrainer if spec.keep_architecture else None
    if last.is_file() and _has_optimizer(last):
        YOLO(str(last)).train(resume=True, trainer=trainer)
    elif not (best.is_file() and last.is_file()):  # otherwise it finished before done.json
        shutil.rmtree(run, ignore_errors=True)
        YOLO(str(spec.weights)).train(**_arguments(spec, runs_dir, device, plots), trainer=trainer)
    result = _result(run, best, time.monotonic() - started)
    (run / DONE).write_text(json.dumps(asdict(result), indent=2) + "\n")
    return result


def _arguments(spec: TrainSpec, runs_dir: Path, device: str, plots: bool) -> dict[str, Any]:
    args: dict[str, Any] = {
        "data": str(spec.data),
        "epochs": spec.epochs,
        "imgsz": spec.imgsz,
        "batch": spec.batch,
        "seed": spec.seed,
        "deterministic": True,
        "device": device,
        "workers": spec.workers,
        "project": str(runs_dir.resolve()),
        "name": spec.name,
        "exist_ok": True,
        "plots": plots,
        "close_mosaic": spec.close_mosaic,
        "fraction": spec.fraction,
        "cache": False,
        "val": True,
        "verbose": True,
    }
    if spec.augment == "aerial":
        args["augmentations"] = aerial_transforms()
    if spec.teacher is not None:
        args["distill_model"] = str(spec.teacher)
    if spec.qat:
        args["quantize"] = 8
    if spec.lr0 is not None:
        args["lr0"] = spec.lr0
    if spec.warmup_epochs is not None:
        args["warmup_epochs"] = spec.warmup_epochs
    return args


def _has_optimizer(checkpoint: Path) -> bool:
    """Ultralytics strips the optimizer when a run ends, so its presence means unfinished."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    return state.get("optimizer") is not None


def _result(run: Path, best: Path, seconds: float) -> TrainResult:
    if not best.is_file():
        raise VisionError(f"{run}: training ended without weights/best.pt")
    with (run / "results.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise VisionError(f"{run}/results.csv has no epochs")
    fitness = [_metric(row, "metrics/mAP50-95(B)") for row in rows]
    top = rows[max(range(len(rows)), key=fitness.__getitem__)]
    return TrainResult(
        weights=str(best),
        epochs=len(rows),
        seconds=round(seconds, 1),
        val_map50_95=_metric(top, "metrics/mAP50-95(B)"),
        val_map50=_metric(top, "metrics/mAP50(B)"),
    )


def _metric(row: dict[str, str], key: str) -> float:
    columns = {name.strip(): value for name, value in row.items()}
    if key not in columns:
        raise VisionError(f"results.csv has no column {key!r}; columns: {sorted(columns)}")
    return float(columns[key])
