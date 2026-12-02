"""Run records: a weights file without its record is not a result.

Each run gets a directory under runs/ with record.json: the git commit (and whether the tree had
uncommitted changes), the full configuration, the seed, library versions, the machine, and once
finished the metrics and the artifacts it wrote.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

# git runs where this file lives, not in the working directory: the record names this code's commit.
SOURCE_DIR = Path(__file__).resolve().parent

TRACKED_PACKAGES = (
    "numpy",
    "tensorflow",
    "tf-keras",
    "tensorflow-model-optimization",
    "ai-edge-litert",
    "tflite-micro",
)


@dataclass
class Run:
    directory: Path
    record: dict[str, Any] = field(default_factory=dict)

    def path(self, name: str) -> Path:
        return self.directory / name

    def finish(self, metrics: dict[str, Any], artifacts: dict[str, str]) -> None:
        self.record["finished"] = _now()
        self.record["metrics"] = metrics
        self.record["artifacts"] = artifacts
        self._write()

    def _write(self) -> None:
        text = json.dumps(self.record, indent=2, sort_keys=True, default=str)
        self.path("record.json").write_text(text + "\n")


def start_run(root: Path, name: str, config: dict[str, Any], seed: int | None) -> Run:
    stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    directory = root / f"{stamp}-{name}"
    directory.mkdir(parents=True, exist_ok=False)
    run = Run(directory)
    run.record = {
        "name": name,
        "started": _now(),
        "seed": seed,
        "config": config,
        "git": git_state(),
        "versions": versions(),
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpus": os.cpu_count(),
        },
    }
    run._write()
    return run


def git_state() -> dict[str, Any]:
    try:
        commit = _git("rev-parse", "HEAD")
        dirty = bool(_git("status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def versions() -> dict[str, str]:
    found = {}
    for package in TRACKED_PACKAGES:
        try:
            found[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return found


def _git(*args: str) -> str:
    git = shutil.which("git")
    if git is None:
        raise OSError("git is not installed")
    out = subprocess.run(  # noqa: S603 (fixed arguments, no shell)
        [git, *args], cwd=SOURCE_DIR, capture_output=True, text=True, check=True, timeout=10
    )
    return out.stdout.strip()


def _now() -> str:
    return datetime.now(tz=UTC).isoformat(timespec="seconds")
