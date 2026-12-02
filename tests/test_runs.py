"""Run records: what produced a result travels with it."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from edgeml import runs


def read(run: runs.Run) -> dict[str, Any]:
    record: dict[str, Any] = json.loads(run.path("record.json").read_text())
    return record


def test_a_run_records_its_config_code_versions_and_results(tmp_path: Path) -> None:
    run = runs.start_run(tmp_path, "demo", {"epochs": 3}, seed=7)
    assert run.directory.name.endswith("-demo")
    record = read(run)
    assert record["config"] == {"epochs": 3}
    assert record["seed"] == 7
    assert set(record["git"]) == {"commit", "dirty"}
    assert "numpy" in record["versions"]
    assert "finished" not in record

    run.finish({"f1": 0.8}, {"model": "model.tflite"})
    record = read(run)
    assert record["metrics"] == {"f1": 0.8}
    assert record["artifacts"] == {"model": "model.tflite"}
    assert "finished" in record


def test_two_runs_never_share_a_directory(tmp_path: Path) -> None:
    first = runs.start_run(tmp_path, "same", {}, seed=None)
    with pytest.raises(FileExistsError):
        first.directory.mkdir()


def test_outside_a_repository_the_commit_is_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runs, "SOURCE_DIR", tmp_path)
    assert runs.git_state() == {"commit": None, "dirty": None}


def test_without_git_the_commit_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert runs.git_state() == {"commit": None, "dirty": None}
