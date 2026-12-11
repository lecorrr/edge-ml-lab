"""The command line: argument checks, the fetch command, and how failures are reported."""

from __future__ import annotations

from pathlib import Path

import pytest

from edgeml import __version__, cli
from edgeml.cli import EXIT_FAILED, EXIT_OK, file_name, main
from edgeml.sensors import skab

from skab_tree import csv_text, make_clone


def test_version_is_printed(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["--version"])
    assert stopped.value.code == 0
    assert capsys.readouterr().out.strip() == f"edgeml {__version__}"


@pytest.mark.parametrize("epochs", ["0", "-3"])
def test_epochs_must_be_positive(epochs: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["sensors", "study", "--epochs", epochs])
    assert stopped.value.code == 2
    assert f"must be at least 1, got {int(epochs)}" in capsys.readouterr().err


def use_stand_in(clone: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = make_clone(clone)
    monkeypatch.setattr(skab.Manifest, "bundled", classmethod(lambda cls: manifest))


def test_fetch_reports_what_it_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_stand_in(tmp_path / "clone", monkeypatch)
    args = [
        "sensors",
        "fetch",
        "--data",
        str(tmp_path / "data"),
        "--source",
        str(tmp_path / "clone"),
    ]
    assert main(args) == EXIT_OK
    assert "3 experiments, 900 normal rows" in capsys.readouterr().out


def test_a_changed_file_fails_the_fetch_and_names_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_stand_in(tmp_path / "clone", monkeypatch)
    (tmp_path / "clone" / "data/valve1/2.csv").write_text(csv_text(700, True, 1))
    args = [
        "sensors",
        "fetch",
        "--data",
        str(tmp_path / "data"),
        "--source",
        str(tmp_path / "clone"),
    ]
    assert main(args) == EXIT_FAILED
    assert "changed data/valve1/2.csv" in capsys.readouterr().err


def test_artifact_file_names_are_plain() -> None:
    assert file_name("pruned 50% + int8 PTQ") == "pruned-50-int8-ptq"
    assert file_name("channels 8/4 + int8 PTQ") == "channels-8-4-int8-ptq"


def test_export_needs_a_finished_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["sensors", "export", "--run", str(tmp_path)]) == EXIT_FAILED
    assert "is not a run directory: no record.json" in capsys.readouterr().err
    (tmp_path / "record.json").write_text('{"name": "sensors-study"}')
    assert main(["sensors", "export", "--run", str(tmp_path)]) == EXIT_FAILED
    assert "has not finished" in capsys.readouterr().err


@pytest.mark.parametrize(("before", "after"), [("0", "500"), ("800", "800")])
def test_the_study_asks_to_be_stopped_before_the_desktop(
    tmp_path: Path, before: str, after: str
) -> None:
    setting = tmp_path / "oom_score_adj"
    setting.write_text(before + "\n")
    assert cli.stopped_first_if_memory_runs_out(setting)
    assert setting.read_text().strip() == after  # a higher value already set is kept
    assert not cli.stopped_first_if_memory_runs_out(tmp_path / "missing")  # not Linux
