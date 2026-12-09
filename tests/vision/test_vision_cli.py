"""The vision commands: fetch, study and report, and how they report failures."""

from __future__ import annotations

from pathlib import Path

import pytest

from edgeml.cli import EXIT_FAILED, EXIT_OK, main
from edgeml.vision import study, visdrone
from edgeml.vision.store import write_json

from vision_tree import make_archives, make_tree

COUNTS = {"train": 2, "val": 1, "test": 1}


def test_fetch_counts_each_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    make_tree(tmp_path / "tree", COUNTS)
    archives = make_archives(tmp_path / "tree", tmp_path / "zips", COUNTS)
    monkeypatch.setattr(visdrone, "manifest", lambda: archives)
    args = ["vision", "fetch", "--data", str(tmp_path / "data"), "--source", str(tmp_path / "zips")]
    assert main(args) == EXIT_OK
    assert "train: 2 images" in capsys.readouterr().out


def test_a_bad_archive_fails_with_a_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    make_tree(tmp_path / "tree", COUNTS)
    archives = make_archives(tmp_path / "tree", tmp_path / "zips", COUNTS)
    (tmp_path / "zips" / "VisDrone2019-DET-val.zip").write_bytes(b"not a zip")
    monkeypatch.setattr(visdrone, "manifest", lambda: archives)
    args = ["vision", "fetch", "--data", str(tmp_path / "data"), "--source", str(tmp_path / "zips")]
    assert main(args) == EXIT_FAILED
    assert "edgeml: " in capsys.readouterr().err


def test_study_wires_the_profile_and_stops_where_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[study.Context] = []
    monkeypatch.setattr(study, "run_study", lambda context, until: seen.append(context))
    target = tmp_path / "s"
    args = ["vision", "study", "--profile", "smoke", "--device", "cpu", "--study", str(target)]
    assert main([*args, "--until", "data"]) == EXIT_OK
    assert seen[0].config.profile == "smoke"
    assert seen[0].paths.study == target
    seen[0].log("hello")
    assert (target / "log.txt").read_text().splitlines()[-1] == "hello"
    assert "edgeml 0.3.0" in (target / "log.txt").read_text()
    assert "edgeml vision: hello" in capsys.readouterr().out


def test_report_needs_finished_stages(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["vision", "report", "--study", str(tmp_path)]) == EXIT_FAILED
    assert "no finished stages" in capsys.readouterr().err
    data = {
        "splits": {"val": {"images": 1, "objects": 2, "small_share": 0.5, "ignored_regions": 0}},
        "tiles": {"images": {"val": 3}},
    }
    write_json(tmp_path / "stages" / "data.json", {"result": data})
    assert main(["vision", "report", "--study", str(tmp_path)]) == EXIT_OK
    assert "| val | 1 | 2 | 50% | 0 | 3 |" in (tmp_path / "report.md").read_text()
