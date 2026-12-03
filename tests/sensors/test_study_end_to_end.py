"""The real `edgeml sensors study` command, one epoch, on a small stand-in for SKAB.

This is the test that catches what unit tests miss: a key the report reads that the evaluation
never writes, a stage that crashes after an hour of training.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

if importlib.util.find_spec("tf_keras") is None:
    pytest.skip("needs the sensors extra", allow_module_level=True)
pytestmark = pytest.mark.tf

from edgeml.cli import EXIT_OK, main  # noqa: E402
from edgeml.sensors import skab, study  # noqa: E402

from skab_tree import make_clone  # noqa: E402

FIRMWARE_FILES = {
    "model_data.h",
    "model_data.cc",
    "model_config.h",
    "model_ops.h",
    "golden_vectors.h",
    "golden_stream.h",
}


def test_the_study_runs_end_to_end_and_exports_firmware_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 5000 normal rows leave enough for validation chunks and 1000-row synthetic episodes.
    manifest = make_clone(tmp_path / "clone", normal_rows=5000)
    monkeypatch.setattr(skab.Manifest, "bundled", classmethod(lambda cls: manifest))
    skab.fetch(tmp_path / "data", str(tmp_path / "clone"))
    monkeypatch.setattr(study, "EPISODES", 3)  # fewer episodes; the code path is the same
    args = ["sensors", "study", "--data", str(tmp_path / "data"), "--runs", str(tmp_path / "runs")]
    args += ["--seeds", "0", "--epochs", "1", "--export", str(tmp_path / "firmware")]

    assert main(args) == EXIT_OK

    (run,) = (tmp_path / "runs").iterdir()
    rows = [json.loads(line) for line in (run / "rows.jsonl").read_text().splitlines()]
    assert [r["stage"] for r in rows].count("int8 (TFLite Micro)") == 4
    assert len(rows) == 8  # two teachers, two students, four int8 variants; no baseline
    record = json.loads((run / "record.json").read_text())
    deployed = record["metrics"]["deployed"]
    assert deployed["extra"]["tflm_vs_litert_reference_differing_windows"] == 0
    assert len(record["metrics"]["model_version"]) == 12
    assert sorted(p.name for p in run.glob("*.tflite")) == [
        "channels-8-4-int8-ptq.tflite",
        "int8-ptq.tflite",
        "int8-qat.tflite",
        "pruned-50-int8-ptq.tflite",
    ]
    report = (run / "report.md").read_text()
    assert f"| {deployed['name']} **(deployed)** |" in report
    assert {p.name for p in (tmp_path / "firmware").iterdir()} == FIRMWARE_FILES

    # A recorded run exports again, byte for byte, without retraining.
    assert main(["sensors", "export", "--run", str(run), "--out", str(tmp_path / "again")]) == 0
    for name in FIRMWARE_FILES:
        assert (tmp_path / "again" / name).read_bytes() == (
            tmp_path / "firmware" / name
        ).read_bytes()
