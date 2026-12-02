"""Fetching and parsing SKAB, on a small stand-in tree with the same format."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

from edgeml.sensors import skab
from edgeml.sensors.contracts import SKAB_CHANNELS, SensorsError

from skab_tree import HEADER, csv_text, make_clone


def test_the_bundled_manifest_pins_all_35_files() -> None:
    manifest = skab.Manifest.bundled()
    assert len(manifest.commit) == 40
    assert len(manifest.files) == 35
    assert skab.NORMAL_FILE in manifest.files
    assert manifest.archive_url.endswith(f"{manifest.commit}.zip")


def test_fetch_from_a_clone_then_load_in_numeric_order(tmp_path: Path) -> None:
    manifest = make_clone(tmp_path / "clone")
    root = skab.fetch(tmp_path / "data", str(tmp_path / "clone"), manifest)
    assert root.name == "skab-abc1234"
    dataset = skab.load(root, manifest)
    assert [e.name for e in dataset.experiments] == ["valve1/0", "valve1/2", "valve1/10"]
    first = dataset.experiments[0]
    assert first.rows.shape == (700, len(SKAB_CHANNELS))
    assert first.anomaly.sum() == 100
    assert dataset.normal.shape == (900, len(SKAB_CHANNELS))
    # A second fetch finds the verified copy and does not download again.
    assert skab.fetch(tmp_path / "data", "https://unused.invalid", manifest) == root


def test_a_changed_file_is_refused(tmp_path: Path) -> None:
    manifest = make_clone(tmp_path / "clone")
    (tmp_path / "clone" / "data/valve1/2.csv").write_text(csv_text(700, True, 1))
    with pytest.raises(SensorsError, match=r"changed data/valve1/2\.csv"):
        skab.fetch(tmp_path / "data", str(tmp_path / "clone"), manifest)
    assert not (tmp_path / "data" / "skab-abc1234").exists()


def test_the_archive_yields_only_manifest_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = make_clone(tmp_path / "clone")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in manifest.files:
            archive.write(tmp_path / "clone" / name, f"SKAB-abc/{name}")
        archive.writestr("SKAB-abc/../../escape.csv", "planted")
        archive.writestr("SKAB-abc/core/run_me.py", "planted")
    monkeypatch.setattr(skab, "_download", lambda url: buffer.getvalue())
    root = skab.fetch(tmp_path / "data", None, manifest)
    extracted = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    assert extracted == sorted(manifest.files)
    assert not list(tmp_path.rglob("escape.csv"))


def test_only_https_downloads_are_allowed() -> None:
    with pytest.raises(SensorsError, match="HTTPS"):
        skab._download("http://example.net/skab.zip")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("datetime;wrong\n", "header"),
        (HEADER + ";anomaly;changepoint\n", "empty or ragged"),
        (csv_text(3, True).replace("0.000;", "abc;", 1), "not a number"),
    ],
)
def test_malformed_files_fail_with_the_file_named(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(text)
    with pytest.raises(SensorsError, match=message):
        skab._read(path, labelled=True)


def test_labels_and_rows_come_from_the_right_columns(tmp_path: Path) -> None:
    path = tmp_path / "x.csv"
    path.write_text(csv_text(5, True, anomaly_from=3))
    rows, labels = skab._read(path, labelled=True)
    assert labels.tolist() == [0, 0, 0, 1, 1]
    np.testing.assert_allclose(rows[2], [0.02 + c for c in range(len(SKAB_CHANNELS))], rtol=1e-5)
