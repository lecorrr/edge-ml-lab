"""SKAB (Skoltech Anomaly Benchmark): download at a pinned commit, verify, parse.

SKAB is GPL-3.0, so this repository never ships its data: it is fetched into data/ and accepted
only if every file matches the SHA-256 recorded in skab_manifest.json.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from importlib import resources
from pathlib import Path, PurePosixPath

import numpy as np

from edgeml.sensors.contracts import SKAB_CHANNELS, Experiment, FloatArray, SensorsError

LABEL_COLUMNS = ("anomaly", "changepoint")
NORMAL_FILE = "data/anomaly-free/anomaly-free.csv"
DOWNLOAD_TIMEOUT_S = 120


@dataclass(frozen=True)
class Manifest:
    commit: str
    files: dict[str, str]  # path inside the SKAB repository -> SHA-256

    @classmethod
    def bundled(cls) -> Manifest:
        text = resources.files("edgeml.sensors").joinpath("skab_manifest.json").read_text()
        raw = json.loads(text)
        return cls(commit=raw["commit"], files=dict(raw["files"]))

    @property
    def archive_url(self) -> str:
        return f"https://github.com/waico/SKAB/archive/{self.commit}.zip"


@dataclass(frozen=True)
class Dataset:
    experiments: list[Experiment]
    normal: FloatArray  # the anomaly-free recording, rows in SKAB_CHANNELS order


def verify(root: Path, manifest: Manifest) -> None:
    """Raise unless every manifest file exists under `root` with the recorded hash."""
    problems = []
    for name, expected in manifest.files.items():
        path = root / name
        if not path.is_file():
            problems.append(f"missing {name}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            problems.append(f"changed {name}")
    if problems:
        raise SensorsError(f"SKAB data in {root} does not match the manifest: {problems[:5]}")


def fetch(destination: Path, source: str | None = None, manifest: Manifest | None = None) -> Path:
    """Put SKAB's data under destination/skab-<commit>, from a local clone or the archive URL."""
    manifest = manifest or Manifest.bundled()
    target = destination / f"skab-{manifest.commit[:7]}"
    if target.is_dir():
        verify(target, manifest)
        return target
    partial = target.with_name(target.name + ".part")
    shutil.rmtree(partial, ignore_errors=True)
    if source is not None and Path(source).is_dir():
        _copy_from_clone(Path(source), partial, manifest)
    else:
        _extract_archive(_download(source or manifest.archive_url), partial, manifest)
    verify(partial, manifest)
    partial.rename(target)
    return target


def _copy_from_clone(clone: Path, target: Path, manifest: Manifest) -> None:
    for name in manifest.files:
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(clone / name, target / name)


def _download(url: str) -> bytes:
    if not url.startswith("https://"):
        raise SensorsError(f"refusing to download over anything but HTTPS: {url}")
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as response:  # noqa: S310 (scheme checked above)
        data: bytes = response.read()
    return data


def _extract_archive(archive: bytes, target: Path, manifest: Manifest) -> None:
    """Extract only the manifest's files; any other member, including a path escape, is ignored."""
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        for member in zipped.namelist():
            inner = PurePosixPath(
                *PurePosixPath(member).parts[1:]
            ).as_posix()  # drop SKAB-<commit>/
            if inner in manifest.files:
                out = target / inner
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(zipped.read(member))


def load(root: Path, manifest: Manifest | None = None) -> Dataset:
    manifest = manifest or Manifest.bundled()
    verify(root, manifest)
    experiments = []
    for name in sorted(manifest.files, key=_experiment_order):
        if name == NORMAL_FILE:
            continue
        rows, labels = _read(root / name, labelled=True)
        path = PurePosixPath(name)
        experiments.append(
            Experiment(
                name=f"{path.parent.name}/{path.stem}",
                group=path.parent.name,
                rows=rows,
                anomaly=labels,
            )
        )
    normal, _ = _read(root / NORMAL_FILE, labelled=False)
    return Dataset(experiments=experiments, normal=normal)


def _experiment_order(name: str) -> tuple[str, int]:
    path = PurePosixPath(name)
    return path.parent.name, int(path.stem) if path.stem.isdigit() else -1


def _read(path: Path, labelled: bool) -> tuple[FloatArray, np.ndarray]:
    expected = ["datetime", *SKAB_CHANNELS, *(LABEL_COLUMNS if labelled else ())]
    with path.open(newline="") as handle:
        reader = csv.reader(handle, delimiter=";")
        header = next(reader, None)
        if header != expected:
            raise SensorsError(f"{path}: header {header} is not {expected}")
        values = [row[1:] for row in reader]
    if not values or any(len(v) != len(expected) - 1 for v in values):
        raise SensorsError(f"{path}: empty or ragged rows")
    try:
        table = np.array(values, dtype=np.float64)
    except ValueError as error:
        raise SensorsError(f"{path}: a value is not a number") from error
    channels = len(SKAB_CHANNELS)
    rows = table[:, :channels].astype(np.float32)
    labels = table[:, channels].astype(np.int8) if labelled else np.zeros(0, dtype=np.int8)
    return rows, labels
