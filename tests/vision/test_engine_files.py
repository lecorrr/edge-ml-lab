"""Engine files on disk: written whole or not at all, and reused only for the ONNX they came from.

TensorRT itself is not needed here: `save` takes the serialised engine as bytes.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from edgeml.vision import engine

METADATA = {"names": "{0: 'pedestrian'}", "stride": "32"}


@pytest.fixture
def onnx_file(tmp_path: Path) -> Path:
    path = tmp_path / "fp16.onnx"
    path.write_bytes(b"graph one")
    return path


def test_an_engine_is_current_for_the_onnx_it_was_built_from(
    tmp_path: Path, onnx_file: Path
) -> None:
    target = tmp_path / "fp16.engine"
    engine.save(target, METADATA, onnx_file, b"serialised engine")
    assert engine.is_current(target, onnx_file)
    length = int.from_bytes(target.read_bytes()[:4], byteorder="little", signed=True)
    header = json.loads(target.read_bytes()[4 : 4 + length])
    assert {k: header[k] for k in METADATA} == METADATA  # what Ultralytics reads, unchanged
    assert target.read_bytes().endswith(b"serialised engine")


@pytest.mark.parametrize(
    "damage",
    [
        "onnx changed",
        "engine missing",
        "engine truncated",
        "header not json",
        "built before the hash",
    ],
)
def test_an_engine_is_rebuilt_unless_it_matches(
    tmp_path: Path, onnx_file: Path, damage: str
) -> None:
    target = tmp_path / "fp16.engine"
    engine.save(target, METADATA, onnx_file, b"serialised engine")
    if damage == "onnx changed":
        onnx_file.write_bytes(b"graph two")
    elif damage == "engine missing":
        target.unlink()
    elif damage == "engine truncated":
        target.write_bytes(target.read_bytes()[:10])
    elif damage == "header not json":
        target.write_bytes((5).to_bytes(4, "little", signed=True) + b"{oops" + b"engine")
    else:
        header = json.dumps(METADATA).encode()  # as engines were written up to v0.3.0rc6
        target.write_bytes(len(header).to_bytes(4, "little", signed=True) + header + b"engine")
    assert not engine.is_current(target, onnx_file)


def test_a_failed_write_leaves_the_old_file_and_no_partial_one(tmp_path: Path) -> None:
    target = tmp_path / "fp16.engine"
    target.write_bytes(b"old engine")
    with pytest.raises(TypeError):
        engine.write_atomically(target, [b"new", object()])  # the second part cannot be written
    assert target.read_bytes() == b"old engine"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fp16.engine"]
