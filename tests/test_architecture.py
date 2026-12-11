"""The core must run without the heavy runtimes installed.

A child interpreter blocks those packages, then imports every core module. A core module that
imports one of them, directly or through another module, fails this test. The vision and
geometry cores are NumPy only: no torch, Ultralytics, SAHI, ONNX, TensorRT or OpenCV.
"""

from __future__ import annotations

import os
import subprocess
import sys

HEAVY = (
    "tensorflow",
    "tf_keras",
    "tensorflow_model_optimization",
    "ai_edge_litert",
    "tflite_micro",
    "torch",
    "torchvision",
    "ultralytics",
    "sahi",
    "albumentations",
    "onnx",
    "onnxruntime",
    "tensorrt",
    "modelopt",
    "torch_pruning",
    "cv2",
    "PIL",
)
CORE = (
    "edgeml.cli",
    "edgeml.geometry.contracts",
    "edgeml.geometry.fitting",
    "edgeml.geometry.lens",
    "edgeml.geometry.report",
    "edgeml.runs",
    "edgeml.sensors.contracts",
    "edgeml.sensors.cortexm",
    "edgeml.sensors.evaluate",
    "edgeml.sensors.metrics",
    "edgeml.sensors.preprocess",
    "edgeml.sensors.report",
    "edgeml.sensors.scoring",
    "edgeml.sensors.selection",
    "edgeml.sensors.skab",
    "edgeml.sensors.synthetic",
    "edgeml.vision.boxes",
    "edgeml.vision.config",
    "edgeml.vision.contracts",
    "edgeml.vision.evaluate",
    "edgeml.vision.report",
    "edgeml.vision.selection",
    "edgeml.vision.tiling",
    "edgeml.vision.quiet",
    "edgeml.vision.timing",
)


def import_with_heavy_packages_blocked(
    modules: tuple[str, ...],
) -> subprocess.CompletedProcess[str]:
    # sys.modules[name] = None makes any later `import name` raise ImportError.
    blocked = "".join(f"sys.modules[{name!r}] = None\n" for name in HEAVY)
    imports = "".join(f"import {module}\n" for module in modules)
    return subprocess.run(  # noqa: S603 (fixed arguments: this interpreter and constant code)
        [sys.executable, "-I", "-c", f"import sys\n{blocked}{imports}"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_the_core_imports_without_the_heavy_runtimes() -> None:
    result = import_with_heavy_packages_blocked(CORE)
    assert result.returncode == 0, result.stderr


def test_the_check_itself_catches_a_heavy_import() -> None:
    result = import_with_heavy_packages_blocked(("edgeml.sensors.tfenv",))
    assert result.returncode != 0
    assert "ModuleNotFoundError" in result.stderr or "ImportError" in result.stderr


def test_the_check_catches_a_heavy_vision_import() -> None:
    result = import_with_heavy_packages_blocked(("edgeml.vision.runtimes",))
    assert result.returncode != 0


def test_the_check_catches_opencv_in_the_geometry_adapters() -> None:
    result = import_with_heavy_packages_blocked(("edgeml.geometry.measure",))
    assert result.returncode != 0


def test_the_vision_path_never_hides_the_gpu() -> None:
    """TensorFlow's CPU-only set-up (edgeml.sensors.tfenv) hides every GPU from its process, so
    the vision commands and the GPU tests must never import it."""
    code = (
        "import os, sys\n"
        "import edgeml.cli, edgeml.vision.study, edgeml.vision.runtimes, edgeml.vision.export\n"
        "assert 'edgeml.sensors.tfenv' not in sys.modules, 'the vision path imported tfenv'\n"
        "assert 'CUDA_VISIBLE_DEVICES' not in os.environ, os.environ['CUDA_VISIBLE_DEVICES']\n"
    )
    environment = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    result = subprocess.run(  # noqa: S603 (this interpreter and constant code)
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=environment,
    )
    assert result.returncode == 0, result.stderr
