"""The core must run without TensorFlow or a TFLite runtime installed.

A child interpreter blocks those packages, then imports every core module. A core module that
imports one of them, directly or through another module, fails this test.
"""

from __future__ import annotations

import subprocess
import sys

HEAVY = (
    "tensorflow",
    "tf_keras",
    "tensorflow_model_optimization",
    "ai_edge_litert",
    "tflite_micro",
)
CORE = (
    "edgeml.cli",
    "edgeml.runs",
    "edgeml.sensors.contracts",
    "edgeml.sensors.evaluate",
    "edgeml.sensors.metrics",
    "edgeml.sensors.preprocess",
    "edgeml.sensors.report",
    "edgeml.sensors.scoring",
    "edgeml.sensors.selection",
    "edgeml.sensors.skab",
    "edgeml.sensors.synthetic",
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


def test_the_core_imports_without_tensorflow_or_tflite_runtimes() -> None:
    result = import_with_heavy_packages_blocked(CORE)
    assert result.returncode == 0, result.stderr


def test_the_check_itself_catches_a_heavy_import() -> None:
    result = import_with_heavy_packages_blocked(("edgeml.sensors.tfenv",))
    assert result.returncode != 0
    assert "ModuleNotFoundError" in result.stderr or "ImportError" in result.stderr
