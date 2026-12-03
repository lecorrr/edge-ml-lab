"""Run a model once in a given tensor arena; exit 0 if it fits.

Runs in a child process of `runtimes.minimal_arena_bytes` because TFLite Micro can crash
(SIGSEGV) rather than fail cleanly when the arena is too small.

Usage: python -I -m edgeml.sensors.arena_probe MODEL_PATH ARENA_BYTES
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

EXIT_FITS = 0
EXIT_USAGE = 2


def allocate_and_run(model: bytes, arena_bytes: int) -> None:
    """Allocate the model and run one all-zero input; raises if TFLite Micro refuses."""
    from tflite_micro.python.tflite_micro import runtime

    interpreter = runtime.Interpreter.from_bytes(model, arena_size=arena_bytes)
    details = interpreter.get_input_details(0)
    interpreter.set_input(np.zeros(details["shape"], dtype=details["dtype"]), 0)
    interpreter.invoke()


def main(argv: list[str]) -> int:
    if len(argv) != 2 or not argv[1].isdigit():
        sys.stderr.write(__doc__ or "")
        return EXIT_USAGE
    allocate_and_run(Path(argv[0]).read_bytes(), int(argv[1]))
    return EXIT_FITS


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
