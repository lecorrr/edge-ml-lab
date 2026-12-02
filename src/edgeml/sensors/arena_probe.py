"""One tensor-arena probe, run in a child process by `runtimes.minimal_arena_bytes`.

TFLite Micro can crash the whole process (SIGSEGV), not only report an error, when its arena is
too small: it does on the channel-pruned student at some sizes. So every probe runs in its own
process, and any exit other than 0, a signal included, means "does not fit".

Usage: python -I -m edgeml.sensors.arena_probe MODEL_PATH ARENA_BYTES
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

EXIT_FITS = 0
EXIT_USAGE = 2


def allocate_and_run(model: bytes, arena_bytes: int) -> None:
    """Allocate the model in `arena_bytes` and run one all-zero input; raises if refused."""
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
