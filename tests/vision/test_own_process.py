"""Each training run in its own process: the runner, without training anything.

The children run standard-library functions, which a spawned process can always import; the
real `train` goes through the same runner in the toy study (test_vision_study.py).
"""

from __future__ import annotations

import multiprocessing
import os
import signal
import sys
import threading
import time

import pytest

from edgeml.vision import train
from edgeml.vision.contracts import VisionError
from edgeml.vision.train import run_in_own_process, stop


def test_a_child_that_finishes_is_waited_for() -> None:
    started = time.monotonic()
    run_in_own_process(time.sleep, (0.5,), "a short sleep")
    assert time.monotonic() - started >= 0.5


@pytest.mark.parametrize(
    ("target", "args", "message"),
    [
        (sys.exit, (3,), "a failing run exited 3 in its own process"),
        (os.abort, (), "a failing run was killed by signal 6 in its own process"),
    ],
)
def test_a_child_that_fails_or_is_killed_is_an_error(
    target: object, args: tuple[object, ...], message: str
) -> None:
    with pytest.raises(VisionError, match=message):
        run_in_own_process(target, args, "a failing run")  # type: ignore[arg-type]


def test_a_stopped_child_gets_ctrl_c_and_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "SELF_STOP_S", 0.1)
    child = multiprocessing.get_context("spawn").Process(target=time.sleep, args=(60,))
    child.start()
    time.sleep(2)  # let it start sleeping, so Ctrl+C lands in Python and not during start-up
    started = time.monotonic()
    stop(child)
    assert not child.is_alive()
    assert child.exitcode == 1  # KeyboardInterrupt: stopped as Ctrl+C stops it, not killed
    assert time.monotonic() - started < 10


def test_stopping_this_process_stops_its_child_first(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "SELF_STOP_S", 0.1)
    # SIGINT to this process alone, as `pkill -INT -f "bin/edgeml vision study"` sends it.
    timer = threading.Timer(2.0, os.kill, (os.getpid(), signal.SIGINT))
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            run_in_own_process(time.sleep, (60,), "a long run")
    finally:
        timer.cancel()
    assert multiprocessing.active_children() == []
