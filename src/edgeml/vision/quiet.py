"""Is the machine quiet enough to time on? The whole machine's CPU load, from Linux's /proc/stat.

A latency measured while another process, or a leftover thread of this one, keeps the CPU busy is
not the model's latency: in the smoke study, ONNX Runtime on the CPU timed ten times slower
straight after the TensorRT builds than a minute later. So before each timed pass the scorer
waits, up to `TIMEOUT_S`, for the machine to go quiet, and records how busy it was before and
during the pass; the report names every run timed on a busy machine. Where /proc/stat does not
exist the load is unknown and nothing waits.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from edgeml.vision.contracts import VisionError

QUIET_SHARE = 0.10  # below this share of all CPUs busy, the machine counts as quiet
WINDOW_S = 1.0  # how long one reading of the load lasts
TIMEOUT_S = 60.0  # after this long, time anyway: the record shows the machine was busy
PROC_STAT = Path("/proc/stat")


@dataclass(frozen=True)
class CpuTimes:
    """Cumulative CPU time of the whole machine in clock ticks: busy, and in total."""

    busy: int
    total: int


def read_cpu(path: Path = PROC_STAT) -> CpuTimes | None:
    """The machine's CPU times from the first line of /proc/stat; None where it does not exist."""
    try:
        first = path.read_text().split("\n", 1)[0].split()
    except FileNotFoundError:
        return None
    if len(first) < 9 or first[0] != "cpu":  # the name, then at least 8 counters
        raise VisionError(f"{path}: not the format Linux writes: {' '.join(first[:3])!r}")
    user, nice, system, idle, iowait, irq, softirq, steal = (int(v) for v in first[1:9])
    total = user + nice + system + idle + iowait + irq + softirq + steal
    return CpuTimes(busy=total - idle - iowait, total=total)


def busy_share(start: CpuTimes, end: CpuTimes) -> float | None:
    """The share of all CPUs busy between two readings, 0..1; None if no time passed."""
    elapsed = end.total - start.total
    if elapsed <= 0:
        return None
    return round(min(1.0, max(0.0, (end.busy - start.busy) / elapsed)), 3)


@dataclass(frozen=True)
class Quiet:
    waited_s: float
    busy_share: float | None  # over the last reading before timing; None where unknown


def wait_for_quiet(
    read: Callable[[], CpuTimes | None] = read_cpu,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> Quiet:
    """Wait until one reading's busy share is below `QUIET_SHARE`, for at most `TIMEOUT_S`."""
    started = clock()
    while True:
        before = read()
        if before is None:
            return Quiet(0.0, None)
        sleep(WINDOW_S)
        after = read()
        share = busy_share(before, after) if after is not None else None
        waited = round(clock() - started, 1)
        if share is None or share < QUIET_SHARE or waited >= TIMEOUT_S:
            return Quiet(waited, share)


@dataclass(frozen=True)
class Probe:
    """Started before a timed pass; `stop` says how busy the machine and this process were."""

    cpu: CpuTimes | None
    process_s: float
    wall_s: float

    @classmethod
    def start(cls, read: Callable[[], CpuTimes | None] = read_cpu) -> Probe:
        return cls(read(), time.process_time(), time.monotonic())

    def stop(self, read: Callable[[], CpuTimes | None] = read_cpu) -> dict[str, float | None]:
        end = read()
        process_s, wall_s = time.process_time() - self.process_s, time.monotonic() - self.wall_s
        machine = busy_share(self.cpu, end) if self.cpu is not None and end is not None else None
        mine = process_s / (wall_s * (os.cpu_count() or 1)) if wall_s > 0 else 0.0
        return {"busy_during": machine, "this_process_during": round(min(1.0, mine), 3)}


def busy(machine: dict[str, float | None] | None) -> bool:
    """Whether a run's record says it was timed on a busy machine: busy before, or other
    processes busy during. A run recorded before these readings existed counts as not busy."""
    if not machine:
        return False
    before = machine.get("busy_before")
    during, mine = machine.get("busy_during"), machine.get("this_process_during")
    others = during - mine if during is not None and mine is not None else None
    return any(v is not None and v >= QUIET_SHARE for v in (before, others))
