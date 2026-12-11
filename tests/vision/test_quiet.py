"""Waiting for a quiet machine before timing, and recording how busy it was."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from edgeml.vision import quiet, report
from edgeml.vision.bench import warmup_samples
from edgeml.vision.contracts import Truth, VisionError
from edgeml.vision.quiet import CpuTimes, Probe, busy, busy_share, read_cpu, wait_for_quiet
from edgeml.vision.visdrone import Sample

TICKS = 2400  # one second of 24 CPUs at 100 ticks per second


class FakeMachine:
    """CPU readings whose busy share in each one-second window is given; sleeping moves time."""

    def __init__(self, shares: list[float]) -> None:
        self.shares, self.now, self.busy, self.total = shares, 0.0, 0, 0

    def read(self) -> CpuTimes:
        return CpuTimes(self.busy, self.total)

    def sleep(self, seconds: float) -> None:
        share = self.shares.pop(0) if len(self.shares) > 1 else self.shares[0]
        self.total += round(TICKS * seconds)
        self.busy += round(TICKS * seconds * share)
        self.now += seconds

    def clock(self) -> float:
        return self.now


@pytest.fixture
def real_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """The study's own limits, which the other tests shorten."""
    monkeypatch.setattr(quiet, "WINDOW_S", 1.0)
    monkeypatch.setattr(quiet, "TIMEOUT_S", 60.0)


def test_proc_stat_is_read_as_busy_and_total_ticks(tmp_path: Path) -> None:
    stat = tmp_path / "stat"
    stat.write_text("cpu  100 5 50 800 20 3 2 0 0 0\ncpu0 1 2 3 4 5 6 7 8 0 0\n")
    assert read_cpu(stat) == CpuTimes(busy=160, total=980)  # idle and iowait are not busy
    assert read_cpu(tmp_path / "missing") is None  # not Linux: the load is unknown
    stat.write_text("intr 1 2 3\n")
    with pytest.raises(VisionError, match="not the format Linux writes"):
        read_cpu(stat)


def test_the_busy_share_is_busy_time_over_all_time() -> None:
    assert busy_share(CpuTimes(0, 0), CpuTimes(600, 2400)) == 0.25
    assert busy_share(CpuTimes(5, 10), CpuTimes(5, 10)) is None  # no time passed: unknown


@pytest.mark.usefixtures("real_limits")
@pytest.mark.parametrize(
    ("shares", "waited", "share"),
    [
        ([0.02], 1.0, 0.02),  # quiet at once: one reading
        ([0.6, 0.5, 0.04], 3.0, 0.04),  # busy for two readings, then quiet
        ([0.5], 60.0, 0.5),  # never quiet: times anyway after the limit, and says so
    ],
)
def test_timing_waits_for_a_quiet_machine_up_to_a_limit(
    shares: list[float], waited: float, share: float
) -> None:
    machine = FakeMachine(shares)
    found = wait_for_quiet(machine.read, machine.sleep, machine.clock)
    assert (found.waited_s, found.busy_share) == (waited, share)


def test_without_proc_stat_nothing_waits() -> None:
    assert wait_for_quiet(lambda: None).busy_share is None


def test_a_probe_reports_the_machine_and_this_process() -> None:
    machine = FakeMachine([0.3])
    probe = Probe.start(machine.read)
    machine.sleep(1.0)
    found = probe.stop(machine.read)
    assert found["busy_during"] == 0.3
    assert found["this_process_during"] is not None
    assert 0.0 <= found["this_process_during"] <= 1.0


@pytest.mark.parametrize(
    ("machine", "flagged"),
    [
        ({"busy_before": 0.35, "busy_during": 0.4, "this_process_during": 0.35}, True),
        ({"busy_before": 0.02, "busy_during": 0.6, "this_process_during": 0.3}, True),
        ({"busy_before": 0.02, "busy_during": 0.4, "this_process_during": 0.35}, False),
        ({"busy_before": None, "busy_during": None, "this_process_during": 0.3}, False),
        (None, False),  # scored before the load was recorded
    ],
)
def test_a_run_counts_as_busy_if_the_machine_was_busy_before_or_others_during(
    machine: dict[str, float | None] | None, flagged: bool
) -> None:
    assert busy(machine) is flagged


def test_the_report_names_runs_timed_on_a_busy_machine() -> None:
    rows = [
        {
            "key": "calm",
            "extra": {
                "machine": {"busy_before": 0.01, "busy_during": 0.3, "this_process_during": 0.29}
            },
        },
        {
            "key": "busy",
            "extra": {
                "machine": {"busy_before": 0.5, "busy_during": 0.9, "this_process_during": 0.3}
            },
        },
        {"key": "old", "extra": {}},
    ]
    note = report.busy_note(rows)
    assert "`busy` (busy 50% before" in note
    assert "`calm`" not in note
    assert "`old`" not in note
    assert report.busy_note(rows[:1]) == ""


def sample(name: str, width: int, height: int) -> Sample:
    empty = np.zeros((0, 4))
    return Sample(Path(f"{name}.jpg"), Truth(name, width, height, empty, np.zeros(0, int), empty))


def test_the_warm_up_covers_every_image_size_once() -> None:
    samples = [
        sample("a", 1360, 765),
        sample("b", 1360, 765),
        sample("c", 1920, 1080),
        sample("d", 1360, 765),
        sample("e", 960, 540),
        sample("f", 1920, 1080),
    ]
    names = [s.truth.image_id for s in warmup_samples(samples, 2)]
    assert names == ["a", "b", "c", "e"]  # the first two, then each size not yet seen
    assert warmup_samples(samples, 0) == []  # no warm-up asked for, none given
