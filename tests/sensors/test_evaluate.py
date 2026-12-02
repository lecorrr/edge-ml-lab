"""The evaluation harness and the synthetic validation episodes, with stand-in models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from edgeml.sensors import synthetic
from edgeml.sensors.contracts import (
    CALIBRATION_ROWS,
    WINDOW,
    Experiment,
    FloatArray,
    SensorsError,
)
from edgeml.sensors.evaluate import evaluate


@dataclass
class Flat:
    """Reconstructs every window as all zeros: the residual is the window's own size."""

    name: str = "flat"

    def reconstruct(self, windows: FloatArray) -> FloatArray:
        return np.zeros_like(windows)


@dataclass
class Perfect:
    name: str = "perfect"

    def reconstruct(self, windows: FloatArray) -> FloatArray:
        return windows.copy()


def normal_rows(rng: np.random.Generator, n: int = 3000, channels: int = 3) -> FloatArray:
    return rng.normal(0.0, 1.0, (n, channels)).astype(np.float32)


def shifted(name: str, rng: np.random.Generator, shift: float) -> Experiment:
    rows = normal_rows(rng, 1000)
    labels = np.zeros(1000, dtype=np.int8)
    rows[700:900] += shift
    labels[700:900] = 1
    return Experiment(name, name.split("/", maxsplit=1)[0], rows, labels)


def test_a_large_shift_is_found_and_normal_rows_stay_quiet() -> None:
    rng = np.random.default_rng(1)
    experiments = [shifted(f"g{i % 2}/{i}", rng, 25.0) for i in range(4)]
    result = evaluate(experiments, lambda _: Flat(), np.random.default_rng(0))
    assert result.model == "flat"
    assert result.pooled.tp > 0
    assert result.pooled.far < 1.0
    assert set(result.by_group) == {"g0", "g1"}
    summary = result.summary()
    assert summary["experiments"] == 4
    assert result.f1_interval[0] <= result.pooled.f1 <= result.f1_interval[1]


def test_a_model_that_reconstructs_everything_raises_no_alarm() -> None:
    rng = np.random.default_rng(2)
    experiments = [shifted(f"g/{i}", rng, 25.0) for i in range(3)]
    result = evaluate(experiments, lambda _: Perfect(), np.random.default_rng(0))
    assert result.pooled.tp == 0
    assert result.pooled.fp == 0


def test_evaluate_needs_experiments() -> None:
    with pytest.raises(SensorsError, match="no experiments"):
        evaluate([], lambda _: Flat(), np.random.default_rng(0))


@pytest.mark.parametrize("kind", list(synthetic.Kind))
def test_each_injection_kind_changes_only_its_labelled_rows(kind: synthetic.Kind) -> None:
    rng = np.random.default_rng(3)
    rows = normal_rows(rng, 1000)
    injection = synthetic.Injection(kind, channel=1, start=600, length=150, magnitude=5.0)
    episode = synthetic.inject(rows, injection, rng)
    changed = np.flatnonzero(np.any(episode.rows != rows, axis=1))
    assert changed.min() >= 600
    assert changed.max() < 750
    assert episode.anomaly.sum() == 150
    assert np.array_equal(episode.rows[:, [0, 2]], rows[:, [0, 2]])


def test_injections_outside_the_scored_rows_are_refused() -> None:
    rows = normal_rows(np.random.default_rng(4), 1000)
    for start, channel in ((CALIBRATION_ROWS - 1, 0), (900, 0), (600, 5)):
        injection = synthetic.Injection(synthetic.Kind.DRIFT, channel, start, 150, 3.0)
        with pytest.raises(SensorsError):
            synthetic.inject(rows, injection, np.random.default_rng(0))


def test_episodes_cover_every_kind_and_look_like_skab_experiments() -> None:
    rng = np.random.default_rng(5)
    made = synthetic.episodes(normal_rows(rng, 4000), rng, count=10)
    assert {e.group for e in made} == {f"synthetic-{k}" for k in synthetic.Kind}
    for episode in made:
        share = episode.scored_labels.mean()
        assert 0.29 <= share <= 0.51
        assert episode.anomaly[:CALIBRATION_ROWS].sum() == 0
    with pytest.raises(SensorsError, match="cannot fill"):
        synthetic.episodes(normal_rows(rng, 500), rng)


def test_golden_windows_are_seeded_and_half_of_them_alarm() -> None:
    first = synthetic.golden_windows(channels=8)
    assert first.shape == (6, WINDOW, 8)
    assert first.dtype == np.float32
    np.testing.assert_array_equal(first, synthetic.golden_windows(channels=8))
    peaks = np.abs(first[:, :, 0]).max(axis=1)
    assert (peaks[3:] > 4).all()  # a +6 spike on a sine that may sit near -1
    assert (peaks[:3] < 2.5).all()
    with pytest.raises(SensorsError, match="at least 2 channels"):
        synthetic.golden_windows(channels=1)


def test_the_golden_stream_is_seeded_raw_scale_data_with_a_scored_anomaly() -> None:
    stream = synthetic.golden_stream(channels=8)
    again = synthetic.golden_stream(channels=8)
    np.testing.assert_array_equal(stream.rows, again.rows)
    assert stream.rows.shape == (700, 8)
    # Raw sensor scale, not standardised: the device's own standardisation has work to do.
    assert np.abs(stream.calibration.mean(axis=0)).max() > 5
    assert stream.anomaly[:CALIBRATION_ROWS].sum() == 0
    assert 0 < stream.scored_labels.sum() < stream.scored_labels.size
    with pytest.raises(SensorsError, match="needs a channel"):
        synthetic.golden_stream(channels=8, rows=CALIBRATION_ROWS + 10)
