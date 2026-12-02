"""Anomalies injected into normal recordings, for choosing models without SKAB's labels.

SKAB has no validation split, and every labelled row belongs to the leaderboard's test set.
Choosing a model or a distillation weight on those labels would make the final score optimistic,
so choices are made on these synthetic episodes and SKAB's labels are used once, at the end.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from edgeml.sensors.contracts import (
    CALIBRATION_ROWS,
    WINDOW,
    Experiment,
    FloatArray,
    SensorsError,
)


class Kind(StrEnum):
    SPIKES = "spikes"  # isolated outliers, like a loose connector
    LEVEL_SHIFT = "level_shift"  # a step change, like a closed valve
    DRIFT = "drift"  # a slow ramp, like a heating bearing
    NOISE_BURST = "noise_burst"  # more variance, like an imbalanced rotor
    STUCK = "stuck"  # a frozen reading, like a failed sensor


@dataclass(frozen=True)
class Injection:
    kind: Kind
    channel: int
    start: int
    length: int
    magnitude: float  # in standard deviations of the channel's calibration rows


def inject(rows: FloatArray, injection: Injection, rng: np.random.Generator) -> Experiment:
    """A copy of `rows` with one anomaly applied, labelled over its whole extent."""
    n, channels = rows.shape
    end = injection.start + injection.length
    if not 0 <= injection.channel < channels:
        raise SensorsError(f"channel {injection.channel} outside 0..{channels - 1}")
    if injection.start < CALIBRATION_ROWS or end > n or injection.length < 1:
        raise SensorsError(f"anomaly {injection.start}..{end} must lie in the scored rows")
    out = rows.astype(np.float32, copy=True)
    channel = out[:, injection.channel]
    sigma = float(out[:CALIBRATION_ROWS, injection.channel].std()) or 1.0
    size = injection.magnitude * sigma
    segment = slice(injection.start, end)
    match injection.kind:
        case Kind.SPIKES:
            hits = rng.random(injection.length) < 0.2
            hits[0] = True  # at least one spike, or the label would describe nothing
            channel[segment] += np.where(hits, size, 0.0).astype(np.float32)
        case Kind.LEVEL_SHIFT:
            channel[segment] += size
        case Kind.DRIFT:
            channel[segment] += np.linspace(0.0, size, injection.length, dtype=np.float32)
        case Kind.NOISE_BURST:
            channel[segment] += rng.normal(0.0, size, injection.length).astype(np.float32)
        case Kind.STUCK:
            channel[segment] = channel[injection.start]
    labels = np.zeros(n, dtype=np.int8)
    labels[segment] = 1
    name = f"synthetic/{injection.kind}-ch{injection.channel}-at{injection.start}"
    return Experiment(name=name, group=f"synthetic-{injection.kind}", rows=out, anomaly=labels)


def episodes(
    normal: FloatArray, rng: np.random.Generator, count: int = 25, length: int = 1000
) -> list[Experiment]:
    """Cut `count` episodes from a normal recording and put one anomaly in each.

    Each episode is shaped like a SKAB experiment: 400 clean calibration rows, then scored rows
    whose anomaly covers 30-50% of them, about SKAB's own share.
    """
    if normal.shape[0] < length:
        raise SensorsError(f"{normal.shape[0]} normal rows cannot fill an episode of {length}")
    kinds = list(Kind)
    result = []
    for i in range(count):
        offset = int(rng.integers(0, normal.shape[0] - length + 1))
        scored = length - CALIBRATION_ROWS
        anomaly_length = int(rng.integers(int(0.3 * scored), int(0.5 * scored) + 1))
        start = CALIBRATION_ROWS + int(rng.integers(0, scored - anomaly_length + 1))
        injection = Injection(
            kind=kinds[i % len(kinds)],
            channel=int(rng.integers(0, normal.shape[1])),
            start=start,
            length=anomaly_length,
            magnitude=float(rng.uniform(3.0, 6.0)),
        )
        result.append(inject(normal[offset : offset + length], injection, rng))
    return result


def golden_windows(channels: int, count: int = 6, seed: int = 7) -> FloatArray:
    """Standardised test windows for the firmware, from a seeded signal, not from SKAB (GPL-3.0).

    The second half carry a spike on channel 0 and a step on channel 1, so the golden outputs
    cover quiet and alarming inputs alike.
    """
    if channels < 2 or count < 2:
        raise SensorsError("golden windows need at least 2 channels and 2 windows")
    rng = np.random.default_rng(seed)
    t = np.arange(WINDOW, dtype=np.float32)
    phases = rng.uniform(0, 2 * np.pi, (count, 1, channels))
    out = np.sin(t[None, :, None] / 8 + phases) + 0.2 * rng.normal(size=(count, WINDOW, channels))
    out[count // 2 :, WINDOW // 2, 0] += 6.0
    out[count // 2 :, WINDOW // 2 :, 1] += 3.0
    return out.astype(np.float32)


def golden_stream(channels: int, rows: int = 700, seed: int = 11) -> Experiment:
    """A raw recording for the firmware's streaming check, from a seeded signal, not from SKAB.

    Channels get different offsets and scales, as real sensors do, so the device's own
    standardisation is exercised; a level shift on channel 0 in the scored part makes alarms.
    """
    if channels < 1 or rows < CALIBRATION_ROWS + 3 * WINDOW:
        raise SensorsError(
            f"a golden stream needs a channel and {CALIBRATION_ROWS + 3 * WINDOW} rows"
        )
    rng = np.random.default_rng(seed)
    t = np.arange(rows, dtype=np.float64)[:, None]
    periods = rng.uniform(20, 120, channels)
    phases = rng.uniform(0, 2 * np.pi, channels)
    clean = np.sin(2 * np.pi * t / periods + phases) + 0.3 * rng.normal(size=(rows, channels))
    raw = rng.uniform(-50, 50, channels) + rng.uniform(0.5, 5, channels) * clean
    start = CALIBRATION_ROWS + (rows - CALIBRATION_ROWS) // 3
    shift = Injection(Kind.LEVEL_SHIFT, 0, start, (rows - start) // 2, magnitude=6.0)
    return inject(raw.astype(np.float32), shift, rng)
