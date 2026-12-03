"""Types and conventions shared by the sensors track. No TensorFlow here.

Windows are float32 arrays shaped (count, WINDOW, channels) in SKAB_CHANNELS order. An int8 model
sees them through `quantize`, which rounds half away from zero in double with the same formula
as the firmware's `Quantize`; NumPy's own `round` goes to even and would disagree on every half.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float32]
LabelArray = npt.NDArray[np.int8]
Int8Array = npt.NDArray[np.int8]

SKAB_CHANNELS: tuple[str, ...] = (
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS",
)

# SKAB's protocol: each experiment's first 400 rows train (or calibrate), the rest is scored.
CALIBRATION_ROWS = 400
# SKAB's N_STEPS: one window is 60 consecutive rows, about a minute at 1 Hz.
WINDOW = 60


class SensorsError(Exception):
    """Base error of the sensors track."""


@dataclass(frozen=True)
class Experiment:
    """One recording: rows of sensor values and a 0/1 anomaly label per row."""

    name: str
    group: str
    rows: FloatArray
    anomaly: LabelArray

    def __post_init__(self) -> None:
        if self.rows.ndim != 2:
            raise SensorsError(f"{self.name}: rows must be 2-D, got shape {self.rows.shape}")
        if self.anomaly.shape != (self.rows.shape[0],):
            raise SensorsError(
                f"{self.name}: {self.rows.shape[0]} rows but {self.anomaly.shape} labels"
            )
        if not np.isfinite(self.rows).all():
            raise SensorsError(f"{self.name}: rows contain NaN or infinity")
        if not np.isin(self.anomaly, (0, 1)).all():
            raise SensorsError(f"{self.name}: labels must be 0 or 1")
        if self.rows.shape[0] < CALIBRATION_ROWS + 2 * WINDOW:
            raise SensorsError(
                f"{self.name}: {self.rows.shape[0]} rows, need at least "
                f"{CALIBRATION_ROWS + 2 * WINDOW} to calibrate and score"
            )

    @property
    def calibration(self) -> FloatArray:
        return self.rows[:CALIBRATION_ROWS]

    @property
    def scored(self) -> FloatArray:
        return self.rows[CALIBRATION_ROWS:]

    @property
    def scored_labels(self) -> LabelArray:
        return self.anomaly[CALIBRATION_ROWS:]


class Reconstructor(Protocol):
    """Anything that maps windows to their reconstruction: a Keras model, a TFLite file, TFLM."""

    @property
    def name(self) -> str: ...

    def reconstruct(self, windows: FloatArray) -> FloatArray: ...


@dataclass(frozen=True)
class QuantParams:
    """Affine int8 quantisation: real = scale * (q - zero_point)."""

    scale: float
    zero_point: int

    def __post_init__(self) -> None:
        if not (self.scale > 0 and np.isfinite(self.scale)):
            raise SensorsError(f"quantisation scale must be positive, got {self.scale}")
        if not -128 <= self.zero_point <= 127:
            raise SensorsError(f"int8 zero point must be in -128..127, got {self.zero_point}")


def quantize(values: FloatArray, params: QuantParams) -> Int8Array:
    """Float to int8: divide in double, round half away from zero, saturate at the int8 range.

    firmware/common/detector.cc `Quantize` repeats this formula operation by operation.
    """
    scaled = np.asarray(values, dtype=np.float64) / params.scale
    rounded = np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)
    result: Int8Array = np.clip(rounded + params.zero_point, -128, 127).astype(np.int8)
    return result


def dequantize(values: Int8Array, params: QuantParams) -> FloatArray:
    return ((values.astype(np.float32) - params.zero_point) * params.scale).astype(np.float32)


class Stage(StrEnum):
    BASELINE = "baseline"
    TEACHER = "teacher"
    STUDENT = "student"
    INT8 = "int8 (TFLite Micro)"


@dataclass(frozen=True)
class ResultRow:
    """One trained or converted model, as the study recorded it.

    `selection_f1` is measured on synthetic episodes and chose between models; `test` is the
    evaluation on SKAB's labelled rows, which chose nothing.
    """

    name: str
    stage: Stage
    seed: int | None
    selection_f1: float | None
    test: dict[str, Any]
    extra: dict[str, Any] = field(default_factory=dict)
