"""The one preprocessing path: standardise on the calibration rows, then cut windows.

Training, every evaluation backend and the firmware use exactly this, so a model never sees
data prepared differently from what it was trained on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from edgeml.sensors.contracts import WINDOW, FloatArray, SensorsError

# scikit-learn's StandardScaler treats a scale below 10 machine epsilons as zero variance and uses
# 1.0 instead; SKAB's baselines were scored that way, and a constant sensor must not divide by ~0.
_ZERO_VARIANCE = 10 * np.finfo(np.float64).eps


@dataclass(frozen=True)
class Standardizer:
    """Per-channel mean and scale fitted on calibration rows."""

    mean: FloatArray
    scale: FloatArray

    @classmethod
    def fit(cls, rows: FloatArray) -> Standardizer:
        if rows.ndim != 2 or rows.shape[0] < 2:
            raise SensorsError(f"need at least 2 rows of 2-D data to fit, got shape {rows.shape}")
        values = rows.astype(np.float64)
        std = values.std(axis=0)
        scale = np.where(std < _ZERO_VARIANCE, 1.0, std)
        return cls(values.mean(axis=0).astype(np.float32), scale.astype(np.float32))

    def apply(self, rows: FloatArray) -> FloatArray:
        if rows.ndim != 2 or rows.shape[1] != self.mean.shape[0]:
            raise SensorsError(f"expected (rows, {self.mean.shape[0]}) data, got {rows.shape}")
        return ((rows - self.mean) / self.scale).astype(np.float32)


def windows(rows: FloatArray, length: int = WINDOW) -> FloatArray:
    """Every run of `length` consecutive rows, stride 1, as (count, length, channels)."""
    if rows.ndim != 2:
        raise SensorsError(f"rows must be 2-D, got shape {rows.shape}")
    if rows.shape[0] < length:
        raise SensorsError(f"{rows.shape[0]} rows cannot fill a window of {length}")
    view = np.lib.stride_tricks.sliding_window_view(rows, length, axis=0)
    # sliding_window_view puts the window axis last: (count, channels, length).
    return np.ascontiguousarray(view.transpose(0, 2, 1), dtype=np.float32)
