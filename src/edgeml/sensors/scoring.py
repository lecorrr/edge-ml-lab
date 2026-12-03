"""Residuals, the alarm threshold and the window rule, as in SKAB's Conv-AE notebook."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from edgeml.sensors.contracts import FloatArray, LabelArray, SensorsError

UCL_QUANTILE = 0.999
UCL_FACTOR = 4 / 3


def residuals(windows: FloatArray, reconstructions: FloatArray) -> npt.NDArray[np.float64]:
    """Per window: mean absolute error over time, summed over channels."""
    if windows.ndim != 3:
        raise SensorsError(f"windows must be (count, length, channels), got {windows.shape}")
    if reconstructions.shape != windows.shape:
        raise SensorsError(
            f"reconstruction shape {reconstructions.shape} differs from windows {windows.shape}"
        )
    error = np.abs(windows.astype(np.float64) - reconstructions.astype(np.float64))
    return np.asarray(error.mean(axis=1).sum(axis=1), dtype=np.float64)


def upper_control_limit(calibration_residuals: npt.NDArray[np.float64]) -> float:
    if calibration_residuals.size == 0 or not np.isfinite(calibration_residuals).all():
        raise SensorsError("calibration residuals must be a non-empty set of finite values")
    return float(np.quantile(calibration_residuals, UCL_QUANTILE) * UCL_FACTOR)


def window_rule(alarms: npt.NDArray[np.bool_], window: int, rows: int) -> LabelArray:
    """Mark row i when windows i - window + 1 .. i - 1 all alarm.

    A vectorised form of the notebook's loop over range(window - 1, len(alarms) - window + 1).
    """
    if window < 2:
        raise SensorsError(f"the window rule needs a window of at least 2, got {window}")
    if alarms.ndim != 1 or alarms.shape[0] != rows - window + 1:
        raise SensorsError(
            f"{rows} rows need {rows - window + 1} window alarms, got {alarms.shape}"
        )
    prediction = np.zeros(rows, dtype=np.int8)
    starts = alarms.shape[0] - 2 * window + 2
    if starts <= 0:
        return prediction
    run = np.convolve(alarms.astype(np.int32), np.ones(window - 1, dtype=np.int32), mode="valid")
    hits = np.flatnonzero(run[:starts] == window - 1)
    prediction[hits + window - 1] = 1
    return prediction
