"""From reconstructions to per-row alarms, following SKAB's published Conv-AE notebook.

Keeping SKAB's residual, threshold and window rule unchanged is what makes our numbers
comparable with its leaderboard; the model is the only thing we change.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from edgeml.sensors.contracts import FloatArray, LabelArray, SensorsError

# SKAB's upper control limit: the 0.999 quantile of the calibration residuals, times 4/3.
UCL_QUANTILE = 0.999
UCL_FACTOR = 4 / 3


def residuals(windows: FloatArray, reconstructions: FloatArray) -> npt.NDArray[np.float64]:
    """Per window: the mean absolute error over time, summed over channels."""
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
    """SKAB's rule, vectorised: row i is anomalous when windows i-window+1 .. i-1 all alarm.

    The notebook checks data_idx in range(window - 1, len(alarms) - window + 1) with
    np.all(alarms[data_idx - window + 1 : data_idx]), and marks row data_idx. That run of
    window - 1 alarms is a sliding sum equal to window - 1.
    """
    if window < 2:
        raise SensorsError(f"the window rule needs a window of at least 2, got {window}")
    if alarms.ndim != 1 or alarms.shape[0] != rows - window + 1:
        raise SensorsError(
            f"{rows} rows need {rows - window + 1} window alarms, got {alarms.shape}"
        )
    prediction = np.zeros(rows, dtype=np.int8)
    starts = alarms.shape[0] - 2 * window + 2  # how many data_idx values the notebook visits
    if starts <= 0:
        return prediction
    run = np.convolve(alarms.astype(np.int32), np.ones(window - 1, dtype=np.int32), mode="valid")
    hits = np.flatnonzero(run[:starts] == window - 1)
    prediction[hits + window - 1] = 1
    return prediction
