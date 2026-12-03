"""The NumPy core of the sensors package: preprocessing, scoring, metrics, quantisation."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from edgeml.sensors.contracts import (
    CALIBRATION_ROWS,
    Experiment,
    QuantParams,
    SensorsError,
    dequantize,
    quantize,
)
from edgeml.sensors.metrics import Confusion, bootstrap_interval, pooled
from edgeml.sensors.preprocess import Standardizer, windows
from edgeml.sensors.scoring import residuals, upper_control_limit, window_rule


def notebook_window_rule(alarms: list[bool], window: int, rows: int) -> list[int]:
    """SKAB's Conv_AE.ipynb loop, transcribed as written."""
    prediction = [0] * rows
    for data_idx in range(window - 1, len(alarms) - window + 1):
        if all(alarms[data_idx - window + 1 : data_idx]):
            prediction[data_idx] = 1
    return prediction


@settings(max_examples=300, deadline=None)
@given(
    window=st.integers(min_value=2, max_value=12),
    extra=st.integers(min_value=0, max_value=60),
    data=st.data(),
)
def test_window_rule_matches_the_notebook_loop(
    window: int, extra: int, data: st.DataObject
) -> None:
    rows = window + extra
    alarms = data.draw(
        st.lists(st.booleans(), min_size=rows - window + 1, max_size=rows - window + 1)
    )
    ours = window_rule(np.array(alarms, dtype=bool), window, rows)
    assert ours.tolist() == notebook_window_rule(alarms, window, rows)


def test_window_rule_refuses_a_mismatched_alarm_count() -> None:
    with pytest.raises(SensorsError, match="need 41 window alarms"):
        window_rule(np.ones(40, dtype=bool), 60, 100)


def test_standardizer_matches_population_statistics_and_keeps_constant_channels() -> None:
    rows = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]], dtype=np.float32)
    fitted = Standardizer.fit(rows)
    np.testing.assert_allclose(fitted.mean, [3.0, 5.0])
    np.testing.assert_allclose(fitted.scale, [np.sqrt(8 / 3), 1.0], rtol=1e-6)
    np.testing.assert_allclose(fitted.apply(rows)[:, 1], 0.0)


def test_standardizer_refuses_other_shapes() -> None:
    fitted = Standardizer.fit(np.zeros((4, 2), dtype=np.float32))
    with pytest.raises(SensorsError, match=r"expected \(rows, 2\)"):
        fitted.apply(np.zeros((4, 3), dtype=np.float32))
    with pytest.raises(SensorsError, match="at least 2 rows"):
        Standardizer.fit(np.zeros((1, 2), dtype=np.float32))


def test_windows_are_consecutive_rows_in_time_by_channel_order() -> None:
    rows = np.arange(12, dtype=np.float32).reshape(6, 2)
    cut = windows(rows, 4)
    assert cut.shape == (3, 4, 2)
    np.testing.assert_array_equal(cut[1], rows[1:5])
    with pytest.raises(SensorsError, match="cannot fill"):
        windows(rows, 7)


def test_residual_is_mean_over_time_summed_over_channels() -> None:
    x = np.zeros((1, 2, 3), dtype=np.float32)
    reconstruction = np.array([[[1, 2, 3], [3, 2, 1]]], dtype=np.float32)
    assert residuals(x, reconstruction).tolist() == [6.0]
    with pytest.raises(SensorsError, match="differs"):
        residuals(x, reconstruction[:, :1])


def test_threshold_is_the_skab_quantile_times_four_thirds() -> None:
    values = np.arange(1001, dtype=np.float64)
    assert upper_control_limit(values) == pytest.approx(999.0 * 4 / 3)
    with pytest.raises(SensorsError, match="non-empty"):
        upper_control_limit(np.array([np.nan]))


def test_skab_definitions_of_f1_far_and_mar() -> None:
    c = Confusion(tp=30, fp=10, tn=90, fn=20)
    assert c.f1 == pytest.approx(30 / (30 + 15))
    assert c.far == pytest.approx(10.0)
    assert c.mar == pytest.approx(40.0)
    assert pooled([c, c]) == Confusion(60, 20, 180, 40)


@pytest.mark.parametrize(
    ("confusion", "metric"),
    [
        (Confusion(0, 0, 5, 0), "f1"),
        (Confusion(1, 0, 0, 0), "far"),
        (Confusion(0, 1, 1, 0), "mar"),
    ],
)
def test_undefined_metrics_raise_instead_of_returning_a_number(
    confusion: Confusion, metric: str
) -> None:
    with pytest.raises(SensorsError, match="undefined"):
        getattr(confusion, metric)


def test_confusion_counts_rows() -> None:
    truth = np.array([1, 1, 0, 0, 1], dtype=np.int8)
    prediction = np.array([1, 0, 1, 0, 0], dtype=np.int8)
    assert Confusion.from_labels(truth, prediction) == Confusion(tp=1, fp=1, tn=1, fn=2)


def test_bootstrap_interval_brackets_the_pooled_value() -> None:
    items = [Confusion(10 + i, i, 50, 5) for i in range(10)]
    low, high = bootstrap_interval(items, lambda c: c.f1, np.random.default_rng(0), samples=500)
    assert low <= pooled(items).f1 <= high
    with pytest.raises(SensorsError, match="at least two"):
        bootstrap_interval(items[:1], lambda c: c.f1, np.random.default_rng(0))


@pytest.mark.parametrize(
    ("value", "expected"),
    [(2.5, 3), (-2.5, -3), (0.49, 0), (-0.5, -1), (1000.0, 127), (-1000.0, -128)],
)
def test_quantize_rounds_half_away_from_zero_like_lroundf(value: float, expected: int) -> None:
    assert quantize(np.array([value], dtype=np.float32), QuantParams(1.0, 0))[0] == expected


@settings(max_examples=200, deadline=None)
@given(
    scale=st.floats(min_value=1e-3, max_value=1.0),
    zero_point=st.integers(min_value=-128, max_value=127),
    value=st.floats(min_value=-50, max_value=50),
)
def test_dequantize_inverts_quantize_within_half_a_step(
    scale: float, zero_point: int, value: float
) -> None:
    params = QuantParams(scale, zero_point)
    q = quantize(np.array([value], dtype=np.float32), params)
    representable = -128 <= value / scale + zero_point <= 127
    if representable:
        assert abs(float(dequantize(q, params)[0]) - value) <= scale / 2 + 1e-5


def test_quant_params_and_experiments_validate_themselves() -> None:
    with pytest.raises(SensorsError, match="positive"):
        QuantParams(0.0, 0)
    with pytest.raises(SensorsError, match="zero point"):
        QuantParams(0.1, 200)
    rows = np.zeros((CALIBRATION_ROWS + 200, 2), dtype=np.float32)
    with pytest.raises(SensorsError, match="labels"):
        Experiment("x", "g", rows, np.zeros(3, dtype=np.int8))
    bad = rows.copy()
    bad[0, 0] = np.nan
    with pytest.raises(SensorsError, match="NaN"):
        Experiment("x", "g", bad, np.zeros(rows.shape[0], dtype=np.int8))
    with pytest.raises(SensorsError, match="need at least"):
        Experiment("x", "g", rows[:100], np.zeros(100, dtype=np.int8))
