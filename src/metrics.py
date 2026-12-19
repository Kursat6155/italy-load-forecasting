"""Forecast error metrics in MW on the original load scale."""

import numpy as np


def _as_arrays(y_true, y_pred):
    """Convert inputs to float arrays, check shape match and finite values."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if y_true.size == 0:
        raise ValueError("cannot compute metrics on empty arrays")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("arrays contain missing or non-finite values")
    return y_true, y_pred


def mae(y_true, y_pred):
    """Mean absolute error in MW, pooled over all days and forecast hours."""
    y_true, y_pred = _as_arrays(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred):
    """Root mean squared error in MW, pooled over all days and forecast hours."""
    y_true, y_pred = _as_arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true, y_pred):
    """Mean absolute percentage error in %, computed hour by hour.

    MAPE = 100 * mean(|y - y_hat| / |y|) over every day and forecast hour.
    """
    y_true, y_pred = _as_arrays(y_true, y_pred)
    if np.any(y_true == 0.0):
        raise ValueError("MAPE denominator contains zero")
    return float(100.0 * np.mean(np.abs(y_true - y_pred) / np.abs(y_true)))


def per_horizon_mae(y_true, y_pred):
    """MAE for each forecast hour.

    Parameters
    ----------
    y_true, y_pred : array-like, shape [n_days, horizon]
        Targets and forecasts in MW for the same days.

    Returns
    -------
    numpy.ndarray, shape [horizon]
        MAE in MW for forecast hour 1 to horizon (column 0 is hour 1).
    """
    y_true, y_pred = _as_arrays(y_true, y_pred)
    if y_true.ndim != 2:
        raise ValueError("per_horizon_mae expects 2D arrays [n_days, horizon]")
    return np.mean(np.abs(y_true - y_pred), axis=0)
