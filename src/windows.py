"""Helpers to turn an hourly load series into daily forecasting samples."""

import numpy as np
import pandas as pd


def make_daily_windows(load, lookback=168, horizon=24):
    """
    Build one (input window, next-day target) sample per local calendar day.

    Parameters
    ----------
    load : pandas.Series
        Hourly load indexed by a tz-aware DatetimeIndex already expressed in
        local time (for example Europe/Rome). Values must be finite.
    lookback : int
        Number of hourly observations in each input window. The window ends at
        the hour immediately before the forecast origin.
    horizon : int
        Number of hourly target values. The target covers the local calendar
        day D that starts at the forecast origin.

    Returns
    -------
    X : numpy.ndarray, shape [N, lookback, 1]
        Input windows. The last axis is 1 because the base model is univariate.
    Y : numpy.ndarray, shape [N, horizon]
        Target values for the 24 hours of day D.
    meta : pandas.DataFrame
        One row per sample with columns origin (00:00 local of day D) and
        target_date (local calendar date D).

    Notes
    -----
    For each local calendar day D, the origin is the first hourly row whose
    local clock reads 00:00. Input rows are the `lookback` rows immediately
    before that origin (positions i - lookback : i). Target rows are the
    `horizon` rows starting at the origin (positions i : i + horizon).

    Only local days that contain exactly `horizon` hourly rows are used as
    target days. Days shortened or lengthened by daylight saving time (23 or
    25 local hours) are skipped. Days without a full lookback history or a
    complete target are also skipped.
    """
    if not isinstance(load, pd.Series):
        raise TypeError("load must be a pandas Series")
    if not isinstance(load.index, pd.DatetimeIndex) or load.index.tz is None:
        raise TypeError("load needs a tz-aware DatetimeIndex")
    if lookback < 1 or horizon < 1:
        raise ValueError("lookback and horizon must be positive")

    values = load.to_numpy(dtype=float)
    index = load.index
    if not np.isfinite(values).all():
        raise ValueError("load contains missing or non-finite values")

    # Local calendar date and local clock hour for every row.
    local_dates = index.date
    local_hours = index.hour
    day_counts = pd.Series(local_dates).value_counts()

    X_list = []
    Y_list = []
    origins = []
    target_dates = []
    n = len(values)

    # Candidate origins are rows whose local clock reads 00:00.
    for i in np.flatnonzero(local_hours == 0):
        if i < lookback or i + horizon > n:
            continue

        target_date = local_dates[i]

        # The origin must be the first row of its local date.
        if i > 0 and local_dates[i - 1] == target_date:
            continue

        # The target day must contain exactly `horizon` hourly rows. This
        # excludes 23-hour and 25-hour DST transition days.
        if day_counts.get(target_date, 0) != horizon:
            continue
        if not all(d == target_date for d in local_dates[i:i + horizon]):
            continue
        if i + horizon < n and local_dates[i + horizon] == target_date:
            continue

        # Input is the last `lookback` hours strictly before the origin.
        X_list.append(values[i - lookback:i])
        # Target is the `horizon` hours of day D starting at the origin.
        Y_list.append(values[i:i + horizon])
        origins.append(index[i])
        target_dates.append(target_date)

    X = np.asarray(X_list, dtype=float)[:, :, None]
    Y = np.asarray(Y_list, dtype=float)
    meta = pd.DataFrame({
        "origin": pd.DatetimeIndex(origins),
        "target_date": pd.to_datetime(target_dates),
    })
    return X, Y, meta
