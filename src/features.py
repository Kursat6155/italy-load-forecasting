"""Causal feature builders for the day-ahead load forecasting task.

Every load-derived feature for target day D is computed only from the
168-hour input window, which ends at 23:00 local time of day D-1, strictly
before the forecast origin (00:00 local time of day D). Calendar features
describe day D, day D-1 and day D-7 and are known in advance from the
calendar.

Window layout (lookback L = 168 hours, 7 complete local days):
    block 0 : day D-7, positions   0.. 23
    block 1 : day D-6, positions  24.. 47
    block 2 : day D-5, positions  48.. 71
    block 3 : day D-4, positions  72.. 95
    block 4 : day D-3, positions  96..119
    block 5 : day D-2, positions 120..143
    block 6 : day D-1, positions 144..167
"""

import numpy as np
import pandas as pd

LOOKBACK = 168
HORIZON = 24
N_DAYS = 7

# Window block k (0..6) is the local day with offset k - 7 relative to D.
DAY_OFFSETS = [-7, -6, -5, -4, -3, -2, -1]
WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _as_window_matrix(windows):
    """Return windows as a finite float array [n_samples, 168]."""
    array = np.asarray(windows, dtype=float)
    if array.ndim == 3:
        if array.shape[2] != 1:
            raise ValueError("windows must have a single channel")
        array = array[:, :, 0]
    if array.ndim != 2 or array.shape[1] != LOOKBACK:
        raise ValueError("windows must have shape [n_samples, 168] or [n, 168, 1]")
    if not np.isfinite(array).all():
        raise ValueError("windows contain missing or non-finite values")
    return array


def build_lag_features(windows):
    """Position-preserving lags from the 168-hour window.

    - d1_h00..d1_h23: last 24 hours of the window (day D-1, positions 144..167)
    - d7_h00..d7_h23: same hours one week earlier (day D-7, positions 0..23)

    Returns a DataFrame with 48 columns, one row per input window.
    """
    array = _as_window_matrix(windows)
    data = {}
    for hour in range(HORIZON):
        data[f"d1_h{hour:02d}"] = array[:, 144 + hour]
    for hour in range(HORIZON):
        data[f"d7_h{hour:02d}"] = array[:, hour]
    return pd.DataFrame(data)


def build_daily_summary_features(windows):
    """Causal summary statistics over the seven days of the window.

    For each day D-7..D-1: daily mean, minimum and maximum over its 24 hours
    (21 features). Also adds mean_last3h, the mean of the last three observed
    hours (positions 165..167, 21:00-23:00 of day D-1), 22 features in total.
    """
    array = _as_window_matrix(windows)
    data = {}
    for block, offset in enumerate(DAY_OFFSETS):
        day = array[:, block * HORIZON:(block + 1) * HORIZON]
        tag = f"Dm{-offset}"
        data[f"mean_{tag}"] = day.mean(axis=1)
        data[f"min_{tag}"] = day.min(axis=1)
        data[f"max_{tag}"] = day.max(axis=1)
    data["mean_last3h"] = array[:, 165:168].mean(axis=1)
    return pd.DataFrame(data)


def build_calendar_features(target_dates, holiday_calendar):
    """Known-in-advance calendar features for each target day D.

    Columns:
        dow_Mon..dow_Sun   weekday one-hot of day D (7 columns)
        is_holiday_D       day D is an Italian public holiday
        is_holiday_Dm1     day D-1 is an Italian public holiday
        is_holiday_Dm7     day D-7 is an Italian public holiday
        month_sin, month_cos  sin/cos of 2*pi*month/12 for day D
        is_bridge_D        Italian bridge day (ponte): non-holiday weekday
                           with a holiday on one side and the weekend on the
                           other (Monday after weekend before Tuesday holiday,
                           or Friday after Thursday holiday before weekend)

    Parameters
    ----------
    target_dates : iterable of date-like values
        Local calendar date D for each sample.
    holiday_calendar : holidays.HolidayBase or set-like
        Calendar supporting `date in holiday_calendar`.

    Returns
    -------
    pandas.DataFrame with 13 columns, one row per target date.
    """
    dates = pd.DatetimeIndex(pd.to_datetime(target_dates)).normalize()
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    dow = dates.day_of_week.to_numpy()

    data = {}
    for i, name in enumerate(WEEKDAY_NAMES):
        data[f"dow_{name}"] = (dow == i).astype(float)

    def holiday_flags(day_index):
        return np.array([d.date() in holiday_calendar for d in day_index], dtype=bool)

    is_hol = holiday_flags(dates)
    prev_dates = dates - pd.Timedelta(days=1)
    next_dates = dates + pd.Timedelta(days=1)
    week_ago = dates - pd.Timedelta(days=7)
    is_hol_prev = holiday_flags(prev_dates)
    is_hol_next = holiday_flags(next_dates)
    is_hol_wk = holiday_flags(week_ago)

    data["is_holiday_D"] = is_hol.astype(float)
    data["is_holiday_Dm1"] = is_hol_prev.astype(float)
    data["is_holiday_Dm7"] = is_hol_wk.astype(float)

    month = dates.month.to_numpy(dtype=float)
    data["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    data["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)

    prev_is_weekend = prev_dates.day_of_week.to_numpy() >= 5
    next_is_weekend = next_dates.day_of_week.to_numpy() >= 5
    is_bridge = (
        (~is_hol)
        & (dow < 5)
        & ((is_hol_prev & next_is_weekend) | (prev_is_weekend & is_hol_next))
    )
    data["is_bridge_D"] = is_bridge.astype(float)
    return pd.DataFrame(data)


def feature_source_positions(columns):
    """Map each feature column to its source positions in the 168-hour window.

    Returns a dict column -> numpy array of window positions for load-derived
    features, or None for calendar columns (known in advance, not load-based).
    Every load-derived position must satisfy position < 168, i.e. its
    timestamp is strictly before the forecast origin of day D.
    """
    block_by_offset = {offset: block for block, offset in enumerate(DAY_OFFSETS)}
    positions = {}
    for col in columns:
        if col.startswith("d1_h"):
            hour = int(col.split("_h")[1])
            positions[col] = np.array([144 + hour])
        elif col.startswith("d7_h"):
            hour = int(col.split("_h")[1])
            positions[col] = np.array([hour])
        elif col == "mean_last3h":
            positions[col] = np.arange(165, 168)
        elif col.startswith(("mean_Dm", "min_Dm", "max_Dm")):
            tag = col.split("_", 1)[1]
            offset = -int(tag[2:])
            block = block_by_offset[offset]
            positions[col] = np.arange(block * HORIZON, (block + 1) * HORIZON)
        elif (
            col.startswith("dow_")
            or col.startswith("is_holiday_")
            or col in ("month_sin", "month_cos", "is_bridge_D")
        ):
            positions[col] = None
        else:
            raise ValueError(f"unknown feature column: {col}")
    return positions
