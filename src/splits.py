"""Helpers for chronological splitting, sample auditing and scaling."""

import numpy as np
import pandas as pd

# Fixed-origin chronological split by target day (local calendar date).
# Each value is the inclusive (first, last) target date of a partition.
DEFAULT_PARTITIONS = {
    "train": ("2015-01-09", "2018-12-31"),
    "validation": ("2019-01-01", "2019-12-31"),
    "test": ("2020-01-01", "2020-09-30"),
}


def assign_partition(target_dates, partitions=None):
    """
    Assign each target day to exactly one chronological partition.

    Parameters
    ----------
    target_dates : scalar or iterable of date-like values
        Local target calendar dates. One label is returned per date.
    partitions : dict or None
        Mapping partition name -> (first_date, last_date), both inclusive.
        Defaults to DEFAULT_PARTITIONS (train / validation / test).

    Returns
    -------
    str or numpy.ndarray
        Partition label for a scalar input, or an object array of labels with
        the same length as the input when an iterable is given.

    Notes
    -----
    The partition intervals must not overlap. A date that falls outside every
    interval raises ValueError so that no sample is silently dropped.
    """
    if partitions is None:
        partitions = DEFAULT_PARTITIONS

    # Parse intervals as timezone-naive midnight timestamps and check order.
    bounds = []
    for name, (start, end) in partitions.items():
        start = pd.Timestamp(start)
        end = pd.Timestamp(end)
        if start.tzinfo is not None:
            start = start.tz_localize(None)
        if end.tzinfo is not None:
            end = end.tz_localize(None)
        start = start.normalize()
        end = end.normalize()
        if end < start:
            raise ValueError(f"partition {name!r} ends before it starts")
        bounds.append((name, start, end))
    bounds.sort(key=lambda item: item[1])

    # Overlapping partitions would let a target day belong to two splits.
    for (name_a, _, end_a), (name_b, start_b, _) in zip(bounds, bounds[1:]):
        if not end_a < start_b:
            raise ValueError(
                f"partition intervals {name_a!r} and {name_b!r} overlap"
            )

    def label_one(value):
        ts = pd.Timestamp(value)
        if ts.tzinfo is not None:
            ts = ts.tz_localize(None)
        ts = ts.normalize()
        for name, start, end in bounds:
            if start <= ts <= end:
                return name
        raise ValueError(f"target date {ts.date()} is outside every partition")

    # Scalars (strings, timestamps, dates) return one label; iterables return
    # an array with one label per element.
    if isinstance(target_dates, (str, pd.Timestamp)) or not hasattr(target_dates, "__iter__"):
        return label_one(target_dates)
    return np.array([label_one(value) for value in target_dates], dtype=object)


def build_audit_table(load_local, meta, lookback=168, horizon=24, partitions=None):
    """
    Add local input/target timestamps and partition labels to window metadata.

    Parameters
    ----------
    load_local : pandas.Series
        Hourly load indexed by the tz-aware local DatetimeIndex used to build
        the windows.
    meta : pandas.DataFrame
        Metadata returned by make_daily_windows with columns origin and
        target_date, in the same order as the samples in X and Y.
    lookback : int
        Number of hourly observations in each input window.
    horizon : int
        Number of hourly target observations.
    partitions : dict or None
        Optional partition boundaries passed to assign_partition.

    Returns
    -------
    pandas.DataFrame
        One row per sample with columns sample_id, input_start, input_end,
        target_start, target_end (local tz-aware timestamps) and partition.
        input_end and target_end are the timestamps of the last included hour.

    Notes
    -----
    The partition is assigned from the target day only. Input windows always
    look backwards, so for validation and test samples the input window may
    include hours from the end of the previous partition (operational-context
    partitioning).
    """
    if not isinstance(load_local, pd.Series):
        raise TypeError("load_local must be a pandas Series")
    if not isinstance(load_local.index, pd.DatetimeIndex) or load_local.index.tz is None:
        raise TypeError("load_local needs a tz-aware DatetimeIndex")
    if lookback < 1 or horizon < 1:
        raise ValueError("lookback and horizon must be positive")

    index = load_local.index
    origins = pd.DatetimeIndex(meta["origin"])

    # Locate each origin (00:00 local of day D) in the hourly local index.
    positions = index.get_indexer(origins)
    if (positions < 0).any():
        raise ValueError("every origin must appear in load_local.index")
    if (positions < lookback).any() or (positions + horizon > len(index)).any():
        raise ValueError("an input or target window extends beyond the series")

    # Local target day must agree with the origin timestamp stored in meta.
    target_dates = pd.DatetimeIndex(meta["target_date"])
    origin_dates = pd.DatetimeIndex(index[positions]).normalize().tz_localize(None)
    if not (origin_dates == target_dates).all():
        raise ValueError("meta origin and target_date do not agree")
    if (pd.DatetimeIndex(index[positions]).hour != 0).any():
        raise ValueError("every origin must be 00:00 local time")

    audit = pd.DataFrame({
        "sample_id": np.arange(len(meta), dtype=int),
        # Input is the `lookback` hours before the origin; end is the last hour.
        "input_start": index[positions - lookback],
        "input_end": index[positions - 1],
        # Target is the 24 hours of day D starting at the origin.
        "target_start": index[positions],
        "target_end": index[positions + horizon - 1],
        "partition": assign_partition(target_dates, partitions=partitions),
    })
    return audit


def fit_scaler(values):
    """
    Estimate mean and standard deviation from training values only.

    Parameters
    ----------
    values : array-like
        Finite numeric values from the training partition.

    Returns
    -------
    mean : float
    std : float
        Population standard deviation (ddof = 0).
    """
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        raise ValueError("cannot fit a scaler on empty data")
    if not np.isfinite(array).all():
        raise ValueError("values contain missing or non-finite entries")
    mean = float(array.mean())
    std = float(array.std(ddof=0))
    if std == 0.0:
        raise ValueError("standard deviation is zero; cannot standardize")
    return mean, std


def apply_scaler(values, mean, std):
    """
    Standardize values with previously fitted mean and standard deviation.

    Parameters
    ----------
    values : array-like
        Numeric values to transform (any shape).
    mean : float
        Mean fitted on training data.
    std : float
        Standard deviation fitted on training data (must be positive).

    Returns
    -------
    numpy.ndarray
        (values - mean) / std, with the shape of the input.
    """
    mean = float(mean)
    std = float(std)
    if not np.isfinite([mean, std]).all():
        raise ValueError("mean and std must be finite")
    if std <= 0.0:
        raise ValueError("std must be positive")
    return (np.asarray(values, dtype=float) - mean) / std
