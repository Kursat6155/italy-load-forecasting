#!/usr/bin/env python3
"""Fast live what-if demo for the Italian hourly load day-ahead project.

Uses ONLY src/ helpers and veri/ data. Scores a single 2019 validation day,
never touches the 2020 test partition targets, and writes only one PNG into
demo_output/. Ridge is refitted on the TRAIN partition only (83 features,
alpha frozen on training CV in notebook 03 / DECISIONS.md). Seasonal naive is
the project baseline: same hours of day D-7 (window positions 0..23).

Example:
    source .venv/bin/activate
    python scripts/live_demo.py --date 2019-11-20 --scale-last-day 1.10
    python scripts/live_demo.py --date 2019-11-20 --lookback 72
"""

import argparse
import sys
import time
from pathlib import Path

import holidays
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import (  # noqa: E402
    build_calendar_features,
    build_daily_summary_features,
    build_lag_features,
)
from metrics import mae  # noqa: E402
from splits import apply_scaler, assign_partition, fit_scaler  # noqa: E402
from windows import make_daily_windows  # noqa: E402

DATA_PATH = ROOT / "veri" / "italy_load_hourly_2015_2020.csv"
RESULTS_CSV = ROOT / "results" / "validation_step3.csv"
DEMO_DIR = ROOT / "demo_output"
LOCAL_TZ = "Europe/Rome"
PROJECT_LOOKBACK = 168
HORIZON = 24
FALLBACK_ALPHA = 5.336699231206307  # ridge_lags_calendar_daily in DECISIONS.md


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fast live what-if demo on one 2019 validation day (Ridge + "
                    "weekly seasonal naive). Never scores the 2020 test set."
    )
    parser.add_argument(
        "--date",
        default="2019-11-20",
        help="Target day YYYY-MM-DD inside the 2019 validation partition "
             "(default: 2019-11-20).",
    )
    parser.add_argument(
        "--scale-last-day",
        type=float,
        default=1.0,
        help="Multiplier applied to the last 24 h of the input window "
             "(default: 1.0; e.g. 1.10 = +10%% load on day D-1).",
    )
    parser.add_argument(
        "--lookback",
        type=int,
        default=168,
        help="Hours of recent input history given to Ridge, 1..168 "
             "(default: 168). Shorter lookbacks left-pad the project's "
             "168-hour feature layout with the oldest observed hour.",
    )
    return parser.parse_args()


def read_alpha():
    """Read the chosen Ridge alpha from results if available, else fallback."""
    if RESULTS_CSV.exists():
        try:
            table = pd.read_csv(RESULTS_CSV)
            row = table[table["model"] == "ridge_lags_calendar_daily"]
            if len(row) == 1 and np.isfinite(float(row["alpha"].iloc[0])):
                return float(row["alpha"].iloc[0]), "results/validation_step3.csv"
        except Exception:
            pass
    return FALLBACK_ALPHA, "DECISIONS.md fallback"


def fit_feature_scaler(frame):
    means, stds = {}, {}
    for col in frame.columns:
        means[col], stds[col] = fit_scaler(frame[col].to_numpy())
    return pd.Series(means), pd.Series(stds)


def apply_feature_scaler(frame, means, stds):
    scaled = {
        col: apply_scaler(frame[col].to_numpy(), means[col], stds[col])
        for col in frame.columns
    }
    return pd.DataFrame(scaled, index=frame.index)


def to_feature_layout(windows_168, lookback):
    """Return windows in the 168-hour layout expected by src/features.py.

    If lookback == 168 the windows are used unchanged. For a shorter lookback,
    only the last `lookback` observed hours are kept and the earlier positions
    are padded with the oldest observed value of that window (constant carry),
    so the project's fixed-position feature functions still work.
    """
    array = np.asarray(windows_168, dtype=float)
    if array.ndim == 3:
        array = array[:, :, 0]
    if lookback == PROJECT_LOOKBACK:
        return array.copy()
    recent = array[:, -lookback:]
    pad = np.repeat(recent[:, :1], PROJECT_LOOKBACK - lookback, axis=1)
    return np.concatenate([pad, recent], axis=1)


def build_features(windows_168, target_dates, holiday_calendar):
    """Project feature set: 48 lag + 13 calendar + 22 daily = 83 columns."""
    return pd.concat(
        [
            build_lag_features(windows_168),
            build_calendar_features(target_dates, holiday_calendar),
            build_daily_summary_features(windows_168),
        ],
        axis=1,
    )


def load_dataset():
    """Load the hourly series (up to end of 2019 only) and daily windows.

    Returns the local load series, windows X/Y/meta, partition masks and the
    Italy holiday calendar. No 2020 row is ever kept, so test targets cannot
    be loaded or scored.
    """
    # Load the hourly series exactly as notebooks 01-03.
    df = pd.read_csv(DATA_PATH)
    df["utc_timestamp"] = pd.to_datetime(df["utc_timestamp"], utc=True)
    df = df.set_index("utc_timestamp").sort_index()

    load_local = df["load_mw"].copy()
    load_local.index = load_local.index.tz_convert(LOCAL_TZ)

    # Keep only up to the end of 2019 so no 2020 test target row is ever used.
    load_local = load_local[load_local.index.year <= 2019]

    X, Y, meta = make_daily_windows(
        load_local, lookback=PROJECT_LOOKBACK, horizon=HORIZON
    )
    partitions = assign_partition(meta["target_date"])
    train_mask = partitions == "train"
    val_mask = partitions == "validation"
    assert int(train_mask.sum()) == 1445 and int(val_mask.sum()) == 363

    # Holiday calendar covering the train and validation target dates.
    all_dates = meta.loc[train_mask | val_mask, "target_date"]
    holiday_calendar = holidays.Italy(
        years=range(
            int(all_dates.dt.year.min()) - 1,
            int(all_dates.dt.year.max()) + 2,
        )
    )
    return load_local, X, Y, meta, partitions, train_mask, val_mask, holiday_calendar


def fit_ridge_on_train(X, Y, meta, train_mask, holiday_calendar, lookback):
    """Fit the column scaler and Ridge on the TRAIN partition only.

    Returns a dict bundle (ridge model, scaler stats, alpha and its source).
    The bundle is fully reusable across validation days for this lookback.
    """
    train_windows = to_feature_layout(X[train_mask, :, 0], lookback)
    train_dates = meta.loc[train_mask, "target_date"]
    train_features = build_features(train_windows, train_dates, holiday_calendar)
    assert train_features.shape == (int(train_mask.sum()), 83)
    feat_means, feat_stds = fit_feature_scaler(train_features)
    train_scaled = apply_feature_scaler(train_features, feat_means, feat_stds)

    alpha, alpha_source = read_alpha()
    ridge = Ridge(alpha=alpha)
    ridge.fit(train_scaled, Y[train_mask])
    return {
        "ridge": ridge,
        "feat_means": feat_means,
        "feat_stds": feat_stds,
        "alpha": alpha,
        "alpha_source": alpha_source,
    }


def score_validation_day(
    X, Y, meta, day_idx, holiday_calendar, model, lookback,
    scale_last_day=1.0, evening_extra=1.0,
):
    """Predict one validation day for original and modified input windows.

    The modified window scales the last 24 h (day D-1) by `scale_last_day`
    and, optionally, local clock hours 17-21 of that last day (window
    positions 17..21 within the 24 h block) by `evening_extra`.
    """
    ridge = model["ridge"]
    feat_means = model["feat_means"]
    feat_stds = model["feat_stds"]

    orig_window_168 = X[day_idx, :, 0].astype(float).copy()
    mod_window_168 = orig_window_168.copy()
    mod_window_168[-HORIZON:] *= scale_last_day
    if evening_extra != 1.0:
        mod_window_168[-HORIZON + 17:-HORIZON + 22] *= evening_extra

    orig_batch = orig_window_168.reshape(1, -1)
    mod_batch = mod_window_168.reshape(1, -1)
    day_dates = pd.Series([meta.loc[day_idx, "target_date"]])

    orig_feat = build_features(
        to_feature_layout(orig_batch, lookback), day_dates, holiday_calendar
    )
    mod_feat = build_features(
        to_feature_layout(mod_batch, lookback), day_dates, holiday_calendar
    )
    pred_ridge_orig = ridge.predict(
        apply_feature_scaler(orig_feat, feat_means, feat_stds)
    )[0]
    pred_ridge_mod = ridge.predict(
        apply_feature_scaler(mod_feat, feat_means, feat_stds)
    )[0]

    # Weekly seasonal naive: day D-7 hours at window positions 0..23.
    pred_sn_orig = orig_window_168[0:HORIZON].copy()
    pred_sn_mod = mod_window_168[0:HORIZON].copy()

    actual = Y[day_idx].astype(float)
    return {
        "actual": actual,
        "pred_ridge_orig": pred_ridge_orig,
        "pred_ridge_mod": pred_ridge_mod,
        "pred_sn_orig": pred_sn_orig,
        "pred_sn_mod": pred_sn_mod,
        "mae_sn_orig": mae(actual, pred_sn_orig),
        "mae_sn_mod": mae(actual, pred_sn_mod),
        "mae_ridge_orig": mae(actual, pred_ridge_orig),
        "mae_ridge_mod": mae(actual, pred_ridge_mod),
        "orig_window_168": orig_window_168,
        "mod_window_168": mod_window_168,
    }


def main():
    start_time = time.perf_counter()
    args = parse_args()

    if args.lookback < 1 or args.lookback > PROJECT_LOOKBACK:
        raise SystemExit("--lookback must be between 1 and 168 hours.")
    if not np.isfinite(args.scale_last_day) or args.scale_last_day <= 0.0:
        raise SystemExit("--scale-last-day must be a positive number.")

    target_ts = pd.Timestamp(args.date).normalize()
    try:
        partition = assign_partition(target_ts)
    except ValueError as exc:
        raise SystemExit(f"{exc}. Use a target day in the 2019 validation partition.")
    if partition != "validation":
        raise SystemExit(
            f"Target day {target_ts.date()} is in partition '{partition}'. "
            "This live demo scores only 2019 validation days; the 2020 test "
            "partition is frozen and is never re-scored."
        )

    (
        load_local, X, Y, meta, partitions, train_mask, val_mask,
        holiday_calendar,
    ) = load_dataset()

    matches = np.flatnonzero(
        meta["target_date"].dt.normalize().to_numpy() == target_ts.to_datetime64()
    )
    if len(matches) != 1:
        raise SystemExit(
            f"Target day {target_ts.date()} has no daily window "
            "(it may be a skipped 23/25-hour DST day or outside the data)."
        )
    day_idx = int(matches[0])
    assert partitions[day_idx] == "validation"

    model = fit_ridge_on_train(
        X, Y, meta, train_mask, holiday_calendar, args.lookback
    )
    alpha = model["alpha"]
    alpha_source = model["alpha_source"]

    result = score_validation_day(
        X, Y, meta, day_idx, holiday_calendar, model, args.lookback,
        scale_last_day=args.scale_last_day,
    )
    pred_ridge_orig = result["pred_ridge_orig"]
    pred_ridge_mod = result["pred_ridge_mod"]
    pred_sn_orig = result["pred_sn_orig"]
    pred_sn_mod = result["pred_sn_mod"]
    actual = result["actual"]
    mae_sn_orig = result["mae_sn_orig"]
    mae_sn_mod = result["mae_sn_mod"]
    mae_ridge_orig = result["mae_ridge_orig"]
    mae_ridge_mod = result["mae_ridge_mod"]

    origin = pd.Timestamp(meta.loc[day_idx, "origin"])
    local_index = load_local.index
    origin_pos = int(local_index.get_indexer([origin])[0])
    input_start_full = local_index[origin_pos - PROJECT_LOOKBACK]
    input_end = local_index[origin_pos - 1]
    input_start_used = local_index[origin_pos - args.lookback]

    hours = np.arange(HORIZON)
    local_hour_labels = [f"{(h):02d}:00" for h in hours]

    print("=" * 78)
    print("LIVE WHAT-IF DEMO - day-ahead Italian load (validation day only)")
    print("=" * 78)
    print(f"Target day: {target_ts.date()} ({target_ts.day_name()}) | "
          f"partition: validation")
    print(f"Input window (project 168 h): {input_start_full:%Y-%m-%d %H:%M} -> "
          f"{input_end:%Y-%m-%d %H:%M} {LOCAL_TZ}")
    print(f"Ridge lookback: {args.lookback} h "
          f"(recent history starts {input_start_used:%Y-%m-%d %H:%M})")
    print(f"Last-day multiplier: {args.scale_last_day:.4f} "
          f"(last 24 h of input window x{args.scale_last_day:.4f})")
    print(f"Ridge: 83 features (48 lags + 13 calendar + 22 daily), "
          f"alpha={alpha:.6f} ({alpha_source})")
    print(f"Ridge + feature scaler fitted on TRAIN only: "
          f"{int(train_mask.sum())} days "
          f"({meta.loc[train_mask, 'target_date'].min().date()} to "
          f"{meta.loc[train_mask, 'target_date'].max().date()})")
    print("2020 test partition: not loaded into windows, not scored.")
    if args.lookback < PROJECT_LOOKBACK:
        print(f"Note: lookback {args.lookback} < 168; the earlier "
              f"{PROJECT_LOOKBACK - args.lookback} h of the 168 h feature "
              "layout are padded with the oldest observed hour (carry).")
    print("Seasonal naive: same hours of day D-7 (window positions 0..23).")
    if args.scale_last_day == 1.0:
        print("Note: scale-last-day = 1.0, so modified input equals original.")
    print("-" * 78)

    header = (
        f"{'Hour':>5} {'Local':>5} {'Actual':>9} {'SN_orig':>9} {'SN_mod':>9} "
        f"{'Ridge_orig':>10} {'Ridge_mod':>10} {'dRidge':>8}"
    )
    print(header)
    print(" " * 5 + " " * 6 + "(all values in MW; dRidge = Ridge_mod - Ridge_orig)")
    print("-" * 78)
    for h in range(HORIZON):
        print(
            f"{h + 1:5d} {local_hour_labels[h]:>5} {actual[h]:9.1f} "
            f"{pred_sn_orig[h]:9.1f} {pred_sn_mod[h]:9.1f} "
            f"{pred_ridge_orig[h]:10.1f} {pred_ridge_mod[h]:10.1f} "
            f"{pred_ridge_mod[h] - pred_ridge_orig[h]:8.1f}"
        )
    print("-" * 78)
    print(f"MAE for {target_ts.date()} (MW, 24 hours):")
    print(f"  Seasonal naive | original: {mae_sn_orig:8.2f} | "
          f"modified: {mae_sn_mod:8.2f} | "
          f"delta: {mae_sn_mod - mae_sn_orig:+8.2f}")
    print(f"  Ridge          | original: {mae_ridge_orig:8.2f} | "
          f"modified: {mae_ridge_mod:8.2f} | "
          f"delta: {mae_ridge_mod - mae_ridge_orig:+8.2f}")
    print("=" * 78)

    # One PNG into the scratch folder demo_output/ only.
    DEMO_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(hours, actual, color="black", lw=2.0, marker="o", ms=3,
            label="Actual load")
    ax.plot(hours, pred_ridge_orig, color="tab:blue", lw=1.6, marker="s", ms=3,
            label=f"Ridge original (MAE {mae_ridge_orig:.1f} MW)")
    ax.plot(hours, pred_ridge_mod, color="tab:red", lw=1.6, ls="--",
            marker="^", ms=3,
            label=f"Ridge modified (MAE {mae_ridge_mod:.1f} MW)")
    ax.plot(hours, pred_sn_orig, color="tab:orange", lw=1.3, ls=":",
            label=f"Seasonal naive original (MAE {mae_sn_orig:.1f} MW)")
    if args.scale_last_day != 1.0:
        ax.plot(hours, pred_sn_mod, color="tab:green", lw=1.2, ls="-.",
                label=f"Seasonal naive modified (MAE {mae_sn_mod:.1f} MW)")
    ax.set_xticks(hours)
    ax.set_xticklabels(local_hour_labels, fontsize=8)
    ax.set_xlabel("Local hour of day D (Europe/Rome)")
    ax.set_ylabel("Load (MW)")
    ax.set_title(
        f"Live what-if demo: {target_ts.date()} | lookback={args.lookback} h | "
        f"last-day x{args.scale_last_day:.2f} | Ridge alpha={alpha:.4f}"
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig_path = DEMO_DIR / (
        f"live_demo_{target_ts.date()}_L{args.lookback}_"
        f"s{args.scale_last_day:.2f}.png"
    )
    fig.savefig(fig_path, dpi=130)
    plt.close(fig)
    elapsed = time.perf_counter() - start_time
    print(f"Saved figure: {fig_path.relative_to(ROOT)}")
    print(f"Elapsed: {elapsed:.2f} s")


if __name__ == "__main__":
    main()
