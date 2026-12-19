#!/usr/bin/env python3
"""Download the OPSD time series file and build the Italian load CSV.

Downloads time_series_60min_singleindex.csv from Open Power System Data
(Time series package, version 2020-10-06) into a temporary file and writes
veri/italy_load_hourly_2015_2020.csv with the same columns, renames and row
filter as the file used by the notebooks. Prints the shape and MD5 checksum
of the result.

Run from the project root:
    python scripts/download_data.py
"""
from __future__ import annotations

import hashlib
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

URL = (
    "https://data.open-power-system-data.org/time_series/2020-10-06/"
    "time_series_60min_singleindex.csv"
)
ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = ROOT / "veri" / "italy_load_hourly_2015_2020.csv"

# OPSD source column -> column name in veri/italy_load_hourly_2015_2020.csv
COLUMN_MAP = {
    "utc_timestamp": "utc_timestamp",
    "cet_cest_timestamp": "cet_cest_timestamp",
    "IT_load_actual_entsoe_transparency": "load_mw",
    "IT_load_forecast_entsoe_transparency": "terna_forecast_mw",
    "IT_solar_generation_actual": "solar_mw",
    "IT_wind_onshore_generation_actual": "wind_mw",
}
OUTPUT_COLUMNS = list(COLUMN_MAP.values())


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        raw_path = Path(tmpdir) / "time_series_60min_singleindex.csv"
        print(f"Downloading {URL}")
        urllib.request.urlretrieve(URL, raw_path)
        print(f"Downloaded {raw_path.stat().st_size:,} bytes to {raw_path}")

        # Keep the two timestamp columns as the original strings.
        df = pd.read_csv(
            raw_path,
            usecols=list(COLUMN_MAP),
            dtype={"utc_timestamp": str, "cet_cest_timestamp": str},
        )

    df = df.rename(columns=COLUMN_MAP)[OUTPUT_COLUMNS]
    # One row per hour with an observed Italian load value.
    df = df[df["load_mw"].notna()].reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Wrote {OUTPUT_PATH.relative_to(ROOT)}")
    print(f"Shape: {df.shape}")
    print(f"MD5: {md5sum(OUTPUT_PATH)}")


if __name__ == "__main__":
    main()
