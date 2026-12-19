# Data

`italy_load_hourly_2015_2020.csv` is not committed to this repository. Rebuild it
from the original source with:

```
python scripts/download_data.py
```

## Source and attribution

- Open Power System Data, *Time series* data package, version 2020-10-06:
  https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv
- Original data: ENTSO-E Transparency Platform, Italian load reported by Terna
  (TERNA S.p.A., the Italian transmission system operator).
- The data keeps its own terms of use; the MIT license in this repository
  applies only to the code.

## Output file

`scripts/download_data.py` downloads the OPSD CSV to a temporary file and keeps
the Italian national columns, renamed as follows:

| OPSD source column | output column | meaning |
|---|---|---|
| `utc_timestamp` | `utc_timestamp` | start of the hour, UTC |
| `cet_cest_timestamp` | `cet_cest_timestamp` | start of the hour, local CET/CEST |
| `IT_load_actual_entsoe_transparency` | `load_mw` | actual total load, MW |
| `IT_load_forecast_entsoe_transparency` | `terna_forecast_mw` | Terna day-ahead load forecast, MW |
| `IT_solar_generation_actual` | `solar_mw` | actual solar generation, MW |
| `IT_wind_onshore_generation_actual` | `wind_mw` | actual onshore wind generation, MW |

Only rows where `load_mw` is present are kept (50,398 rows, 2015-01-01 01:00 UTC
to 2020-09-30 22:00 UTC). Missing values in the other columns are kept as empty
cells. The script prints the shape and the MD5 checksum of the file it writes.

## Checksum of the file used for the project

MD5 of the local `veri/italy_load_hourly_2015_2020.csv` used for all results:

```
57761d7690cf89b12f65012da92f429d
```

If the script output has the same checksum, the regenerated file is identical
to the one used in the notebooks. If upstream OPSD content changes, the
checksum printed by the script will differ.
