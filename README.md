# Italy Load Forecasting: Day-Ahead Electricity Demand from Baselines to Attention

A tested time-series project that forecasts 24 hourly values of Italian electricity load from past load and calendar data, comparing baselines with RNN, CNN and attention models.

Kursat Deniz

Course project for the Time Series course (Prof. Belotti), a.y. 2026/27.

## Summary

This project forecasts the 24 hourly values of Italian national electricity load
for a target day D using only the 168 hourly values observed up to the end of day
D-1 and the calendar known in advance. We compare a ladder of simple baselines and
a Ridge model on hand-built causal features with three families of learned
sequence models (RNN, causal CNN, attention), following a chronological split
with explicit leakage control and using Terna's published day-ahead forecast only
as an external reference. On the 2019 validation year the calendar-fused GRU is
the best learned model; after the model choice is frozen and refitted on
train plus validation, the one-time 2020 test evaluation shows that the GRU beats
Ridge overall but does not beat Terna, and that most of the remaining gap comes
from the spring 2020 lockdown, a regime shift that neither fitted model handles
well.

## Question

Given the hourly Italian load observed up to the end of day D-1, how well can we
forecast the 24 hourly values of day D, and how do simple baselines compare with
learned temporal models (RNN, CNN, attention)? As an external reference we use
the day-ahead forecast published by Terna, the Italian TSO.

## Data

`veri/italy_load_hourly_2015_2020.csv` contains 50,398 hourly rows from
2015-01-01 01:00 UTC to 2020-09-30 22:00 UTC on a complete one-hour grid. The
source is Terna load data published through the ENTSO-E Transparency Platform
and packaged by Open Power System Data ("Time series", version 2020-10-06).

| column | meaning | unit |
|---|---|---|
| `utc_timestamp`, `cet_cest_timestamp` | start of the hour (UTC / local CET-CEST) | - |
| `load_mw` | actual total load, Italy | MW |
| `terna_forecast_mw` | Terna day-ahead load forecast | MW |
| `solar_mw`, `wind_mw` | actual solar / onshore wind generation | MW |

The CSV is not committed because of its size and source terms. Run
`python scripts/download_data.py` to rebuild it from the OPSD download; the
expected MD5 checksum of the file used here is
`57761d7690cf89b12f65012da92f429d`. Source, attribution and the exact column
mapping are documented in [veri/README.md](veri/README.md). The data keeps its
own terms; the MIT license in this repository covers only the code.

## Method

The work follows the six lectures of the course in order:

- **Problem formulation (Lecture 1).** Fixed-origin day-ahead forecasting: from
  the 168 hours ending at 23:00 local time of day D-1, a direct multi-output model
  predicts the 24 hourly values of day D at once. There is one sample per complete
  24-hour local day; the eleven 23/25-hour DST days are not used as target days.
- **Chronological split and leakage control (Lecture 2).** Target days are split
  by date: train 2015-01-09..2018-12-31 (1,445 days), validation 2019-01-01..2019-12-31
  (363 days), test 2020-01-01..2020-09-30 (273 days). Scalers are fitted on the
  training partition only, early stopping uses the last 20% of the training days
  (inner-validation, 289 days in 2018), model selection is frozen on validation,
  and the test partition is scored once with models refitted on train plus
  validation.
- **Baselines and causal features (Lecture 3).** Baseline ladder: training hourly
  mean, day-ahead persistence, weekly seasonal naive, and the equal-weight average
  of persistence and weekly naive. Ridge uses 83 features computed only from the
  168-hour input window and known-in-advance calendar features (weekday, Italian
  holidays, bridge days, month sine/cosine); alpha is chosen by expanding-window
  `TimeSeriesSplit` inside the training partition. Terna's forecast is never an
  input.
- **RNN (Lecture 4).** Direct multi-output LSTM and GRU sequence-to-vector models
  with hidden size 32 or 64, with and without fusion of the 13 calendar features
  of day D. Eight configurations are trained with seeds 11, 22 and 33.
- **CNN (Lecture 5).** Causal convolutional stacks and dilated TCN-like variants
  with receptive fields from 9 to 256 hours, with and without calendar fusion,
  plus a small plain CNN. Best validation CNN is the K=2 dilated temporal
  convolution with calendar features.
- **Attention (Lecture 6).** A raw hourly-token Transformer and a PatchTST-style
  Transformer on seven daily patches of 24 hours, both with four attention heads,
  positional embeddings and a calendar fusion head. Attention weights are
  inspected descriptively, and empirical 80% prediction intervals are built from
  inner-validation residuals.

## Validation results (2019)

Best model per family on the 2019 validation days (363 days). MAE and RMSE are
in MW, MAPE in %. Learned models report mean +/- standard deviation over seeds
11, 22 and 33. Sources: `results/validation_step3.csv`,
`results/validation_step4.csv`, `results/validation_step5.csv` and
`results/validation_step6.csv`.

| family | model | MAE (MW) | RMSE (MW) | MAPE (%) |
|---|---|---:|---:|---:|
| Baseline | weekly seasonal naive | 2,105.5 | 3,505.3 | 6.497 |
| Ridge | `ridge_lags_calendar_daily` (83 features, alpha 5.3367) | 798.4 | 1,346.1 | 2.451 |
| RNN | `gru_calendar_h64` | 689.6 +/- 13.2 | 1,014.9 +/- 24.1 | 2.076 +/- 0.042 |
| CNN | `tcn_k2_calendar` | 753.3 +/- 17.7 | 1,100.0 +/- 46.0 | 2.283 +/- 0.067 |
| Attention | `patch_transformer_calendar` | 699.9 +/- 23.1 | 1,031.8 +/- 36.4 | 2.131 +/- 0.077 |
| External reference | Terna day-ahead | 752.5 | 989.3 | 2.262 |

![Best validation model per family](presentation/figs/validation_best_by_family.png)

*2019 validation MAE (MW) of the best model per family and of the Terna reference.*

## Final test results (2020)

The model choice and all hyperparameters were fixed on validation before any
test evaluation. Preprocessing, Ridge and the GRU were refitted on train plus
validation (1,808 days, 2015-01-09..2019-12-31), then the test partition
(2020-01-01..2020-09-30, 273 days) was scored once. Terna has all 24 values on
all 273 test days (0 NaN days dropped). Source: `results/test_results.csv`
(monthly slices in `results/test_by_month.csv`). Lockdown is
2020-03-09..2020-05-03 (55 days); non-lockdown is the remaining 218 test days.

### Overall (273 days)

| model | MAE (MW) | RMSE (MW) | MAPE (%) |
|---|---:|---:|---:|
| Weekly seasonal naive | 1,993.5 | 3,119.8 | 6.450 |
| Ridge `ridge_lags_calendar_daily` | 909.8 | 1,433.8 | 3.081 |
| GRU `gru_calendar_h64`, mean +/- std over seeds | 802.6 +/- 55.8 | 1,156.1 +/- 107.0 | 2.710 +/- 0.197 |
| GRU seed-average ensemble (secondary row) | 732.7 | 1,048.8 | 2.458 |
| Terna day-ahead (external reference) | 719.8 | 978.2 | 2.324 |

### Lockdown (55 days)

| model | MAE (MW) | RMSE (MW) | MAPE (%) |
|---|---:|---:|---:|
| Weekly seasonal naive | 2,087.2 | 2,932.1 | 8.219 |
| Ridge `ridge_lags_calendar_daily` | 1,817.0 | 2,422.9 | 7.113 |
| GRU `gru_calendar_h64`, mean +/- std over seeds | 1,250.8 +/- 308.2 | 1,650.4 +/- 384.1 | 4.966 +/- 1.151 |
| GRU seed-average ensemble (secondary row) | 1,115.2 | 1,488.9 | 4.427 |
| Terna day-ahead (external reference) | 704.3 | 934.2 | 2.727 |

### Non-lockdown (218 days)

| model | MAE (MW) | RMSE (MW) | MAPE (%) |
|---|---:|---:|---:|
| Weekly seasonal naive | 1,969.8 | 3,165.5 | 6.004 |
| Ridge `ridge_lags_calendar_daily` | 680.9 | 1,045.6 | 2.063 |
| GRU `gru_calendar_h64`, mean +/- std over seeds | 689.5 +/- 48.3 | 982.7 +/- 92.2 | 2.142 +/- 0.159 |
| GRU seed-average ensemble (secondary row) | 636.2 | 904.6 | 1.961 |
| Terna day-ahead (external reference) | 723.8 | 988.9 | 2.222 |

The GRU row is the frozen primary model (mean and standard deviation over
seeds 11, 22, 33); the seed-average ensemble is a clearly labelled secondary
row, not the selected model.

![Test MAE overall, in lockdown and outside lockdown](presentation/figs/test_mae_by_regime.png)

*2020 test MAE (MW) of the baseline, Ridge, GRU seeds and Terna, overall and
split into lockdown and non-lockdown days.*

![Lockdown week and normal summer week in the test period](figures/19_test_lockdown_week.png)

*Two test weeks: 2020-04-06..2020-04-12 (inside the lockdown) and
2020-07-06..2020-07-12 (normal summer week). The upper panel is the week where
both fitted models fail after the regime shift; the lower panel shows normal
regime accuracy.*

## Findings

- **The GRU beats Ridge on the 2020 test.** Overall test MAE is 802.6 MW for the
  GRU seed mean versus 909.8 MW for Ridge (-107.2 MW, -11.8%), and all three GRU
  seeds beat Ridge. The seed-average ensemble reaches 732.7 MW. The frozen GRU
  was chosen on validation, where its mean MAE was 689.6 MW against 798.4 MW for
  Ridge and 699.9 MW for the best attention model.
- **Terna wins overall on the test.** Terna's day-ahead forecast has the lowest
  overall test MAE (719.8 MW), RMSE (978.2 MW) and MAPE (2.324%). The GRU seed
  mean is 82.7 MW (+11.5%) worse in MAE, every seed is worse than Terna (best
  seed 33: 741.8 MW), and even the secondary seed-average ensemble is 12.8 MW
  worse. On 2019 validation the GRU mean was slightly better than Terna
  (689.6 vs 752.5 MW), but that advantage did not transfer to the 2020 test.
- **The gap from the lockdown regime shift is large.** Inside the lockdown
  (2020-03-09..2020-05-03) the GRU mean MAE rises to 1,250.8 +/- 308.2 MW
  (+81.4% relative to non-lockdown days) and Ridge to 1,817.0 MW (+166.8%),
  while Terna stays at 704.3 MW. Outside the lockdown the GRU mean (689.5 MW),
  Ridge (680.9 MW) and Terna (723.8 MW) are close: in MAE the GRU mean and Ridge
  are essentially tied, and the overall GRU advantage over Ridge is driven by
  the lockdown weeks. The spring 2020 load level and daily shape moved away from
  the 2015-2019 training relation, so both fitted models extrapolate a changed
  regime.
- **Terna timing caveat.** Our forecast origin is 00:00 local time of day D,
  while a day-ahead TSO forecast is prepared earlier on day D-1. Our models
  therefore see several more hours of D-1 than Terna, so the Terna comparison
  is an external reference, not a fair contest (decision 17 in
  [DECISIONS.md](DECISIONS.md)).
- **Run-to-run noise is not negligible.** Learned models move by tens of MW
  between runs; the validation seed standard deviation of the GRU is 13.2 MW
  and the test seed standard deviation is 55.8 MW. An earlier RNN rerun gave
  757 +/- 72 MW for the same configuration, so differences below roughly
  50-70 MW should not be over-read (decision 22). Under that threshold the
  validation edge of the GRU over the patch Transformer (10.3 MW) is not
  decisive; the choice was frozen on validation accuracy and seed stability
  before the test run.
- **Calendar information is essential.** Load-only RNN and CNN variants are far
  worse than their calendar-fused counterparts; for example the best CNN with
  calendar fusion reaches 753.3 MW validation MAE, while the best load-only CNN
  reaches 942.9 MW and the plain CNN 3,161.1 MW.

## How to reproduce

Run from the project root with Python 3:

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
jupyter lab
```

Then open and run the notebooks in order from `01` to `07`:

1. `notebooks/01_problem_formulation.ipynb` - data, exploratory figures, ACF, forecast question
2. `notebooks/02_split_and_leakage.ipynb` - windows, chronological split, audit table, leakage checks
3. `notebooks/03_baselines_and_features.ipynb` - baseline ladder, Ridge features and CV, validation scores
4. `notebooks/04_recurrent_models.ipynb` - LSTM/GRU configurations, 3 seeds, validation comparison
5. `notebooks/05_convolutional_models.ipynb` - causal CNN/TCN models, receptive fields, validation comparison
6. `notebooks/06_attention_models.ipynb` - raw-token and patch Transformers, attention inspection, selection frozen
7. `notebooks/07_final_test.ipynb` - refit on train plus validation and one-time test evaluation
8. `notebooks/00_project_flowchart.ipynb` - flowchart of the whole project
9. `notebooks/08_live_demo.ipynb` - interactive Ridge what-if demo on 2019 validation days, never uses the 2020 test
10. `notebooks/09_feature_proof.ipynb` - checks that the 83 features only read past hours

Notebook `04` is the slow step: about 1.5 hours on CPU (24 RNN runs, about 87
minutes of training). The Keras models run with the PyTorch backend on CPU, as
configured at the top of notebooks `04`-`07`. The final test scoring in notebook
`07` is gated by the `SCORE_TEST` flag; it was set to `True` for the single
official run on 2026-12-19 05:50:56. The download script should print MD5
`57761d7690cf89b12f65012da92f429d`; if OPSD changes the upstream file, later
notebook outputs may differ slightly.

## Repository structure

```
italy-load-forecasting/
|-- README.md
|-- LICENSE                  MIT license for the code
|-- requirements.txt         pinned package versions
|-- DECISIONS.md             decision log (34 decisions, including negative results)
|-- veri/
|   `-- README.md            data source, attribution, column mapping, MD5
|-- scripts/
|   |-- download_data.py     rebuilds veri/italy_load_hourly_2015_2020.csv from OPSD
|   `-- live_demo.py         interactive Ridge what-if demo on 2019 validation days
|-- src/                     shared helpers: windows, splits, metrics, features, models
|-- notebooks/               00, 01-09, executed in order
|-- figures/                 figures produced by the notebooks
|-- results/                 validation and test CSV files, sample audit, scaler
|-- report/                  report.pdf, report.html and annotated_deck.html/.pdf
`-- presentation/            sunum.pptx, final_presentation.pptx/.pdf, figs/, make_slides.py, make_final_deck.py
```

## See the building blocks at work

## Report, slides and decision log

- [report/report.pdf](report/report.pdf) - project report (PDF); HTML version in
  [report/report.html](report/report.html)
- [presentation/sunum.pptx](presentation/sunum.pptx) - oral-exam slides
- [DECISIONS.md](DECISIONS.md) - log of design choices, leakage checks and
  things that did not work

## Related simulations

- [Attention](https://eigenarium.com/en/sim/attention/): queries, keys and values step by step.
- [Convolution](https://eigenarium.com/en/sim/convolution/): what a sliding filter does to a signal.
- [Neural Network](https://eigenarium.com/en/sim/neural-network/): training a small network from scratch.

[Eigenarium](https://eigenarium.com/en/) is my free, open collection of interactive science simulations.

## License

The code in this repository is released under the MIT license, see
[LICENSE](LICENSE). The data is not covered by this license and keeps its own
terms of use; see [veri/README.md](veri/README.md) for source and attribution.
