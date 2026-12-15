# Forecasting hourly NYC yellow-taxi demand by zone

Day-ahead forecast of hourly yellow-taxi **pickups** for each of the 263 valid TLC taxi zones (location IDs 1–263, including Newark Airport, EWR), from the 2023 TLC trip records. Every day at 00:00, the model predicts all 24 hours of that day for every zone (6,312 forecasts per day). Trip-history features end at least 24 hours before each target hour (verified), calendar features are known in advance, yesterday's counts are assumed complete at midnight, and the game schedules are a retrospective copy of the published schedule (both assumptions measured in notebook Section 10.7).

## Results

| WAPE (lower is better) | Validation (Jul–Oct, mean of 4 monthly folds) | Out-of-time test (Nov–Dec, pooled) |
|---|---|---|
| **Final model: LightGBM, 24 features** | **17.01%** | **18.27%** |
| Historical profile | 21.81% | 24.75% |
| Seasonal naive (same hour last week) | 22.53% | 28.48% |

The validation column is the mean of the four monthly WAPEs. Compared like for like (both pooled over zone-hours), the final model's WAPE is 16.90% on validation and 18.27% on the test.

- **36% lower forecast error (95% bootstrap interval: 24%–45% lower)** than seasonal naive on the test (7-day block bootstrap), with almost no overall bias (−0.5%). The model beats both baselines in every zone type and volume tier.
- **Where it is accurate:** the 20 busiest zones (64% of pickups) 15.5%, Manhattan's Yellow Zone 16.5%, the airports 18.5%.
- **Largest errors:** holidays with no training example (only the 12 monthly files of 2023 are available): Thanksgiving is over-forecast by 30% and Christmas Day by 45% (seasonal naive: 104% and 126%). The quietest 163 zones (0.6% of pickups, mostly 0 or 1 pickup an hour) have a WAPE of about 130%.
- **Features:** trip history (lags and same-hour averages, all ending at least 24 hours before the target hour), arrivals, calendar and holidays, zone identity, and scheduled games at four venues.
- **Tested and not used** (notebook Takeaway 10 has the full table):
  - realised weather: tested as an oracle experiment, and the model is better without it in all four validation months;
  - long-memory features, holiday-adjusted history and a school calendar;
  - a daylight-saving flag;
  - four alternative LightGBM settings;
  - XGBoost, Random Forest, a Poisson GLM and MSTL.
- **Sensitivity:**
  - Without the game schedule, the test WAPE is 18.41%.
  - If every trip feature must be at least 48 hours old (in case yesterday's data is late), validation WAPE rises by 1.15 points. This 48-hour model is a validated alternative; it is not packaged in `deployment/`.
  - Excluding the daylight-saving hour gives 18.24%.
- **How the test should be read:** it is out-of-time, not strictly blind. No November–December data was used for training, early stopping or formal selection. The calendar was known in advance, though, and citywide totals for the full year were seen during early exploration. A fresh period (2024) would give a fully blind check.

## Files

| File | Content |
|---|---|
| `REVIEWER_GUIDE.md` | Which file to open first, and how to run and test the deployment in about 5 minutes |
| `taxi_demand_forecast.ipynb` | The full analysis: cleaning, aggregation, EDA, external data, features and leakage checks, validation, baselines, models, selection, out-of-time test, conclusions |
| `taxi_demand_forecast.html` | The same notebook with all outputs, for reading without running |
| `taxi_demand_forecast_report.pdf` | Report (11 pages): approach, findings, assumptions, limitations, recommendations, sources |
| `requirements.txt` | Python packages (Python 3.10) |
| `taxi_zone_lookup.csv` | TLC zone lookup (263 zones) |
| `external/` | Weather and sports schedules downloaded by the notebook (small CSVs, no trip data) |
| `deployment/` | The daily 00:00 job (`predict.py`), its failure-scenario tests (`test_predict.py`), the saved model and configuration, hourly count history, the replay outputs and the forecast viewer |
| `outputs/figures/` | All charts |
| `outputs/cleaning_audit.csv` | Row counts removed by each cleaning rule |
| `outputs/final_config.json` | Final feature list and settings |
| `docs/METRICS.md` | Definitions and worked examples of the metrics |

Not included: the raw trip data (`data/`) and the large intermediate files the notebook regenerates (`outputs/*.parquet`, `outputs/experiments/`).

## Deployment simulation: the 00:00 run

`deployment/predict.py` simulates the daily job on historical files. It needs only the files in `deployment/` and `taxi_zone_lookup.csv`, not the raw trip data:

```bash
pip install -r requirements.txt
python deployment/predict.py --date 2023-12-15                # simulate one midnight run
python deployment/predict.py --replay 2023-11-01 2023-12-31   # every midnight of the test period, then score each day
python deployment/test_predict.py                             # failure scenarios (about 5 seconds)
```

At 00:00 on day D the job does the following:
1. Stops with an error if day D is not in the saved calendar (no guessing of holidays).
2. Cuts the history at D 00:00, with an assertion that nothing from day D or later is used, and validates its schema (columns, whole local hours, zone IDs 1–263, non-negative counts, no duplicate zone-hours).
3. Raises an alert (alert only) if yesterday looks like a suspected recording outage.
4. Rebuilds the 24 features with the notebook's formulas.
5. Checks feature order and categories against the saved configuration, then predicts 263 zones × 24 hours.
6. Checks the output: finite, non-negative, every zone and hour exactly once (otherwise the run stops).
7. Issues a fallback forecast instead (4-week same-hour average, then same hour last week, then 0, from data before 00:00 only) if the model fails, returns non-finite or negative values, meets an unseen category, or more than half of the history features are missing, and records the reason.
8. Logs warnings when yesterday's rows are incomplete, when more than 10% of the history features are missing, when D is outside the game schedule (event features set to 0: a missing schedule is not treated as confirmed absence of games), and when the fallback issues zeros.

Output per forecast day, in `deployment/forecasts/<date>/`:

| File | Content |
|---|---|
| `forecast.csv` | 6,312 rows: zone, borough, service zone, hour, predicted pickups |
| `dispatch_sheet.png` | Citywide hourly total and a heatmap of the 25 busiest zones × 24 hours (single-day runs) |
| `run_log.json` | Time of the run, last data used, model version, checks passed, warnings, fallback reason if any, outage alerts and, for past days, the day's WAPE and bias |

**Replay result (November–December, 61 midnight runs, about 0.4 seconds each):**
- **Accuracy:** WAPE 18.27% and bias −0.53%, the same as the notebook.
- **Fallbacks and warnings:** none.
- **Outage alerts:** one, a false positive at 25 Nov 01:00, the night after the day after Thanksgiving.
- **Weekly-bias monitor:** flags only the two Christmas weeks (+8.4%, +16.9%). The ±7% threshold is provisional: it was read from these test weeks and should be recalibrated in operation.
- **Parity check:** the job's forecasts equal the notebook's Section 11 test forecasts on all 385,032 zone-hours (largest difference 0). The deployed code is therefore the code that was evaluated.

`deployment/model/` and `deployment/data/history_zone_hour.parquet` are written by Section 11.5 of the notebook:
- `deployment/model/` holds the model, its configuration (feature order, data types and categories), the calendar, the game schedule and the reference forecasts.
- `history_zone_hour.parquet` holds hourly pickup and dropoff **counts** per zone from October 2023, with no trip records.

To use the notebook's own history instead, add `--history outputs/zone_hour.parquet`.

**Interactive viewer.** `deployment/forecast_viewer.html` opens in any browser and needs no server. Pick a day from 1 November to 31 December 2023 to see:
- the run status and warnings (backup forecast, outage alert, holiday);
- the day's totals, bias and WAPE;
- a citywide hourly chart;
- a table of every zone × every hour, showing the forecast, the actual, or forecast minus actual.

The table can be filtered by borough or zone, sorted by volume or error, and downloaded as CSV. Earlier days cannot be selected, because the model was trained on January–October.

The page is built by `python deployment/build_viewer.py` (about 25 seconds). The script runs the same functions as `predict.py` for each day and fills in `deployment/viewer_template.html`. A link can open a given day and view, for example `forecast_viewer.html#date=2023-11-23&view=d`.

**Failure-scenario tests.** `deployment/test_predict.py` breaks the inputs on purpose and checks that each problem is caught and reported (20 checks, all passing at submission):
- normal runs on 1 Nov, 23 Nov (Thanksgiving) and 15 Dec equal the notebook's forecasts;
- changing every value from the forecast day onwards does not change the forecast;
- previous day missing: completeness warning, 24 outage alerts, finite forecast; one zone missing yesterday: warning;
- only 3 days of history: missing-history warning;
- simulated model failure: fallback with the reason, zero-fallback warning, fallback unaffected by future data;
- non-finite model output and an unseen category: fallback with the reason;
- duplicate zone-hour keys: run stopped;
- a date outside the calendar: explicit error; a date outside the game schedule: warning, events set to 0;
- feature order, category lists and value types equal the saved model's.

**What is a simulation and what would be production.** Implemented and tested here:
- input and output checks, and the warnings above;
- the fallback forecast (4-week same-hour average → same hour last week → 0);
- outage alerts;
- weekly-bias monitoring;
- the parity check.

Not implemented (proposed in notebook Section 12.6):
- a live data feed with ingestion timestamps, and a scheduler;
- retraining;
- packaging the validated 48-hour-history model and switching to it automatically when yesterday's data is incomplete;
- UTC timestamps;
- prediction intervals;
- a monitoring dashboard.

## How to run the notebook

1. Download the 2023 yellow taxi trip records (`yellow_tripdata_2023-01.parquet` … `2023-12.parquet`) from the [NYC TLC website](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) into `data/`. The notebook stops with a clear message if any of the 12 files is missing. Pickup time and zone build the target; dropoff time and zone build the arrivals feature.
2. `pip install -r requirements.txt` (LightGBM on macOS also needs `brew install libomp`).
3. Run the notebook top to bottom.

**Reproducibility:**
- **Seed and versions:** the random seed is fixed (42), and Section 0 prints the versions of every package used.
- **Cached steps:** heavy steps save their results in `outputs/`, and the `REBUILD` flags in Section 0 control whether a step is recomputed.
- **Section 10 experiments:** each is saved under a fingerprint of its feature values, target, fold dates, settings, code version and LightGBM version. A saved result is reused only if everything matches, and it is checked row by row against the zone and hour of each forecast.
- **What the submitted run recomputed:** cleaning, aggregation, every Section 9 model and the final model. It reused the external downloads, the daily MSTL refits (spot-checked against fresh refits) and the Section 10 experiments (reused only on an exact fingerprint match).
- **Full run time:** with every flag set to `True`, a run from the raw data takes roughly 3 hours on an 8-core laptop, most of it the MSTL refits and the Section 10 experiments.
