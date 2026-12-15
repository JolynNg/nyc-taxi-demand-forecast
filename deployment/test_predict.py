"""Failure-scenario tests for the daily job (predict.py).

The replay shows that the job works on clean historical data. These tests break its inputs on purpose and check
that each problem is caught, handled and reported, rather than silently producing a plausible-looking forecast.

Usage (from the project folder):
  python deployment/test_predict.py
"""
import io
import contextlib
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd

import predict as p

DAY = pd.Timestamp("2023-12-15")
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))


config, model, calendar, games, zones = p.load_static()
history = p.validate_history(pd.read_parquet(p.HERE / "data" / "history_zone_hour.parquet"))
ref = pd.read_parquet(p.MODEL_DIR / "reference_test_forecasts.parquet")


def run(hist, day=DAY, mdl=model, cal=calendar, X_override=None):
    p.check_calendar(cal, day)
    known = hist[hist["datetime"] < day]
    X = p.build_day(known, day, cal, games, zones, config) if X_override is None else X_override
    pred, reason = p.predict_day(mdl, config, X, day)
    return known, X, pred, reason, p.run_warnings(known, day, games, X, reason)


# 1. normal run reproduces the notebook's reference forecasts (three days, including a holiday)
for d in ["2023-11-01", "2023-11-23", "2023-12-15"]:
    d = pd.Timestamp(d)
    _, X, pred, reason, w = run(history, d)
    r = ref[(ref["datetime"] >= d) & (ref["datetime"] < d + pd.Timedelta(days=1))].sort_values(["zone_id", "datetime"])
    check(f"normal run {d:%d %b}: model used, no warnings, equals notebook forecast",
          reason is None and not w and np.allclose(r["forecast"].to_numpy(), pred, atol=1e-5),
          f"max difference {np.abs(r['forecast'].to_numpy() - pred).max():.1e}")

# 2. history is truncated at 00:00: changing every value from the forecast day onwards changes nothing
future = history.copy()
m = future["datetime"] >= DAY
future.loc[m, ["pickups", "dropoffs"]] = np.random.default_rng(0).integers(0, 1000, (m.sum(), 2))
_, _, base, _, _ = run(history)
_, _, scrambled, _, _ = run(future)
check("future data (forecast day and later) has no effect on the forecast", np.array_equal(base, scrambled))

# 3. the previous day is missing from the feed: warned, outage alerts raised, forecast still finite
missing = history[~((history["datetime"] >= DAY - pd.Timedelta(days=1)) & (history["datetime"] < DAY))]
known, X, pred, reason, w = run(missing)
alerts = p.outage_alerts(known, DAY, calendar)
check("previous day missing: completeness warning raised", any("previous day incomplete" in x for x in w), w[0][:90] if w else "")
check("previous day missing: 24 'no data' outage alerts", sum("no data" in a for a in alerts) == 24)
check("previous day missing: forecast finite and non-negative", np.isfinite(pred).all() and (pred >= 0).all(),
      f"source = {'model' if reason is None else 'fallback'}")

# 4. previous day partly missing (one zone): detected by row count
partial = history[~((history["datetime"] >= DAY - pd.Timedelta(days=1)) & (history["datetime"] < DAY) & (history["zone_id"] == 161))]
_, _, _, _, w = run(partial)
check("one zone missing yesterday: completeness warning", any("6,288 of 6,312" in x for x in w))

# 5. almost no history (3 days): half of the history features are missing; the model still runs (the fallback would
#    have even less to work with) but the run is flagged
short = history[history["datetime"] >= DAY - pd.Timedelta(days=3)]
_, X, pred, reason, w = run(short)
check("3 days of history: missing-history warning", any("history features are missing" in x for x in w),
      next((x[:80] for x in w if "missing" in x), ""))

# 6. fallback forced on short history: it uses only data before 00:00, and its zeros are reported, not silent
class FailModel:
    pandas_categorical = model.pandas_categorical
    def predict(self, X):
        raise RuntimeError("simulated model failure")
_, Xf, pf, rf, wf = run(short, mdl=FailModel())
_, _, pf2, _, _ = run(future[future["datetime"] >= DAY - pd.Timedelta(days=3)], mdl=FailModel())
check("model failure: fallback used with the error as reason", rf is not None and "simulated model failure" in rf, rf or "")
check("fallback on short history: zero forecasts are warned", any("fallback forecast is 0" in x for x in wf),
      next((x[:75] for x in wf if "fallback" in x), ""))
check("fallback ignores future data", np.array_equal(pf, pf2))

# 7. the model returns NaN: caught, fallback with a reason
class NaNModel:
    pandas_categorical = model.pandas_categorical
    def predict(self, X):
        return np.full(len(X), np.nan)
_, _, pred, reason, _ = run(history, mdl=NaNModel())
check("non-finite model output: fallback", reason == "non-finite model output" and np.isfinite(pred).all(), reason or "")

# 8. an unseen category (a borough the model never saw): caught, fallback with a reason
X = p.build_day(history[history["datetime"] < DAY], DAY, calendar, games, zones, config)
X.loc[X["zone_id"] == 1, "borough"] = "Atlantis"
_, _, pred, reason, _ = run(history, X_override=X)
check("unseen category: fallback with reason", reason is not None and "unseen borough" in reason, reason or "")

# 9. duplicate or missing keys: the run stops instead of writing an incomplete forecast
X = p.build_day(history[history["datetime"] < DAY], DAY, calendar, games, zones, config)
try:
    p.predict_day(model, config, pd.concat([X.iloc[:-1], X.iloc[[0]]], ignore_index=True), DAY)
    check("duplicate / missing zone-hour keys: run stopped", False)
except AssertionError as e:
    check("duplicate / missing zone-hour keys: run stopped", True, str(e)[:70])

# 10. a day outside the calendar: explicit error, no guess
try:
    with contextlib.redirect_stdout(io.StringIO()):
        run(history, pd.Timestamp("2024-01-02"))
    check("day outside the calendar: explicit error", False)
except SystemExit as e:
    check("day outside the calendar: explicit error", "not in deployment/model/calendar.csv" in str(e), str(e)[:70])

# 11. a day outside the game schedule (calendar extended to 1 Jan 2024): events set to 0 with a warning
cal2 = pd.concat([calendar, pd.DataFrame({"date": [pd.Timestamp("2024-01-01")], "holiday_type": [2],
                                          "day_before_major": [0], "day_after_major": [0]})], ignore_index=True)
_, X, pred, reason, w = run(history, pd.Timestamp("2024-01-01"), cal=cal2)
check("day outside the game schedule: warning, events assumed absent",
      any("no game schedule" in x for x in w) and (X[p.EVENT_COLS] == 0).all().all(), next((x[:70] for x in w if "schedule" in x), ""))

# 12. model and configuration load without the notebook; feature order, categories and value types match
feats = p.model_input(p.build_day(history[history["datetime"] < DAY], DAY, calendar, games, zones, config), model, config)
cats_ok = all(list(feats[c].cat.categories) == list(cats) for c, cats in zip(p.CAT_COLS, model.pandas_categorical))
kinds_ok = all((config["dtypes"][c] == "category") == isinstance(feats[c].dtype, pd.CategoricalDtype) and
               (config["dtypes"][c] == "category" or (np.dtype(config["dtypes"][c]).kind == "f") == (feats[c].dtype.kind == "f"))
               for c in config["features"])
check("feature order equals the model's", list(feats.columns) == model.feature_name())
check("category lists equal the training categories", cats_ok)
check("categorical / integer / float types match the saved configuration", kinds_ok)

print(f"\n{sum(results)} of {len(results)} checks passed")
raise SystemExit(0 if all(results) else 1)
