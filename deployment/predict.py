"""Simulate the daily 00:00 forecasting job.

At 00:00 on day D the job:
  1. loads the hourly pickup history, validates its schema and cuts it at D 00:00 (nothing from day D or later is used),
  2. checks the last day of history for a suspected recording outage (alert only, using past data),
  3. builds the 24 model features for the 24 hours of day D (same formulas as Section 6 of the notebook),
  4. predicts pickups for 263 zones x 24 hours with the saved final model, after checking feature order and categories,
  5. checks the output (finite, non-negative, every zone and hour exactly once); if a check fails, it issues a simple
     fallback forecast instead and records why,
  6. writes forecast.csv, dispatch_sheet.png and run_log.json to forecasts/<D>/.

Usage (from the project folder):
  python deployment/predict.py --date 2023-12-15                 # one day
  python deployment/predict.py --replay 2023-11-01 2023-12-31    # every day in turn, then score each day

The model files in deployment/model/ are written by Section 11.5 of the notebook. The history defaults to
deployment/data/history_zone_hour.parquet; --history can point to the notebook's outputs/zone_hour.parquet instead.
This is a simulation of the daily job on historical files, not a production service: there is no live data feed,
scheduler, retraining or monitoring dashboard.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "model"
OUT_DIR = HERE / "forecasts"
ZONE_LOOKUP = HERE.parent / "taxi_zone_lookup.csv"

LAGS = [24, 48, 168, 336]
N_ZONES = 263
CAT_COLS = ["zone_id", "service_zone", "borough"]
EVENT_COLS = ["event_in_progress", "event_end_this_hour", "event_end_prev_hour", "event_capacity_k"]
MISSING_WARN = 0.10   # warn when more than 10% of the trip-history feature values are missing (fallback above 50%)
OUTAGE_RATIO = 0.30   # an hour below 30% of both the same hour last week and its 4-week median is flagged
C1, TEXT, TEXT2 = "#257de0", "#191919", "#666666"


# ---------------------------------------------------------------- inputs known in advance
def load_static():
    config = json.loads((MODEL_DIR / "model_config.json").read_text())
    model = lgb.Booster(model_file=str(MODEL_DIR / "lgbm_final.txt"))
    assert model.feature_name() == config["features"], "model file and config disagree on the feature list or order"
    calendar = pd.read_csv(MODEL_DIR / "calendar.csv", parse_dates=["date"])
    games = pd.read_csv(MODEL_DIR / "game_schedule.csv", parse_dates=["start", "est_end"])
    zones = (pd.read_csv(ZONE_LOOKUP).rename(columns={"LocationID": "zone_id", "Borough": "borough", "Zone": "zone"})
               .query("zone_id <= @N_ZONES").sort_values("zone_id").reset_index(drop=True))
    assert len(zones) == N_ZONES and zones["zone_id"].tolist() == list(range(1, N_ZONES + 1)), "zone lookup incomplete"
    return config, model, calendar, games, zones


def validate_history(history):
    # schema of the hourly history feed: columns, types, keys, ranges. Raises with a clear message if it is wrong.
    required = {"zone_id", "datetime", "pickups", "dropoffs"}
    missing = required - set(history.columns)
    assert not missing, f"history is missing columns: {sorted(missing)}"
    h = history[list(required)].copy()
    h["datetime"] = pd.to_datetime(h["datetime"])
    assert h["datetime"].dt.tz is None, "timestamps must be New York local time without a time zone, as in the notebook"
    assert (h["datetime"] == h["datetime"].dt.floor("h")).all(), "timestamps must be whole hours"
    assert h[["zone_id", "pickups", "dropoffs"]].notna().all().all(), "missing zone_id, pickups or dropoffs values"
    assert h["zone_id"].between(1, N_ZONES).all(), "zone_id outside 1-263"
    assert (h[["pickups", "dropoffs"]] >= 0).all().all(), "negative counts"
    assert not h.duplicated(["zone_id", "datetime"]).any(), "duplicate (zone_id, datetime) rows"
    h["zone_id"] = h["zone_id"].astype(int)
    return h


def unusable_hours(config):
    # hours whose counts are known to be unreliable (recording gap, skipped DST hour), from the notebook's config
    u = config.get("unusable_hours", {})
    gap = [pd.Timestamp(x) for x in u.get("recording_gap", ["2023-09-21 13:00", "2023-09-24 23:00"])]
    return gap[0], gap[1], pd.Timestamp(u.get("skipped_dst_hour", "2023-03-12 02:00"))


def outage_alerts(known, day, calendar):
    # flag hours of the previous day whose citywide count collapsed vs the same hour last week and the 4-week median
    city = known.groupby("datetime")["pickups"].sum()
    prev = pd.date_range(day - pd.Timedelta(days=1), day - pd.Timedelta(hours=1), freq="h")
    hol = calendar.set_index("date")
    alerts = []
    for t in prev:
        d = t.normalize()
        if d in hol.index and hol.loc[d, ["holiday_type", "day_before_major", "day_after_major"]].sum() > 0:
            continue  # holidays legitimately drop by up to ~50%
        past = [city.get(t - pd.Timedelta(weeks=w), np.nan) for w in range(1, 5)]
        now = city.get(t, np.nan)
        if np.isnan(now):
            alerts.append(f"{t:%Y-%m-%d %H:%M}: no data")
        elif not np.isnan(past[0]) and now < OUTAGE_RATIO * past[0] and now < OUTAGE_RATIO * np.nanmedian(past):
            alerts.append(f"{t:%Y-%m-%d %H:%M}: {int(now)} pickups vs {int(past[0])} a week earlier")
    return alerts


def previous_day_completeness(known, day):
    # the history feed must hold every zone for every hour of the previous day (zero-filled counts, one row each)
    prev = known[(known["datetime"] >= day - pd.Timedelta(days=1)) & (known["datetime"] < day)]
    expected = N_ZONES * 24
    return {"rows_found": int(len(prev)), "rows_expected": expected, "complete": len(prev) == expected}


def schedule_coverage(games):
    # the schedules were downloaded for whole calendar years: the years of the first and last game define the coverage
    return (pd.Timestamp(year=games["start"].min().year, month=1, day=1),
            pd.Timestamp(year=games["start"].max().year, month=12, day=31))


def check_calendar(calendar, day):
    # explicit, readable error instead of guessing holidays for a day the calendar does not cover
    if day not in set(calendar["date"]):
        raise SystemExit(f"ERROR: {day:%Y-%m-%d} is not in deployment/model/calendar.csv "
                         f"(covers {calendar['date'].min():%Y-%m-%d} to {calendar['date'].max():%Y-%m-%d}). "
                         "Extend the calendar (holiday types) before forecasting this day.")


def event_hours_for(games, day):
    # flags for the venue zones on day D, from the published schedule (as in Section 6, build_event_hours)
    rows = []
    for g in games[(games["est_end"] >= day - pd.Timedelta(hours=2)) & (games["start"] < day + pd.Timedelta(days=1))].itertuples():
        start_h, end_h = g.start.floor("h"), g.est_end.floor("h")
        for t in pd.date_range(start_h, end_h + pd.Timedelta(hours=1), freq="h"):
            rows.append({"zone_id": g.zone_id, "datetime": t, "event_in_progress": int(start_h <= t < end_h),
                         "event_end_this_hour": int(t == end_h), "event_end_prev_hour": int(t == end_h + pd.Timedelta(hours=1)),
                         "event_capacity_k": g.capacity / 1000})
    return pd.DataFrame(rows, columns=["zone_id", "datetime"] + EVENT_COLS).groupby(["zone_id", "datetime"], as_index=False).max()


# ---------------------------------------------------------------- features for one day
def shift(M, k):
    out = np.full_like(M, np.nan)
    out[:, k:] = M[:, :-k]
    return out


def rolling_mean(M, window, min_periods):
    return pd.DataFrame(M.T).rolling(window, min_periods=min_periods).mean().to_numpy().T


def build_day(known, day, calendar, games, zones, config):
    # `known` = history strictly before `day` (checked by the caller)
    lookback = pd.Timedelta(days=config.get("history_lookback_days", 35))
    gap_start, gap_end, skipped = unusable_hours(config)

    # zone x hour matrix over the look-back window plus the 24 hours to forecast (those are unknown = NaN)
    hours = pd.date_range(day - lookback, day + pd.Timedelta(hours=23), freq="h")
    grid = pd.MultiIndex.from_product([zones["zone_id"], hours], names=["zone_id", "datetime"])
    h = known.set_index(["zone_id", "datetime"])[["pickups", "dropoffs"]].reindex(grid)
    unusable = np.tile(((hours >= gap_start) & (hours <= gap_end)) | (hours == skipped), (len(zones), 1))
    P = np.where(unusable, np.nan, h["pickups"].to_numpy(float).reshape(len(zones), len(hours)))
    D = np.where(unusable, np.nan, h["dropoffs"].to_numpy(float).reshape(len(zones), len(hours)))

    # trip-history features (identical formulas to the notebook's build_features)
    f = {f"lag_{k}": shift(P, k) for k in LAGS}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        weeks = np.stack([shift(P, 168 * w) for w in range(1, 5)])
        f["same_hour_week_mean_4w"] = np.nanmean(weeks, axis=0)
        f["same_hour_week_std_4w"] = np.nanstd(weeks, axis=0)
        f["same_hour_day_mean_7d"] = np.nanmean(np.stack([shift(P, 24 * d) for d in range(1, 8)]), axis=0)
    P24 = shift(P, 24)
    f["mean_24h_lag24"] = rolling_mean(P24, 24, 12)
    f["mean_4w_lag24"] = rolling_mean(P24, 672, 336)
    f["dropoffs_lag_24"] = shift(D, 24)

    last24 = slice(len(hours) - 24, len(hours))  # the 24 hours of the forecast day
    out = pd.DataFrame({"zone_id": np.repeat(zones["zone_id"].to_numpy(), 24),
                        "datetime": np.tile(hours[last24], len(zones))})
    for name, M in f.items():
        out[name] = M[:, last24].reshape(-1).astype("float32")

    # calendar, zone and events (all known in advance)
    out["hour"] = out["datetime"].dt.hour
    out["dow"] = out["datetime"].dt.dayofweek
    out["is_weekend"] = (out["dow"] >= 5).astype(int)
    out["hour_of_week"] = out["dow"] * 24 + out["hour"]
    cal = calendar.set_index("date")
    assert day in cal.index, f"{day:%Y-%m-%d} is not in calendar.csv: extend the calendar before forecasting this day"
    for c in ["holiday_type", "day_before_major", "day_after_major"]:
        out[c] = int(cal.loc[day, c])
    out = out.merge(zones[["zone_id", "zone", "borough", "service_zone"]], on="zone_id", how="left")
    out = out.merge(event_hours_for(games, day), on=["zone_id", "datetime"], how="left")
    out[EVENT_COLS] = out[EVENT_COLS].astype("float32").fillna(0)
    return out


def training_categories(model, config):
    # category lists seen in training, as stored in the model file; the config copy must agree with them
    stored = dict(zip([c for c in config["features"] if c in CAT_COLS], model.pandas_categorical or []))
    assert set(stored) == set(CAT_COLS), "the model file does not hold the expected categorical features"
    for c, cats in config.get("categories", {}).items():
        assert [str(v) for v in cats] == [str(v) for v in stored[c]], f"config and model disagree on the {c} categories"
    return stored


def model_input(X, model, config):
    # the model's columns, in its order, with the training category lists (an unseen category is an error, not a NaN)
    feats = X[config["features"]].copy()
    for c, cats in training_categories(model, config).items():
        values = feats[c].astype(type(cats[0]))
        unseen = set(values) - set(cats)
        assert not unseen, f"unseen {c} values: {sorted(unseen)[:5]}"
        feats[c] = pd.Categorical(values, categories=cats)
    return feats


def fallback_forecast(X):
    # simple, robust forecast from the history available at 00:00: the 4-week same-hour average, then last week's
    # value, then 0 as a last resort (counted, so a zero forecast caused by missing history is never silent)
    return X["same_hour_week_mean_4w"].fillna(X["lag_168"]).fillna(0).to_numpy(float)


def fallback_zero_rows(X):
    # zone-hours for which neither the 4-week average nor last week's value exists, so the fallback issues 0
    return int((X["same_hour_week_mean_4w"].isna() & X["lag_168"].isna()).sum())


def predict_day(model, config, X, day):
    expected = pd.MultiIndex.from_product([range(1, N_ZONES + 1), pd.date_range(day, periods=24, freq="h")])
    reason = None
    try:
        pred = model.predict(model_input(X, model, config))
        trip_cols = [c for c in config["features"] if c.startswith(("lag_", "same_hour", "mean_", "dropoffs"))]
        if not np.isfinite(pred).all():
            reason = "non-finite model output"
        elif (pred < -1e-9).any():
            reason = "negative model output"
        elif X[trip_cols].isna().mean().mean() > 0.5:
            reason = "more than half of the history features are missing"
    except Exception as e:  # any failure in the model path falls back instead of stopping the morning run
        pred, reason = None, f"model error: {e}"
    if reason:
        pred = fallback_forecast(X)
    pred = np.clip(pred, 0, None)
    keys = pd.MultiIndex.from_arrays([X["zone_id"], X["datetime"]])
    assert keys.equals(expected), "output rows are not exactly 263 zones x the 24 hours of the forecast day, in order"
    assert np.isfinite(pred).all() and (pred >= 0).all()
    return pred, reason


# ---------------------------------------------------------------- outputs
def write_outputs(day, X, pred, reason, known, history, alerts, config, seconds, sheet=True, warnings_=()):
    folder = OUT_DIR / f"{day:%Y-%m-%d}"
    folder.mkdir(parents=True, exist_ok=True)
    fc = X[["zone_id", "zone", "borough", "service_zone", "datetime", "hour"]].assign(predicted_pickups=pred.round(2))
    fc.to_csv(folder / "forecast.csv", index=False)

    trip_cols = [c for c in config["features"] if c.startswith(("lag_", "same_hour", "mean_", "dropoffs"))]
    checks = {
        "input schema valid": True,  # validate_history() raised otherwise
        "no data from the forecast day or later used": bool(known["datetime"].max() < day),
        "263 zones x 24 hours, each exactly once": len(fc) == N_ZONES * 24 and not fc.duplicated(["zone_id", "datetime"]).any(),
        "feature names and order match the model": True,  # checked in load_static()
        "no unseen categories": reason is None or "unseen" not in reason,
        "forecasts finite and non-negative": bool(np.isfinite(pred).all() and (pred >= 0).all()),
        "share of missing history features": round(float(X[trip_cols].isna().mean().mean()), 4),
        "previous day complete in the history feed": previous_day_completeness(known, day)["complete"],
    }
    log = {"forecast_day": f"{day:%Y-%m-%d}", "made_at": f"{day:%Y-%m-%d} 00:00 (simulated)",
           "last_data_used": f"{known['datetime'].max():%Y-%m-%d %H:%M}",
           "model": "lgbm_final.txt", "model_trees": config["trees"], "features": len(config["features"]),
           "forecast_source": "model" if reason is None else
               f"fallback (4-week same-hour average, else last week, else 0): {reason}",
           "suspected_outage_hours_yesterday": alerts, "warnings": list(warnings_),
           "forecast_total_pickups": round(float(pred.sum())),
           "checks": checks, "run_seconds": round(seconds, 2)}
    actual = history[(history["datetime"] >= day) & (history["datetime"] < day + pd.Timedelta(days=1))]
    if len(actual) == len(fc):  # actuals available (replay of a past day): score the forecast
        a = fc.merge(actual, on=["zone_id", "datetime"])
        log["evaluation (once the day is over)"] = {
            "actual_total_pickups": int(a["pickups"].sum()),
            "WAPE": round(float(np.abs(a["pickups"] - a["predicted_pickups"]).sum() / a["pickups"].sum()), 4),
            "bias": round(float(a["predicted_pickups"].sum() / a["pickups"].sum() - 1), 4)}
    (folder / "run_log.json").write_text(json.dumps(log, indent=2))
    if sheet:
        dispatch_sheet(day, fc, folder / "dispatch_sheet.png", log["last_data_used"])
    return log


def dispatch_sheet(day, fc, path, last_data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("b", ["#f2f7fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
    fc = fc.assign(label=fc["zone"] + " (" + fc["zone_id"].astype(str) + ")")   # some zone names are shared by several IDs
    top = fc.groupby("label")["predicted_pickups"].sum().nlargest(25).index
    grid = fc[fc["label"].isin(top)].pivot_table(index="label", columns="hour", values="predicted_pickups").loc[top]
    city = fc.groupby("hour")["predicted_pickups"].sum()

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 10), gridspec_kw={"height_ratios": [1, 4], "hspace": 0.25})
    a1.bar(city.index, city.values, color=C1, width=0.8)
    a1.set_xlim(-0.5, 23.5)
    a1.set_xticks(range(24))
    a1.set_ylabel("Pickups, all zones", color=TEXT2)
    a1.set_title(f"Forecast for {day:%A %d %B %Y} (made at 00:00; last data used: {last_data})", loc="left",
                 fontweight="bold", color=TEXT)
    for s in ("top", "right"):
        a1.spines[s].set_visible(False)
    im = a2.imshow(grid.values, aspect="auto", cmap=cmap)
    a2.set_yticks(range(len(grid)), grid.index, fontsize=8.5)
    a2.set_xticks(range(24), [f"{h:02d}" for h in range(24)], fontsize=8.5)
    a2.set_xlabel("Hour of day", color=TEXT2)
    a2.set_title("Forecast pickups per hour: the 25 busiest zones of the day", loc="left", color=TEXT)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid.values[i, j]
            a2.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                    color="white" if v > np.nanquantile(grid.values, 0.6) else TEXT)
    fig.colorbar(im, ax=a2, fraction=0.025, pad=0.01).outline.set_visible(False)
    fig.savefig(path, bbox_inches="tight", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", help="forecast day, e.g. 2023-12-15")
    ap.add_argument("--replay", nargs=2, metavar=("FIRST_DAY", "LAST_DAY"), help="simulate every day in a range")
    ap.add_argument("--history", default=str(HERE / "data" / "history_zone_hour.parquet"),
                    help="hourly pickups/dropoffs per zone (default: deployment/data/history_zone_hour.parquet)")
    args = ap.parse_args()
    if not (args.date or args.replay):
        ap.error("give --date or --replay")

    config, model, calendar, games, zones = load_static()
    history = validate_history(pd.read_parquet(args.history))
    days = [pd.Timestamp(args.date)] if args.date else list(pd.date_range(*args.replay, freq="D"))

    logs, preds = [], []
    for day in days:
        t0 = time.time()
        check_calendar(calendar, day)
        known = history[history["datetime"] < day]          # the information that exists at 00:00 on `day`
        assert known["datetime"].max() < day, "data from the forecast day would be used"
        alerts = outage_alerts(known, day, calendar)
        X = build_day(known, day, calendar, games, zones, config)
        pred, reason = predict_day(model, config, X, day)
        warns = run_warnings(known, day, games, X, reason)
        log = write_outputs(day, X, pred, reason, known, history, alerts, config, time.time() - t0,
                            sheet=args.date is not None, warnings_=warns)
        logs.append(log)
        preds.append(X[["zone_id", "datetime"]].assign(forecast=pred))
        ev = log.get("evaluation (once the day is over)", {})
        if args.replay:
            print_replay_row(day, log, ev, reason, alerts, first=len(logs) == 1)
        else:
            print_day_report(day, log, ev, reason, alerts, config, calendar)

    if args.replay:
        summarise(logs, pd.concat(preds), history)


def run_warnings(known, day, games, X, reason):
    # conditions that do not stop the run but that the operator must see (also written to run_log.json)
    w = []
    comp = previous_day_completeness(known, day)
    if not comp["complete"]:
        w.append(f"previous day incomplete in the history feed: {comp['rows_found']:,} of {comp['rows_expected']:,} "
                 "zone-hours present; features using yesterday are missing for the rest")
    trip_cols = [c for c in X.columns if c.startswith(("lag_", "same_hour", "mean_", "dropoffs"))]
    share = float(X[trip_cols].isna().mean().mean())
    if share > MISSING_WARN:
        span = (day - known["datetime"].min()).days if len(known) else 0
        w.append(f"{share:.0%} of the history features are missing (history covers {span} day(s) before the forecast "
                 "day; the features look back up to 29 days). The forecast is less reliable")
    first, last = schedule_coverage(games)
    if not first <= day <= last:
        w.append(f"no game schedule for {day:%Y-%m-%d} (schedule covers {first:%Y-%m-%d} to {last:%Y-%m-%d}): event "
                 "features set to 0, i.e. no games assumed. Venue zones may be under-forecast on game nights")
    if reason is not None:
        n0 = fallback_zero_rows(X)
        if n0:
            w.append(f"fallback forecast is 0 for {n0:,} zone-hours because neither a 4-week average nor last week's "
                     "value exists for them (missing history, not a forecast of zero demand)")
    return w


def print_day_report(day, log, ev, reason, alerts, config, calendar):
    # plain-language summary of a single midnight run
    out = OUT_DIR / f"{day:%Y-%m-%d}"
    fc = pd.read_csv(out / "forecast.csv")
    by_hour = fc.groupby("hour")["predicted_pickups"].sum()
    by_zone = fc.groupby(["zone", "zone_id"])["predicted_pickups"].sum().sort_values(ascending=False)
    top3 = [f"{z} ({v:,.0f})" for (z, _), v in by_zone.head(3).items()]
    last = pd.Timestamp(log["last_data_used"])
    bool_checks = {k: v for k, v in log["checks"].items() if isinstance(v, bool)}
    failed = [k for k, v in bool_checks.items() if not v]

    lines = [f"FORECAST FOR {day:%A %d %B %Y}".upper(), ""]
    if reason is None:
        lines.append(f"  Made at midnight by the trained model, using taxi data up to {last:%a %d %b %H:%M}. "
                     + (f"All {len(bool_checks)} safety checks passed." if not failed else
                        f"{len(bool_checks) - len(failed)} of {len(bool_checks)} checks passed; failed: {', '.join(failed)}."))
    else:
        lines.append(f"  WARNING: a safety check failed ({reason}), so a simple backup forecast was issued instead "
                     "(4-week same-hour average, else last week's value, else 0). See run_log.json.")
    lines.append("  Yesterday's data looked normal." if not alerts else
                 f"  WARNING: {len(alerts)} hour(s) of yesterday's data look like a recording outage; check the feed "
                 f"before relying on this forecast ({alerts[0]}).")
    for w in log.get("warnings", []):
        lines.append(f"  WARNING: {w}.")
    cal = calendar.set_index("date")
    if day in cal.index and int(cal.loc[day, "holiday_type"]) == 2:
        lines.append("  NOTE: this is a major holiday. The training data (2023 only) has few holidays, so the "
                     "forecast is less reliable today; a planner should review it.")
    lines += ["",
              "  What to expect",
              f"    Total pickups, whole city:  about {log['forecast_total_pickups']:,}",
              f"    Busiest hour:               {by_hour.idxmax():02d}:00, about {by_hour.max():,.0f} pickups citywide",
              f"    Quietest hour:              {by_hour.idxmin():02d}:00, about {by_hour.min():,.0f} pickups citywide",
              f"    Busiest zones (whole day):  {', '.join(top3)}"]
    if ev:
        diff = log["forecast_total_pickups"] - ev["actual_total_pickups"]
        typical = config.get("test_wape_pooled")
        direction = "fewer" if diff < 0 else "more"
        meaning = ("more passengers than planned for: some may have waited longer for a taxi" if diff < 0
                   else "fewer passengers than planned for: some taxis may have driven empty")
        if abs(ev["bias"]) < 0.03:
            verdict = "The daily total was close to what happened."
        else:
            verdict = f"The forecast expected {abs(diff):,} {direction} pickups than happened ({abs(ev['bias']):.1%} {'below' if diff < 0 else 'above'} the actual total), i.e. {meaning}."
        quality = "" if typical is None else (
            f" That is {'better' if ev['WAPE'] < typical else 'worse'} than the model's average day in testing "
            f"({100 * typical:.0f} per 100).")
        lines += ["",
                  "  How the forecast did (possible only because this day is already in the past)",
                  f"    Actual pickups, whole city: {ev['actual_total_pickups']:,}",
                  f"    {verdict}",
                  f"    Looking at each zone and hour separately, the forecast was off by about "
                  f"{100 * ev['WAPE']:.0f} pickups for every 100 that happened (WAPE {ev['WAPE']:.1%}).{quality}"]
    lines += ["",
              f"  Saved in {out}",
              "    forecast.csv        the forecast for every zone and hour (263 zones x 24 hours)",
              "    dispatch_sheet.png  one-page view: citywide hourly total and the 25 busiest zones",
              "    run_log.json        technical record: data used, checks, evaluation"]
    print("\n".join(lines))


def print_replay_row(day, log, ev, reason, alerts, first):
    # one table row per replayed day
    if first:
        print(f"{'Day':<16}{'Forecast':>10}{'Actual':>10}{'Bias':>8}{'WAPE':>7}   Notes")
        print("-" * 64)
    notes = [] if reason is None else [f"FALLBACK: {reason}"]
    if alerts:
        notes.append(f"outage alert ({len(alerts)} h)")
    notes += [w.split(":")[0] for w in log.get("warnings", [])]
    print(f"{day:%a %d %b %Y}" + f"{log['forecast_total_pickups']:>10,}"
          + (f"{ev['actual_total_pickups']:>10,}{ev['bias']:>+8.1%}{ev['WAPE']:>7.1%}" if ev else " " * 25)
          + ("   " + "; ".join(notes) if notes else ""))


def summarise(logs, preds, history):
    ev = pd.DataFrame([{"day": pd.Timestamp(l["forecast_day"]), **l["evaluation (once the day is over)"]}
                       for l in logs if "evaluation (once the day is over)" in l])
    a = preds.merge(history, on=["zone_id", "datetime"])
    print(f"\nReplay of {len(logs)} days: WAPE {np.abs(a['pickups'] - a['forecast']).sum() / a['pickups'].sum():.2%}, "
          f"bias {a['forecast'].sum() / a['pickups'].sum() - 1:+.2%}; "
          f"fallback used on {sum(not l['forecast_source'].startswith('model') for l in logs)} day(s); "
          f"outage alerts on {sum(bool(l['suspected_outage_hours_yesterday']) for l in logs)} day(s)")

    # weekly bias monitoring (Section 12): flag weeks beyond +-7% (normal test weeks stayed within +-6%)
    a["week"] = a["datetime"].dt.to_period("W-SUN")
    wk = a.groupby("week")[["forecast", "pickups"]].sum()
    wk["bias"] = wk["forecast"] / wk["pickups"] - 1
    print("\nWeekly bias (flag = beyond +-7%, a sign of a level shift to investigate):")
    for w, r in wk.iterrows():
        print(f"  {w.start_time:%d %b} - {w.end_time:%d %b}: {r['bias']:+6.1%}" + ("   <- flag" if abs(r["bias"]) > 0.07 else ""))
    ev.to_csv(OUT_DIR / "replay_daily_evaluation.csv", index=False)

    # parity: the deployed job must reproduce the notebook's test forecasts (Section 11)
    ref_path = MODEL_DIR / "reference_test_forecasts.parquet"
    if ref_path.exists():
        ref = pd.read_parquet(ref_path).merge(preds, on=["zone_id", "datetime"], suffixes=("_notebook", "_job"))
        if len(ref):
            diff = np.abs(ref["forecast_notebook"] - ref["forecast_job"]).max()
            ok = np.allclose(ref["forecast_notebook"], ref["forecast_job"], rtol=1e-5, atol=1e-5)
            print(f"\nParity with the notebook's Section 11 forecasts: {len(ref):,} zone-hours compared, "
                  f"largest difference {diff:.2e} pickups -> {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
