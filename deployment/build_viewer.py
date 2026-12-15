"""Build forecast_viewer.html: an interactive page showing the deployed model's midnight forecasts.

For every day of the out-of-time test period (1 Nov - 31 Dec 2023) it runs the same steps as predict.py
(cut the history at 00:00, build the features, predict, check, fall back if needed), then embeds the forecasts,
the actual pickups and the run status in one self-contained HTML file that opens in any browser.

Only November-December is offered: the model was trained on January-October, so forecasts for those months would be
scored on data the model learned from and would look better than they really are.

Usage (from the project folder):
  python deployment/build_viewer.py          # writes deployment/forecast_viewer.html (about 30 seconds)
"""
import json
import time

import holidays
import numpy as np
import pandas as pd

import predict as p   # the deployed job: same functions, same model, same checks

FIRST_DAY, LAST_DAY = "2023-11-01", "2023-12-31"
TEMPLATE = p.HERE / "viewer_template.html"
OUT = p.HERE / "forecast_viewer.html"


def main():
    t0 = time.time()
    config, model, calendar, games, zones = p.load_static()
    history = p.validate_history(pd.read_parquet(p.HERE / "data" / "history_zone_hour.parquet"))
    actual = history.set_index(["datetime", "zone_id"])["pickups"]
    names = holidays.US(years=2023, observed=True)
    cal = calendar.set_index("date")

    days = []
    for day in pd.date_range(FIRST_DAY, LAST_DAY, freq="D"):
        known = history[history["datetime"] < day]                    # what exists at 00:00 on `day`
        assert known["datetime"].max() < day
        alerts = p.outage_alerts(known, day, calendar)
        X = p.build_day(known, day, calendar, games, zones, config)
        pred, reason = p.predict_day(model, config, X, day)          # rows: zone 1..263, each with hours 0..23
        act = actual.reindex(pd.MultiIndex.from_arrays([X["datetime"], X["zone_id"]])).to_numpy()
        hol_type = int(cal.loc[day, "holiday_type"]) if day in cal.index else 0
        has_actual = not np.isnan(act).any()
        # totals and scores at full precision, exactly as predict.py reports them
        score = {} if not has_actual else {
            "actual_total": int(act.sum()),
            "wape": float(np.abs(act - pred).sum() / act.sum()),
            "bias": float(pred.sum() / act.sum() - 1),
            "hour_a": act.reshape(-1, 24).sum(axis=0).astype(int).tolist()}
        days.append({
            "date": f"{day:%Y-%m-%d}",
            "f": np.round(pred * 10).astype(int).tolist(),            # forecast x 10 (one decimal, kept compact)
            "a": act.astype(int).tolist() if has_actual else None,
            "total": round(float(pred.sum())),
            "hour_f": [round(float(v)) for v in pred.reshape(-1, 24).sum(axis=0)],
            **score,
            "source": "model" if reason is None else f"fallback: {reason}",
            "alerts": alerts,
            "last_data": f"{known['datetime'].max():%a %d %b %H:%M}",
            "holiday": names.get(day.date(), ""),
            "major_holiday": hol_type == 2,
        })
        print(f"{day:%a %d %b}: {pred.sum():>9,.0f} forecast pickups" + ("" if reason is None else f"  FALLBACK: {reason}"))

    payload = {
        "zones": zones[["zone_id", "zone", "borough", "service_zone"]].to_dict("records"),
        "days": days,
        "model": {"trees": config["trees"], "features": len(config["features"]),
                  "trained_on": config["trained_on"], "test_wape": config.get("test_wape_pooled")},
        "built": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
    }
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", json.dumps(payload, separators=(",", ":")))
    OUT.write_text(html)
    print(f"\nWrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {len(days)} days) in {time.time() - t0:.0f}s. "
          "Open it in a browser.")


if __name__ == "__main__":
    main()
