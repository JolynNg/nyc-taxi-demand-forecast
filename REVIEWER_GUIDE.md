# Reviewer guide

## Which file to open

1. `taxi_demand_forecast_report.pdf`: the report.
2. `taxi_demand_forecast.html`: the full notebook with all outputs, opened in a browser.
3. `deployment/forecast_viewer.html`: interactive forecasts for each test day, opened in a browser.

## How to test the deployment

Run these from the project folder, with Python 3.10:

```bash
pip install -r requirements.txt
python deployment/test_predict.py                             # expect: 20 of 20 checks passed
python deployment/predict.py --date 2023-12-15                # one midnight forecast
python deployment/predict.py --replay 2023-11-01 2023-12-31   # expect: WAPE 18.27%, parity PASS
```

These commands do not need the raw taxi data. More detail is in `README.md`.
