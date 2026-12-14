[All projects](../../README.md) / 10

# Hospital demand forecasting

**Can a forecasting model beat repeating last week’s daily volumes?**

Generate 280 days of counts with trend and a weekly cycle. Refit seasonal ARIMA and Prophet at four expanding cutoffs. Compare seven-day forecasts using mean absolute error.

## Result on synthetic examples

Across 28 forecast days the weekly baseline missed by 11.18 visits on average. ARIMA scored 10.62 and Prophet 8.11.

## Reproduce

From the repository root with Python 3.12, install the full environment once.

```bash
python -m pip install -r requirements-all.txt
python run.py hospital-demand
```

[Implementation](main.py) · [Recorded output](results.json)

## Limitations

Four windows on a smooth simulated process miss holiday closures, outbreaks and structural changes. This is a forecasting exercise only.
