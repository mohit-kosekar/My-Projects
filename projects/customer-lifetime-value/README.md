[All projects](../../README.md) / 07

# Customer value forecasting

**How much gross margin might an account generate over the next six months?**

Use recency, frequency, monetary value and last-month orders from the first four months. Compare a boosted absolute-error regressor with a constant median on 700 unseen accounts.

## Result on synthetic examples

Mean absolute error fell from 108.59 to 59.12 synthetic currency units per account.

## Reproduce

From the repository root with Python 3.12, install the core environment once.

```bash
python -m pip install -r requirements.txt
python run.py customer-lifetime-value
```

[Implementation](main.py) · [Recorded output](results.json)

## Limitations

A six-month estimate excludes discounting, acquisition costs and revenue beyond the forecast window. Validate on a later cohort before extending to lifetime value.
