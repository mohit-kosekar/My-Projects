[All projects](../../README.md) / 09

# Chronic risk model comparison

**Which gradient booster finds more positive labels within a fixed review budget?**

Compare LightGBM and XGBoost on fictional visit counts, markers and history indicators. Keep 1,000 rows for evaluation. Report average precision, Brier score and positives among the top 100 predictions.

## Result on synthetic examples

LightGBM had higher average precision at 0.377 versus 0.363. XGBoost found 37 of 81 positives in the review queue, one more than LightGBM.

## Reproduce

From the repository root with Python 3.12, install the full environment once.

```bash
python -m pip install -r requirements-all.txt
python run.py chronic-risk
```

[Implementation](main.py) · [Recorded output](results.json)

## Limitations

The outcome equation and features are invented. Small differences are unstable across samples. This model cannot support real patient decisions.
