[All projects](../../README.md) / 13

# Credit risk under distribution shift

**Do ranking and probability quality agree when utilization rises?**

Fit a logistic model and a random forest. Increase utilization in the final 1,000 synthetic accounts. Compare ROC AUC, Brier score and the gap between mean prediction and observed rate.

## Result on synthetic examples

The forest ranked slightly better at 0.765 AUC versus 0.762. Logistic regression had the lower Brier score at 0.1093 versus 0.1111.

## Reproduce

From the repository root with Python 3.12, install the core environment once.

```bash
python -m pip install -r requirements.txt
python run.py credit-risk
```

[Implementation](main.py) · [Recorded output](results.json)

## Limitations

This simulation omits real underwriting constraints and fairness validation. It is a model evaluation exercise and cannot be used to assess applicants.
