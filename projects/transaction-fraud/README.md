[All projects](../../README.md) / 14

# Transaction review prioritization

**How many anomalous transactions can a reviewer catch in 50 checks?**

Fit logistic regression and a random forest on 15,000 synthetic transactions. Score the next 5,000. Rank the queue by predicted probability and compare average precision with precision at 50.

## Result on synthetic examples

The forest captured 25 of 67 positives compared with 17 for logistic regression. That translates to 50% versus 34% precision at the review cutoff.

## Reproduce

From the repository root with Python 3.12, install the core environment once.

```bash
python -m pip install -r requirements.txt
python run.py transaction-fraud
```

[Implementation](main.py) · [Recorded output](results.json)

## Limitations

The labels follow an invented nonlinear interaction. Real deployments require delayed label handling and monitoring of drift, cost and customer impact.
