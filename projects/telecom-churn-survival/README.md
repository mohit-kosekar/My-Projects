[All projects](../../README.md) / 03

# Early subscriber churn

**Which active subscribers have the greatest chance of leaving this week?**

A time-varying Cox model uses weekly risk sets, Breslow ties and a custom partial-likelihood gradient. Each subscriber leaves the risk set after churn. The model fits 4,000 simulated accounts and scores a separate cohort of 2,400 with a shifted feature distribution.

## Result on synthetic examples

Weekly top deciles captured 285 of 901 churn events. That is 3.17× the expected count from random weekly selection. Mean weekly ROC AUC was 0.746. An independent PySpark window aggregation reproduced both event counts and the lift.

## Reproduce

From the repository root with Python 3.12, install the core environment once.

```bash
python -m pip install -r requirements.txt
python run.py telecom-churn-survival
```

[Implementation](main.py) · [Recorded output](results.json)

## Reproduce the Spark check

With JDK 17 or 21, run from the repository root.

```bash
python -m pip install pyspark==4.0.1
python projects/telecom-churn-survival/spark_metrics.py
```

The Spark calculation orders scores inside each week and floors the review count at 10% of that week's active population.

## Limitations

The model ranks relative risk. Calibrated probabilities need a baseline hazard estimate. A retention offer needs a randomized evaluation to determine whether it prevents churn.
