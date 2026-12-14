[All projects](../../README.md) / 12

# Server telemetry anomalies

**Can a server look normal on each metric while the combination is unusual?**

Generate correlated CPU, memory and process signals. Fit a Gaussian covariance model and a marginal z-score baseline. Calibrate separate 99th-percentile thresholds on 1,000 clean observations and inject memory shifts in the test window.

## Result on synthetic examples

Mahalanobis distance detected 94.9% of injected anomalies versus 12.8% for the marginal rule. The joint model also produced five extra false alerts.

## Reproduce

From the repository root with Python 3.12, install the core environment once.

```bash
python -m pip install -r requirements.txt
python run.py server-anomalies
```

[Implementation](main.py) · [Recorded output](results.json)

## Limitations

The injected changes deliberately break correlation. Evaluate against independent incident labels and measure alerts per shift before operational use.
