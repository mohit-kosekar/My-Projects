[All projects](../../README.md) / 15

# Campaign targeting and uplift

**Who changes behavior because of an offer?**

Simulate a randomized campaign, train separate response models on treatment and control, then compare two policies on held-out observations. Each selects 2,000 recipients. Evaluate treatment minus control response inside each selected population.

## Result on synthetic examples

The response-ranked group had a 62.7% treated response rate and a 10.7 percentage point incremental effect. Uplift ranking lowered raw response to 42.7% but increased the estimated effect to 28.3 points.

## Reproduce

From the repository root with Python 3.12, install the core environment once.

```bash
python -m pip install -r requirements.txt
python run.py campaign-response
```

[Implementation](main.py) · [Recorded output](results.json)

## Limitations

The treatment effect is intentionally heterogeneous. The policies can overlap, so the reported standard errors are for each estimate individually.
