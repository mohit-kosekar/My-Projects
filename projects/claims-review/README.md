[All projects](../../README.md) / 18

# Claims review ranking

**Does a complex model outperform a service-specific cost rule?**

Fit expected costs by service category on 4,000 generated records. Compare raw cost, relative cost and Isolation Forest on 2,000 held-out records containing injected cost spikes.

## Result on synthetic examples

At a review budget of 50, relative cost found 45 injected cases, Isolation Forest found 31 and raw cost found 17.

## Reproduce

From the repository root with Python 3.12, install the core environment once.

```bash
python -m pip install -r requirements.txt
python run.py claims-review
```

[Implementation](main.py) · [Recorded output](results.json)

## Limitations

The injected spikes favor the relative-cost rule. An unusual amount alone provides no evidence of wrongdoing. This exercise uses fictional records only.
