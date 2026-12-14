[All projects](../../README.md) / 08

# Multi-touch attribution

**How sensitive is channel credit to the attribution rule?**

Replay 500 simulated converting journeys with first-touch, last-touch, equal and position-decay credit. Verify that each method preserves total revenue before rounding.

## Result on synthetic examples

Of 54,228 synthetic revenue units, email received zero under first-touch allocation and 18,726 under last-touch allocation. Its position in the generated paths explains the difference.

## Reproduce

From the repository root with Python 3.12, install the core environment once.

```bash
python -m pip install -r requirements.txt
python run.py marketing-attribution
```

[Implementation](main.py) · [Recorded output](results.json)

## Limitations

Allocations describe touch order. Only conversions are simulated, so these shares cannot establish incremental channel impact.
