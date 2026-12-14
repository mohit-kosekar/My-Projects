[All projects](../../README.md) / 17

# IoT stream quality

**How much data does a strict arrival-order policy discard?**

Replay three simulated devices with packet loss, retransmissions and random delays. Maintain a bounded set of recent sequence numbers per device. Compare immediate cutoff with a three-position grace window.

## Result on synthetic examples

Of 846 unique packets sent, the strict policy accepted 638 and the grace window accepted 815. Another 54 expected packets were absent at the source.

## Reproduce

From the repository root with Python 3.12, install the core environment once.

```bash
python -m pip install -r requirements.txt
python run.py iot-stream-quality
```

[Implementation](main.py) · [Recorded output](results.json)

## Limitations

The window uses sequence positions. Real devices may reset counters or wrap around, and inactive device state must eventually expire.
