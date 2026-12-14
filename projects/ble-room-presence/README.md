[All projects](../../README.md) / 01

# BLE doorway detection

**Can a Bluetooth tag pass an open door without triggering a room entry?**

A five-element virtual array receives a direct signal and one reflection. Single-source MUSIC estimates a bearing from each complex covariance matrix. The baseline thresholds this angle. A logistic model uses the current frame and five past frames to estimate room presence.

## Result on synthetic examples

On 100 held-out walks with extra noise, the temporal model produced 2 false entries in 43 hallway passes, versus 3 for the angle threshold. Frame F1 moved from 0.9609 to 0.9689. Both detectors registered all 57 entries.

![Estimated bearing on a hallway pass and an entry](walks.png)

## Reproduce

From the repository root with Python 3.12, install the core environment once.

```bash
python -m pip install -r requirements.txt
python run.py ble-room-presence
```

[Implementation](main.py) · [Recorded output](results.json)

To regenerate the chart, install matplotlib and run `python projects/ble-room-presence/plot.py`.

## Limitations

One fewer error is weak evidence. The simulated paths assume one array geometry and do not model real building materials, packet loss, or changing body orientation. A field test should hold out sites and measure detection delay.
