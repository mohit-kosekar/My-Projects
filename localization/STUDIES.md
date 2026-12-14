[Portfolio](../README.md) · [Main experiment](README.md) · [Setup](README.md#reproduce) · [Tests](tests/test_studies.py)

# Where indoor positioning fails

A room classifier can look strong overall and struggle right at the doorway. In 180 held-out synthetic walks, the ensemble reached **94.93% balanced accuracy**. Frame accuracy was **76.36% within 25 cm** of the boundary and **98.73% farther away**. I would collect more labeled examples near the doorway before adding complexity to the network.

## Ten questions, from radio signals to offline inference

All measurements below use generated inputs. Each experiment isolates a decision. Improvements across rows cannot be added together.

| Question | Finding | Evidence |
| --- | --- | --- |
| 1. Can an array separate a reflected path? | At 10 dB with a coherent reflection, azimuth RMSE fell from 3.354° with ordinary MUSIC to 0.463° with spatial smoothing. Without the reflection, Bartlett gave the lowest error at 0.336°. | [Array simulation](array_benchmark.py) · [Sweep](results/array_benchmark.json) |
| 2. Did the tag enter or leave? | At a 600 ms deadline, a two-head temporal network reduced false entries but missed five additional crossings relative to the single-head network. | [Detector](crossing.py) · [Tradeoffs](README.md#1-crossing-direction-and-timing) |
| 3. When does a learned correction hurt? | The regressor moved 10,606 frames inside a 30 cm tolerance and pushed 2,250 outside it. | [Positioning](positioning.py) · [Metrics](results/metrics.json) |
| 4. Can we catch sudden bearing errors? | A one-frame hold reduced 90th-percentile error from 1.276 m to 0.589 m on a separate test set with injected spikes. It also held 1.20% of readings without injected spikes. | [Calibration](quality.py) · [Audit](results/quality.json) |
| 5. Can the detector run in C#? | The offline ONNX replay matched all 7,200 PyTorch frame decisions. A decision can agree across runtimes and still be wrong. | [Export](export.py) · [C#](edge/Program.cs) · [Replay](results/dotnet.json) |
| 6. Which model handles the boundary best? | The neural network alone scored 77.37% near the boundary, ahead of the ensemble's 76.36%. A direct geometric decision scored 59.76%. | [Classifier](presence.py) · [Feature comparison](results/presence.json) |
| 7. Does smoothing delay a crossing? | A trailing five-frame mean had a +0.2 s median offset and 0.321 m RMSE. A Kalman filter that rejected large innovations had a 0.0 s median offset and 0.203 m RMSE. | [Filters](motion.py) · [Tracking results](results/motion.json) |
| 8. Does the scoring deadline matter? | In a separate replay with repeated events, event F1 rose from 0.457 at 300 ms to 0.894 at 600 ms. The alarms were identical. | [Matcher](evaluation.py) · [Intervals](results/evaluation.json) |
| 9. Will a few noisy examples help? | Replacing 24 of 240 training walks with higher-noise walks changed balanced accuracy on noisy data from 87.29% to 87.45%. That small difference needs replication. | [Training mix](presence.py) · [Shift results](results/presence.json) |
| 10. Can a model suggest a cleaning rule safely? | An optional local model can suggest one bounded multiplier. The recorded run compared four fixed rules. Three passed validation and the strictest held too many clean readings. | [Rules](rules.json) · [Checks](quality.py) · [Tests](tests/test_studies.py) |

## How to interpret the comparisons

- **Array assumptions.** The simulator uses 24 complex snapshots from a 4 × 4 array, known elevation and 240 trials per condition. The smoothed estimator uses overlapping 3 × 3 subarrays and receives the true path count. Unknown path counts and calibration errors would make this harder.
- **Room presence.** The ensemble averages probabilities from gradient-boosted trees and a multilayer perceptron. Training and test sets contain separate walks. The noise study keeps the geometry fixed and varies simulated sensor errors. Transfer to real buildings remains untested.
- **Tracking and scoring.** The motion test uses 80 stop–move–stop tracks. Signed offsets can cancel, so a median of zero still allows early and late alarms. The repeated-event study uses its own 180 simulated alarm sequences, independent of the trained detector. Each alarm can match one event of the same direction within the deadline. The 95% intervals resample complete sessions 1,000 times.
- **Cleaning policy.** Stationary data sets a per-sensor reference for abrupt changes. A candidate must improve 90th-percentile error, increase median error by at most 1 cm and hold at most 2.5% of uninjected readings. Validation selects the passing rule with the lowest 90th-percentile error before testing. Any deployment requires human review.

## Reproduce the supporting studies

Follow [environment setup](README.md#reproduce) through the thread settings. From the localization directory, run all five scripts or select one. Each JSON report includes hashes of its inputs.

```bash
python studies.py
python studies.py presence
python -m unittest discover -s tests -v
```

For an optional proposal with a locally installed Ollama model, run `python quality.py --model qwen2.5:0.5b`. The request sends aggregate synthetic angle statistics to localhost. The parser rejects extra fields and multipliers outside 0.5–6. Tests use a simulated API response. The published scores use fixed rules only.
