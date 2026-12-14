[Portfolio](../README.md) · [Signal and tracking studies](STUDIES.md) · [Metrics](results/metrics.json) · [Run locally](#reproduce)

# Indoor positioning and doorway crossings

A tag stops just outside a door. Can a detector avoid reporting an entry without missing someone who actually crosses? This independent, AI-assisted lab explores the question using synthetic bearings, a geometric locator, two temporal models and a .NET inference check. All code and measurements are for this simulation. No employer code, building plans or field observations are included.

![Comparison of false entries and misses](results/tradeoff.png)

## Architecture

The same simulated readings feed two independent experiments. The position correction never enters the event detector.

```mermaid
flowchart TD
    A["Three bearing sensors"] --> B["Triangulation and line residuals"]
    A --> C["Sine and cosine of bearings"]
    B --> D["Feature vectors"]
    C --> D
    D --> E["Position correction"]
    B --> F["Geometric baseline"]
    E --> G["Radial error and regressions"]
    F --> G
    D --> H["Causal temporal models"]
    H --> I["Direction and timing evaluation"]
    H --> J["Two-head ONNX export"]
    J --> K["Offline C# replay"]
    K --> L["Compare decisions"]
    I --> L
```

## 1. Crossing direction and timing

Each test condition has 600 sessions, split evenly across entry, exit, walk-by, approach and stop, approach and reverse, and movement inside. A correct event must match direction and occur from the true crossing frame through 0.6 seconds later. Early, repeated and late alarms count as extras. Each session contains at most one true event. An exact session has every required event and no extras.

| Method | Standard event F1 | Higher-noise F1 | Exact sessions, standard | Median delay on matches, standard |
| --- | ---: | ---: | ---: | ---: |
| Geometric hysteresis | 0.5124 | 0.2203 | 434/600 | 0.4 s |
| Single-head TCN | 0.8606 | 0.7277 | 562/600 | 0.1 s |
| Two-head TCN | 0.8702 | 0.7172 | 565/600 | 0.2 s |

**Interpretation.** On the standard split, the two-head model reduced false entry sessions from 14 to 6 out of 500 sessions without a true entry. Misses increased from 24 to 29 out of 200 events. The paired 95% bootstrap interval for the difference in exact sessions was −1.50 to +2.33 percentage points. At a tighter 0.3 s deadline, single-head F1 was 0.7971 and two-head F1 was 0.7583. Model choice depends on the cost of late or missed events relative to false alerts.

[Detector and evaluation](crossing.py) · [Full results](results/metrics.json)

Both TCNs use four causal convolution layers with dilations 1, 2, 4 and 8, a 31-frame receptive field, and no future frames. The first predicts background, entry or exit. The second combines a binary crossing loss with a direction loss evaluated only on the crossing and following four frames. Both require two consecutive confident frames with matching direction and use a one-second cooldown. The geometry baseline has its own validation-tuned margin and no cooldown. Each detector selects its threshold on validation event F1, with exact sessions as a tie-breaker. The comparison is between complete detectors and cannot isolate the effect of the extra head alone.

## 2. How often does ML improve triangulation?

[Positioning code](positioning.py) uses least-squares intersection of three bearing lines. Two gradient-boosted regressors predict coordinate corrections. A classifier estimates the risk of a baseline error over 30 cm. A threshold sweep on validation sessions maximizes the number of fixes minus newly introduced failures.

| Standard test, 36,000 frames | Median radial error | 90th percentile | Fixed | Broken |
| --- | ---: | ---: | ---: | ---: |
| Geometry | 28.22 cm | 59.18 cm | — | — |
| Correction from coordinates only | 20.47 cm | 41.15 cm | 10,127 | 2,463 |
| Correction with bearings and line residuals | 19.73 cm | 39.60 cm | 10,606 | 2,250 |

The richer model gained 8,356 frames within 30 cm, or 23.21 percentage points. The gain fell to 14.07 points on the stress split. The chosen rule applied a correction to 99.73% of standard frames. This is effectively an always-on correction. Test an explicit cost for unnecessary overrides before treating this gate as selective. The position and event experiments share input geometry but are evaluated separately. The detector does not consume the learned correction.

## 3. Does the exported detector behave the same in C#?

[Export](export.py) the trained two-head model to an ONNX graph with one input of shape (1, 11, 60). The [C# runner](edge/Program.cs) checks raw logits against PyTorch and independently implements the alert policy. It fails on an error over 0.0001 or any differing frame decision.

Across 120 additional sessions, Python ONNX Runtime and .NET each matched all 7,200 PyTorch frame decisions. These include background frames. Agreement measures deployment consistency. Accuracy requires a separate comparison with ground truth. The [.NET timing file](results/dotnet.json) records model load, first call and percentiles for 110 warm calls after 10 discarded calls. One call processes a full six-second sequence in memory. Hardware and runtime affect the timing. No network or live sensor latency is included.

## Reproduce

Tested with Python 3.12 on Linux CPU and .NET 8. Start at the repository root. Training creates the weights, and export creates the ONNX graph and replay inputs locally. Initial package installation and NuGet restore require internet access. No external dataset is needed.

```bash
cd localization
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -v
python studies.py
python run.py
python plot.py
python export.py
dotnet run --configuration Release --project edge
```

Twenty tests check signal processing, cleaning rules, study inputs, geometry, causality, event timing, one-to-one matching for single-crossing walks, duplicate penalties, direction, reproducibility and accounting. Numerical values may vary across hardware and package builds.

## Data and limits

[Simulation](simulation.py) generates 60 frames per session at 10 Hz. Three fixed sensors report bearings with angle-dependent bias, session offsets, random jitter and occasional outliers. The boundary is y = 0. Inputs are two geometric coordinates, three line residuals, and sine and cosine for each bearing. Training uses 900 sessions, validation 300, standard testing 600 and stress testing 600. Each split has a separate seed. The stress test increases jitter, offsets and burst frequency. Bootstraps resample complete sessions with a fixed trained model.

The same simulated layout and motion families occur in all splits. Results do not measure generalization to a new building, a real radio array or repeated crossings within one walk. For a stronger follow-up, hold out layouts, randomize sensor orientation, add outages and repeat training across seeds.
