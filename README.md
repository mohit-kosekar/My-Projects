# Applied machine learning portfolio

**Mohit Kosekar** · [GitHub](https://github.com/mohit-kosekar) · [LinkedIn](https://www.linkedin.com/in/mohit-kosekar)

A Bluetooth tag passes a doorway. A customer stops using a service. A student asks a question the help desk cannot answer. These 18 experiments explore how to turn those events into predictions, test the predictions, and decide when a model should stay silent.

All examples use generated data or hand-written fixtures. These independent, AI-assisted implementations contain no employer code, operational data, or production benchmarks.

## Start with these projects

| Experiment | What to inspect | Measured result |
| --- | --- | --- |
| [BLE doorway detection](projects/ble-room-presence/) | Array simulation, MUSIC, causal windows and held-out walks | 2 false entries across 43 simulated passes, down from 3 |
| [Edge inference](projects/edge-ml-onnx/) | ONNX export and a .NET 8 parity test | All 200 Python and C# decisions matched |
| [Subscriber churn](projects/telecom-churn-survival/) | Time-varying Cox model and PySpark validation | 3.17× lift in the weekly top decile |
| [Career services assistant](projects/career-services-rag/) | Evidence retrieval, refusal and optional local generation | 9 of 10 retrieval and refusal cases passed |

![Two simulated tag trajectories and their estimated bearings](projects/ble-room-presence/walks.png)

## Quick start

Use Python 3.12. The core suite runs 13 projects locally without API keys or model downloads.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py ble-room-presence
python run.py core
python -m unittest discover -s tests -v
```

The five additional experiments use ONNX, spaCy, tree boosting, forecasting libraries and PyTorch. On Linux, a CPU-only PyTorch wheel can be installed first with `python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu`.

```bash
python -m pip install -r requirements-all.txt
python run.py all
FULL_SUITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -v
```

The optional [Spark check](projects/telecom-churn-survival/), [.NET runner](projects/edge-ml-onnx/), and [local language model](projects/career-services-rag/) have separate setup steps. Results are recorded per folder. Numerical results can vary slightly across platforms.

## Project index

| Project | Evaluation question | Environment |
| --- | --- | --- |
| [BLE doorway detection](projects/ble-room-presence/) | Can a Bluetooth tag pass an open door without triggering a room entry? | Core |
| [Career services assistant](projects/career-services-rag/) | When should a student FAQ bot decline to answer? | Core |
| [Early subscriber churn](projects/telecom-churn-survival/) | Which active subscribers have the greatest chance of leaving this week? | Core |
| [Python to .NET edge inference](projects/edge-ml-onnx/) | Does a deployed scoring model make the same decisions as its training pipeline? | Full |
| [Clinical text extraction](projects/clinical-entities/) | Can a phrase matcher distinguish an affirmed symptom from a negated mention? | Full |
| [Literacy standards retrieval](projects/ccss-matching/) | Which learning objectives best match a teacher’s short prompt? | Core |
| [Customer value forecasting](projects/customer-lifetime-value/) | How much gross margin might an account generate over the next six months? | Core |
| [Multi-touch attribution](projects/marketing-attribution/) | How sensitive is channel credit to the attribution rule? | Core |
| [Chronic risk model comparison](projects/chronic-risk/) | Which gradient booster finds more positive labels within a fixed review budget? | Full |
| [Hospital demand forecasting](projects/hospital-demand/) | Can a forecasting model beat repeating last week’s daily volumes? | Full |
| [Tiny GPT-2 and BERT](projects/gpt2-bert/) | How do next-token prediction and bidirectional classification differ? | Full |
| [Server telemetry anomalies](projects/server-anomalies/) | Can a server look normal on each metric while the combination is unusual? | Core |
| [Credit risk under distribution shift](projects/credit-risk/) | Do ranking and probability quality agree when utilization rises? | Core |
| [Transaction review prioritization](projects/transaction-fraud/) | How many anomalous transactions can a reviewer catch in 50 checks? | Core |
| [Campaign targeting and uplift](projects/campaign-response/) | Who changes behavior because of an offer? | Core |
| [Food delivery operations](projects/delivery-analytics/) | Which zone and shift have the highest late rate, and where is time spent? | Core |
| [IoT stream quality](projects/iot-stream-quality/) | How much data does a strict arrival-order policy discard? | Core |
| [Claims review ranking](projects/claims-review/) | Does a complex model outperform a service-specific cost rule? | Core |

## How to read the results

Each folder contains the experiment, its recorded JSON output, and a short discussion of assumptions and failure modes. Tests cover temporal leakage, risk-set membership, credit conservation, fallback behavior and more. The examples are educational. They are unsuitable for clinical, credit, or other real-world decisions about individuals.

## My Data Science Projects

These four original Jupyter notebooks are also available here.

- [Cleaning a wine dataset](Mohit_Kosekar_Cleaning_a_Messy_Data_Set.ipynb) covers missing values, outliers and skew.
- [Cross-validating regression models](Mohit_Kosekar_Cross_Validating_Regression_Model.ipynb) explores city fuel economy and predictor selection.
- [Feature selection and dimensionality reduction](Mohit_Kosekar_Feature_Selection_%26_Dimensionality_Reduction.ipynb) examines online news shares.
- [New York high school dropout prediction](Mohit_Kosekar_Project_1_Implementing_and_Evaluating_a_Series_of_Regression_Models.ipynb) compares regression models using graduation data.
