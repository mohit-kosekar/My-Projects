# Mohit Kosekar · AI/ML Engineer

**Applied AI · Retrieval-augmented generation · Indoor positioning · Edge inference**

[Contact me on LinkedIn](https://www.linkedin.com/in/mohit-kosekar) · [Professional case studies](https://mohit-kosekar-data-scien-vey0ikg.gamma.site/) · [Project index](#project-index) · [Run the code](#quick-start)

I build machine learning models for Bluetooth-based indoor positioning in healthcare. My work spans signal quality, labeled data collection, temporal models and offline inference in C#/.NET. I previously worked on subscriber retention, customer value and healthcare analytics. I hold an MS in Data Analytics and Visualization from Yeshiva University.

## Featured projects

### [Career services RAG assistant](projects/career-services-rag/)

**Python · scikit-learn · Azure OpenAI · Ollama**

A student asks about ID for a flight. The retriever finds an ID requirement for a career fair. I tested whether requiring a second matching word could catch mistakes like this before calling an LLM.

Across 48 hand-written questions, incorrect policy matches fell from **15 to 6** on the 24 questions the assistant should decline. It still found the right policy for **21 of 24** answerable questions, down from 24. The evaluation runs offline. Both optional LLM integrations have mocked tests.

[See the failure cases](projects/career-services-rag/evaluation.json) · [Run the comparison](projects/career-services-rag/evaluate.py) · [LLM evaluation harness](projects/career-services-rag/llm_eval.py) · [Inspect the Azure OpenAI adapter](projects/career-services-rag/generate.py)

### [Indoor positioning lab](localization/) · Did the tag actually cross the doorway?

A tag stops just outside a room. A noisy bearing suggests it crossed the threshold. A false entry puts the tag in the wrong room, while waiting for additional evidence delays a real entry. My [indoor positioning lab](localization/) measures both errors.

| Engineering question | Result on held-out synthetic data | Evidence |
| --- | --- | --- |
| Can ML improve triangulation? | The 90th percentile of position error fell from **59.18 cm to 39.60 cm**. The model fixed 10,606 frames and broke 2,250 at a 30 cm tolerance. | [Geometry and correction](localization/positioning.py) · [Metrics](localization/results/metrics.json) |
| Should the network predict direction separately? | A two-head PyTorch temporal convolutional network cut false entry sessions from **14 to 6** out of 500. Missed crossings rose from 24 to 29 out of 200. | [PyTorch models](localization/crossing.py) · [Evaluation](localization/README.md) |
| Does the exported model behave the same offline? | Python and C# agreed on **7,200 of 7,200 frame decisions** across 120 additional sequences. This measures deployment consistency. | [ONNX export](localization/export.py) · [.NET replay](localization/edge/Program.cs) · [Timing](localization/results/dotnet.json) |

[Ten engineering questions and results](localization/STUDIES.md) · [Architecture](localization/README.md#architecture) · [Reproduce the lab](localization/README.md#reproduce)

![False entry sessions and missed events for single-head and dual-head models under standard and higher noise](localization/results/tradeoff.png)

**What I would choose.** For a system where false entries are especially costly, I would start with the two-head detector. If a crossing must be detected within 300 ms, I would start with the single-head model. Its event F1 was 0.797 versus 0.758 at that deadline. Both need validation on new layouts and real sensors.

## More engineering work

| Area | Example and finding | Stack |
| --- | --- | --- |
| Signal processing | [Room presence from complex I/Q samples](projects/ble-room-presence/) compares instantaneous angle estimates with a six-frame model across 100 walks. | NumPy, MUSIC, scikit-learn |
| Customer retention | [Subscriber churn](projects/telecom-churn-survival/) captures 285 of 901 churn events in weekly top deciles, a 3.17× lift over random selection. | Time-varying Cox models, PySpark |
| Applied AI | [Tiny GPT-2 and BERT](projects/gpt2-bert/) compares next-token prediction with bidirectional classification on a controlled vocabulary. | PyTorch, Hugging Face Transformers |
| Experimentation | [Campaign targeting](projects/campaign-response/) compares predicted response with incremental impact in a randomized simulation. | Python, causal inference, uplift modeling |
| Data engineering | [Sensor stream quality](projects/iot-stream-quality/) compares late packet handling. [Delivery analytics](projects/delivery-analytics/) turns event data into an operations scorecard. | Python, SQL, Power BI measures |

**Data and scope.** The lab and 18 demos are independent, AI-assisted implementations using synthetic data or hand-written examples. Reported results belong to these experiments. No employer code, customer records or internal performance figures are included. The original coursework is linked separately below.

[Automated checks](https://github.com/mohit-kosekar/My-Projects/actions/workflows/test.yml) · [Lab setup and tests](localization/README.md#reproduce) · [Project index](#project-index)

## Project index

[Indoor positioning lab](localization/) · [Signal quality, tracking and model evaluation](localization/STUDIES.md) · [Lab tests](localization/tests/test_lab.py) · [Python demo tests](tests/test_portfolio.py)

### Sensors and edge systems

| Project | Evaluation question | Environment |
| --- | --- | --- |
| [BLE doorway detection](projects/ble-room-presence/) | Can a Bluetooth tag pass an open door without triggering a room entry? | Core |
| [Python to .NET edge inference](projects/edge-ml-onnx/) | Does a deployed scoring model make the same decisions as its training pipeline? | Full |
| [IoT stream quality](projects/iot-stream-quality/) | How much data does a strict arrival-order policy discard? | Core |
| [Server telemetry anomalies](projects/server-anomalies/) | Can a server look normal on each metric while the combination is unusual? | Core |

### Language and retrieval

| Project | Evaluation question | Environment |
| --- | --- | --- |
| [Career services assistant](projects/career-services-rag/) | When should a student FAQ bot decline to answer? | Core |
| [Clinical text extraction](projects/clinical-entities/) | Can a phrase matcher distinguish an affirmed symptom from a negated mention? | Full |
| [Literacy standards retrieval](projects/ccss-matching/) | Which learning objectives best match a teacher’s short prompt? | Core |
| [Tiny GPT-2 and BERT](projects/gpt2-bert/) | How do next-token prediction and bidirectional classification differ? | Full |

### Forecasting and risk

| Project | Evaluation question | Environment |
| --- | --- | --- |
| [Hospital demand forecasting](projects/hospital-demand/) | Can a forecasting model beat repeating last week’s daily volumes? | Full |
| [Chronic risk model comparison](projects/chronic-risk/) | Which gradient booster finds more positive labels within a fixed review budget? | Full |
| [Claims review ranking](projects/claims-review/) | Does a complex model outperform a service-specific cost rule? | Core |
| [Credit risk under distribution shift](projects/credit-risk/) | Do ranking and probability quality agree when utilization rises? | Core |
| [Transaction review prioritization](projects/transaction-fraud/) | How many anomalous transactions can a reviewer catch in 50 checks? | Core |

### Retention, growth and operations

| Project | Evaluation question | Environment |
| --- | --- | --- |
| [Early subscriber churn](projects/telecom-churn-survival/) | Which active subscribers have the greatest chance of leaving this week? | Core |
| [Customer value forecasting](projects/customer-lifetime-value/) | How much gross margin might an account generate over the next six months? | Core |
| [Multi-touch attribution](projects/marketing-attribution/) | How sensitive is channel credit to the attribution rule? | Core |
| [Campaign targeting and uplift](projects/campaign-response/) | Who changes behavior because of an offer? | Core |
| [Food delivery operations](projects/delivery-analytics/) | Which zone and shift have the highest late rate, and where is time spent? | Core |

## How to read the results

Each folder contains the experiment, its recorded JSON output, and a short discussion of assumptions and failure modes. Tests cover temporal leakage, risk-set membership, credit conservation, fallback behavior and more. The examples are educational. They are unsuitable for clinical, credit, or other real-world decisions about individuals.

## Original notebooks

These four original Jupyter notebooks are also available here.

- [Cleaning a wine dataset](Mohit_Kosekar_Cleaning_a_Messy_Data_Set.ipynb) covers missing values, outliers and skew.
- [Cross-validating regression models](Mohit_Kosekar_Cross_Validating_Regression_Model.ipynb) explores city fuel economy and predictor selection.
- [Feature selection and dimensionality reduction](Mohit_Kosekar_Feature_Selection_%26_Dimensionality_Reduction.ipynb) examines online news shares.
- [New York high school dropout prediction](Mohit_Kosekar_Project_1_Implementing_and_Evaluating_a_Series_of_Regression_Models.ipynb) compares regression models using graduation data.

## Quick start

The [indoor positioning lab](localization/README.md#reproduce) has its own training and replay commands. For the 18 standalone demos, use Python 3.12. The core suite runs 13 projects locally without API keys or model downloads.

```bash
git clone https://github.com/mohit-kosekar/My-Projects.git
cd My-Projects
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

## Team projects and data pipelines

- [U.S. air quality analytics](https://github.com/mohit-kosekar/Air-Quality-Index-Findings-With-AWS-and-Tableau) · My role on the team included AWS architecture and warehouse schema design. The repository contains SQL, AWS Glue jobs and a Tableau workbook.
- [NASA TechPort](https://github.com/mohit-kosekar/Analyzing-NASA-s-Technology-Projects) · Our team compared machine learning approaches to classifying technology projects from their descriptions.
- [New York charities](https://github.com/mohit-kosekar/InformationArchitecture) · I collected public records with Selenium, transformed them with pandas and demonstrated an Amazon S3 upload.
- [Online shopping intent](https://github.com/mohit-kosekar/Mohit_Project_2_DS) · I explored shopper behavior with clustering and support vector machines.
- [Food image classification](https://github.com/mohit-kosekar/Mohit_Project_3_DS) · I trained a fastai model to distinguish pizza from pasta.
