# SentinelAI

**Two-stage network intrusion detection for CICIDS-2017, with an analyst-facing review console.**

[![Python](https://img.shields.io/badge/python-3.12%2B-001845?style=flat-square&logo=python&logoColor=00f5d4)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-HistGradientBoosting-001845?style=flat-square&logo=scikitlearn&logoColor=00f5d4)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-console-001845?style=flat-square&logo=streamlit&logoColor=00f5d4)](https://streamlit.io/)
[![Dataset](https://img.shields.io/badge/dataset-CICIDS--2017-001845?style=flat-square)](https://www.unb.ca/cic/datasets/ids-2017.html)

![SentinelAI: two-stage network intrusion detection over CICIDS-2017 flow data](docs/sentinelai-cover.png)

SentinelAI classifies every network flow as **benign** or **attack**, then assigns each escalated flow to
one of eleven attack families. A companion Streamlit application turns a CSV capture into a review
surface: a risk summary, a device topology, a ranked threat feed, a per-device inspector, and a
model-quality page.

The detector is deliberately split into two supervised stages. The binary gate can be tuned for
recall without retraining the attack classifier, and the typing stage only ever sees flows that
already crossed the escalation threshold.

---

## At a glance

| Item | Value |
|---|---|
| **Task** | Binary intrusion detection + 11-class attack typing |
| **Dataset** | CICIDS-2017 (Canadian Institute for Cybersecurity) |
| **Input** | 34 flow features produced by CICFlowMeter |
| **Stage 1** | `HistGradientBoostingClassifier`, balanced class weights |
| **Stage 2** | `HistGradientBoostingClassifier`, trained on escalated rows |
| **Operating point** | Attack probability ≥ **0.390** |
| **Held-out test set** | 273,964 flows (60,242 attacks) |
| **Stage-1 test F1** | **0.99985** |
| **Stage-2 weighted F1** | **0.99992** |
| **Bundle** | `models/SentinelAi_model.joblib`, version 2 |
| **Trained** | 2026-12-06 |

---

## Contents

- [Results](#results)
- [Architecture](#architecture)
- [The review console](#the-review-console)
- [Dataset and pipeline](#dataset-and-pipeline)
- [Getting started](#getting-started)
- [Reproducing the model](#reproducing-the-model)
- [Project structure](#project-structure)
- [Evaluation protocol](#evaluation-protocol)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [Tech stack](#tech-stack)
- [References](#references)
- [Authors](#authors)
- [License](#license)

---

## Results

All figures below are measured on the held-out test split by `src/train.py`. The decision threshold
was tuned on the validation split only; the test split was scored once.

### Stage 1 — binary gate

| Metric | Value |
|---|---|
| Accuracy | 0.99993 |
| Precision | 0.99982 |
| Recall | 0.99988 |
| F1 | 0.99985 |
| ROC-AUC | 1.00000 |
| PR-AUC | 0.999999 |
| False-positive rate | 0.00005 (11 of 213,722 benign flows) |
| False negatives | 7 of 60,242 attacks |

Confusion matrix (rows are ground truth):

|  | Predicted benign | Predicted attack |
|---|---:|---:|
| **Benign** | 213,711 | 11 |
| **Attack** | 7 | 60,235 |

### Stage 2 — attack typing

Scored on true attack rows only.

| Metric | Value |
|---|---|
| Accuracy | 0.99992 |
| Weighted F1 | 0.99992 |
| Macro F1 | 0.98913 |

| Attack family | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Botnet | 1.000 | 1.000 | 1.000 | 110 |
| DDoS | 1.000 | 1.000 | 1.000 | 14,272 |
| DoS GoldenEye | 0.999 | 1.000 | 1.000 | 1,135 |
| DoS Hulk | 1.000 | 1.000 | 1.000 | 23,770 |
| DoS Slowhttptest | 0.985 | 1.000 | 0.992 | 260 |
| DoS Slowloris | 1.000 | 1.000 | 1.000 | 518 |
| FTP-Patator | 1.000 | 1.000 | 1.000 | 596 |
| Infiltration / Heartbleed | 1.000 | 0.857 | 0.923 | 7 |
| PortScan | 1.000 | 1.000 | 1.000 | 19,115 |
| SSH-Patator | 1.000 | 1.000 | 1.000 | 444 |
| Web Attack | 1.000 | 0.933 | 0.966 | 15 |

Macro-F1 is pulled down by the two classes with fewer than twenty test rows. Weighted F1 is the
honest headline for this class distribution.

### Generalisation checks

| Check | Result |
|---|---|
| Train − validation F1 gap (Stage 1) | **+0.000115** |
| 3-fold stratified CV F1 | **0.99944 ± 0.00024** (150,000-row sample) |
| Near-duplicate-free test slice | **0.99979 F1** on 230,980 flows (84.3% of test) |

<details>
<summary>Confusion matrices (test split)</summary>

<br>

![Stage 1 confusion matrix](reports/confusion_stage1.png)

![Stage 2 confusion matrix](reports/confusion_stage2.png)

</details>

### Caveat: near-duplicate leakage

CICIDS-2017 contains many repeated and near-repeated flows. Exact duplicates are removed on the
feature set before splitting, but near-duplicates survive in both train and test. `src/evaluate.py`
reports a coarse-fingerprint slice whose signatures never appear in training; performance on that
slice (0.99979 F1) is the more conservative estimate. Even so, these scores should be read as an
**upper bound** for deployment on new networks, not as a guarantee.

---

## Architecture

![SentinelAI two-stage flow: network traffic passes a binary gate, is labelled by attack family, and reaches internal servers](docs/sentinelai-overview.png)

*Illustrative flow: seven conversations from the demo capture. Benign traffic passes the gate; escalated traffic is named by Stage 2 before it reaches a server.*

| Stage | Role | Model | Training data |
|---|---|---|---|
| 1 | Benign vs. attack | `HistGradientBoostingClassifier` | Full training split, balanced class weights, early stopping |
| 2 | Attack family | `HistGradientBoostingClassifier` | Escalated attack rows, balanced class weights, L2 and leaf-size constraints |

Both stages handle missing values natively, so incomplete header-length fields need no imputation.
Stage 2 predicts: Botnet, DDoS, DoS GoldenEye, DoS Hulk, DoS Slowhttptest, DoS Slowloris,
FTP-Patator, Infiltration / Heartbleed, PortScan, SSH-Patator, and Web Attack.

<details>
<summary>Modelled features (34)</summary>

<br>

`Dst Port`, `Flow Duration`, `Total Bwd packets`, `Total Length of Fwd Packet`,
`Total Length of Bwd Packet`, `Fwd Packet Length Max`, `Fwd Packet Length Mean`,
`Fwd Packet Length Std`, `Bwd Packet Length Max`, `Bwd Packet Length Mean`,
`Bwd Packet Length Std`, `Flow IAT Mean`, `Flow IAT Max`, `Fwd IAT Mean`, `Fwd IAT Max`,
`Bwd IAT Max`, `Fwd PSH Flags`, `Bwd PSH Flags`, `Fwd RST Flags`, `Bwd RST Flags`,
`Fwd Header Length`, `Bwd Header Length`, `Packet Length Max`, `Packet Length Mean`,
`Packet Length Std`, `RST Flag Count`, `ACK Flag Count`, `Bwd Bytes/Bulk Avg`,
`Bwd Packet/Bulk Avg`, `Subflow Fwd Bytes`, `Subflow Bwd Bytes`, `FWD Init Win Bytes`,
`Bwd Init Win Bytes`, `Fwd Seg Size Min`.

The set mixes flow volume, packet-size statistics, inter-arrival timing, TCP flag counts,
bulk/subflow counters, and initial-window/segment signals. It was selected from the cleaned raw
schema by random-forest importance (`> 0.005`), which keeps the console fast and the model
auditable.

</details>

---

## The review console

```bash
streamlit run app.py
```

Open <http://localhost:8501>, then click **Load demo capture** or upload a CSV.

| Page | Purpose |
|---|---|
| **Overview** | Risk level, flagged-share gauge, KPI row, topology preview, detection split, attack-family ranking |
| **Network map** | Full-width device topology, busiest devices, heaviest links |
| **Threat feed** | Ranked, searchable queue of escalated flows with confidence bands and CSV export |
| **Device inspector** | One endpoint: role, connection totals, flagged share, retained evidence |
| **Model & data** | Stage design, measured quality, and the inputs used for this run |
| **Guide** | Plain-language explanation of every element on screen |

### Input contract

- The CSV must contain the **34 model features** by name. Columns are matched exactly after
  whitespace is stripped.
- `Source IP` and `Destination IP` are **optional**. Without them, flow classification still runs,
  but the network map and device views are skipped. Common aliases such as `Src IP`, `src_ip`,
  `Dst IP`, and `destination_ip` are recognised.
- Files are read in 100,000-row chunks. Up to 5,000 flagged rows are retained for the threat feed.

### Deep links

| URL | Result |
|---|---|
| `/?demo=1` | Loads the bundled demo capture once |
| `/?view=network-map` | Opens the network map |
| `/?view=threat-feed&demo=1` | Loads the demo and opens the threat feed |
| `/?view=device-inspector` | Opens the device inspector |
| `/?view=model-data` | Opens model and data |
| `/?view=guide` | Opens the field guide |

The sidebar exposes the Stage-1 cut-off as a **sensitivity** slider, so an analyst can trade
false positives against missed attacks for a single capture without retraining.

The bundled `data/samples/demo_capture.csv` contains roughly 3,100 test-split flows with synthetic
source and destination IPs, giving the topology and inspector realistic material out of the box.

### Programmatic use

The console and the training pipeline share one inference module. To score a frame directly:

```python
import pandas as pd
from src.inference import SentinelDetector

detector = SentinelDetector.load("models/SentinelAi_model.joblib")
flows = pd.read_csv("data/samples/demo_capture.csv")

scored = detector.predict_frame(flows)
scored[["status", "attack_probability", "attack_type", "confidence_band"]].head()
```

`predict_frame` adds five columns:

| Column | Meaning |
|---|---|
| `status` | `ATTACK` or `BENIGN` at the active cut-off |
| `attack_probability` | Stage-1 attack probability in [0, 1] |
| `attack_type` | Stage-2 family for escalated rows, otherwise `None` |
| `confidence` | Probability of the reported decision |
| `confidence_band` | `High` (≥ 0.90), `Medium` (≥ 0.65), or `Low` |

Pass `threshold=` to override the bundle default for a single call without changing the stored
model.

---

## Dataset and pipeline

The raw [CICIDS-2017](https://www.unb.ca/cic/datasets/ids-2017.html) CSVs are **not committed**.
Download them from the Canadian Institute for Cybersecurity and place them in `data/raw/`.

| Split | Rows | Attacks | Attack share |
|---|---:|---:|---:|
| Train | 1,278,495 | 281,128 | 22.0% |
| Validation | 273,963 | 60,241 | 22.0% |
| Test | 273,964 | 60,242 | 22.0% |
| **Total** | **1,826,422** | **401,611** | **22.0%** |

Pipeline, in order:

1. **`src/data_loader.py`** — combines the raw daily CSVs with DuckDB into
   `data/processed/combined_shuffled.parquet` and creates a stratified EDA sample.
2. **`src/preprocessing.py`** — strips whitespace, drops leaky, computed, and constant columns,
   removes exact duplicate rows on the feature set, maps raw labels to `Attack Type`, excludes
   `ATTEMPTED` rows, performs a stratified **70 / 15 / 15** split, and selects the 34 modelled
   features. Writes `train.parquet`, `validation.parquet`, `test.parquet`, and `attempted.parquet`.
3. **`src/train.py`** — trains both stages, tunes the threshold on validation, runs the K-fold
   sanity check, and writes the model bundle, metrics, and report.
4. **`src/evaluate.py`** — re-scores the bundle on the test split, computes the near-duplicate-free
   slice, and saves the confusion matrices.

---

## Getting started

**Requirements:** Python 3.12 or newer.

### With uv (recommended)

```bash
uv sync
uv run streamlit run app.py
```

### With pip and a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Then open <http://localhost:8501>.

---

## Reproducing the model

```bash
python src/data_loader.py     # CSV → combined parquet
python src/preprocessing.py   # clean, deduplicate, split, select features
python src/train.py           # train both stages, write bundle + metrics + report
python src/evaluate.py        # re-score, write figures and evaluation.json
```

Useful flags:

| Flag | Effect |
|---|---|
| `python src/train.py --no-cv` | Skips the 3-fold sanity check |
| `python src/evaluate.py --no-plots` | Skips figure generation |

Generated artifacts:

| Path | Contents |
|---|---|
| `models/SentinelAi_model.joblib` | Stage 1, Stage 2, feature list, threshold, labels, metrics |
| `models/metrics.json` | Per-split and per-class metrics |
| `models/label_mapping.json` | Encoded class names |
| `reports/model_report.md` | Human-readable training report |
| `reports/evaluation.json` | Standalone test re-score and near-duplicate slice |
| `reports/confusion_stage1.png` | Binary gate confusion matrix |
| `reports/confusion_stage2.png` | Attack-family confusion matrix |

---

## Project structure

```text
.
├── app.py                       # Streamlit console (six pages)
├── src/
│   ├── data_loader.py           # DuckDB CSV → parquet + EDA sample
│   ├── preprocessing.py         # clean, deduplicate, split, feature-select
│   ├── train.py                 # two-stage training, threshold tuning, CV, report
│   ├── evaluate.py              # standalone evaluation + near-duplicate slice
│   ├── inference.py             # shared detector, labels, threshold, confidence bands
│   └── utils.py                 # shared helpers
├── data/
│   ├── raw/                     # CICIDS-2017 CSVs (not committed)
│   ├── processed/               # combined + split parquet files
│   └── samples/
│       └── demo_capture.csv     # bundled demo capture
├── models/
│   ├── SentinelAi_model.joblib  # version-2 bundle
│   ├── metrics.json
│   └── label_mapping.json
├── reports/
│   ├── model_report.md
│   ├── evaluation.json
│   └── confusion_stage*.png
├── notebooks/
│   ├── eda.ipynb
│   └── _make_demo_capture.py
├── docs/
│   ├── sentinelai-cover.png     # README cover
│   ├── sentinelai-cover.svg     # editable cover source
│   ├── sentinelai-overview.png  # architecture illustration
│   └── sentinelai-overview.svg  # editable diagram source
├── .streamlit/config.toml       # dark theme
├── pyproject.toml
├── uv.lock
├── requirements.txt
└── README.md
```

---

## Evaluation protocol

- **Split isolation.** Training, threshold tuning, and test scoring use separate splits. The test
  split is never used for model selection.
- **Threshold tuning.** The Stage-1 cut-off is chosen on validation by scanning the probability
  grid from 0.05 to 0.95 in 0.005 steps and maximising F1. The selected value (0.390) is stored in
  the bundle and used by the app by default.
- **Stability.** A 3-fold stratified cross-validation on a 150,000-row training sample checks that
  the Stage-1 score is not an artefact of one split.
- **Overfitting check.** The train − validation F1 gap is reported explicitly (+0.000115).
- **Leakage check.** A coarse fingerprint of binned feature values identifies test rows whose
  signature also occurs in training; metrics are reported with and without that slice.
- **End-to-end scoring.** `metrics.json` also contains an end-to-end result produced through
  `SentinelDetector.predict_frame`, the same path the app uses. This verifies thresholding and label
  decoding together, not just the raw classifier probabilities.

---

## Limitations and responsible use

- **Offline analysis only.** SentinelAI reads historical flow captures. It does not capture
  packets, inspect payloads, or monitor a live network.
- **Decision support, not an oracle.** A device marked clear means *no flow involving it crossed
  the cut-off in this file*, not that the device is safe.
- **Dataset bias.** CICIDS-2017 is a decade-old lab capture with synthetic attack traffic. Absolute
  scores do not transfer unchanged to production networks, encrypted traffic, or novel attacks.
- **Near-duplicate inflation.** Test scores are an upper bound; see the caveat above.
- **Schema coupling.** Inputs must use the CICFlowMeter-compatible column names and units used in
  training. Renamed or recomputed features will be rejected or silently degrade accuracy.
- **No temporal split.** The published pipeline uses a stratified random split, matching common
  CICIDS-2017 practice. A time-ordered evaluation would be a stronger test of generalisation.

---

## Tech stack

Python 3.12 · scikit-learn (`HistGradientBoostingClassifier`) · pandas · NumPy · DuckDB ·
PyArrow · Streamlit · Plotly · NetworkX · joblib · Matplotlib / Seaborn (evaluation figures).

---

## References

1. Sharafaldin, I., Lashkari, A. H., and Ghorbani, A. A. *Toward Generating a New Intrusion
   Detection Dataset and Intrusion Traffic Characterization.* ICISSP 2018, pp. 108–116.
2. Engelen, G., Rimmer, V., and Joosen, W. *Troubleshooting an Intrusion Detection Dataset: the
   CICIDS2017 Case Study.* IEEE Security and Privacy Workshops (SPW), 2021, pp. 7–12.
3. Canadian Institute for Cybersecurity. *CICIDS-2017 dataset.*
   <https://www.unb.ca/cic/datasets/ids-2017.html>
4. CICFlowMeter. <https://www.unb.ca/cic/research/applications.html>

---

## Authors

SentinelAI was designed and built by:

| Contributor | GitHub | Role |
|---|---|---|
| **Mohamed Tarek** | [@mohamed-12-tarek](https://github.com/mohamed-12-tarek) | Project author |
| **Mohamed Gamal** | [@engmohamedgamalfci-tech](https://github.com/engmohamedgamalfci-tech) | Contributor |

---

## License

No license has been declared for this repository. Contact the maintainer before redistributing or
reusing the code or model.
