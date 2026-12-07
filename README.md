# SentinelAI — Network Intrusion Detection

**A two-stage machine-learning detector for CICIDS-2017 network flows, with an analyst-facing
exploration console built in Streamlit.**

SentinelAI scores every flow as *benign* or *attack*, then names the attack family behind each
escalated flow. The companion Streamlit app turns a CSV capture into a review surface: a risk
summary, an interactive device topology, a threat feed, a per-device inspector and a model-quality
page.

---

## Architecture

Two supervised, gradient-boosted classifiers, trained on the training split only. The validation
split tunes the decision threshold and drives early stopping; the test split is touched once, for
the final report.

```text
                 Network flow (34 features)
                            │
                            ▼
              Stage 1 · binary gate (HistGradientBoosting)
                 P(attack) ≥ tuned cut-off ?
                     │                 │
                   BENIGN           ATTACK
                     │                 │
                     ▼                 ▼
                  Benign    Stage 2 · attack typing (HistGradientBoosting)
                                         │
                                         ▼
                              one of 11 attack families
```

| Stage | Task | Model | Notes |
|---|---|---|---|
| 1 | Benign vs. attack | `HistGradientBoostingClassifier` | Balanced class weights, early stopping, threshold tuned on validation |
| 2 | Attack family | `HistGradientBoostingClassifier` | Trained on escalated rows, balanced class weights, L2 / leaf-size constraints |

Both stages use native NaN handling, so missing header lengths need no imputation. `Stage 2`
predicts one of eleven families: Botnet, DDoS, DoS GoldenEye, DoS Hulk, DoS Slowhttptest,
DoS Slowloris, FTP-Patator, Infiltration / Heartbleed, PortScan, SSH-Patator, Web Attack.

---

## Results

Measured on the held-out test split (273,964 flows) by `python src/train.py`. The Stage-1
threshold was tuned to **0.390** on the validation split.

**Stage 1 · binary gate**

| Metric | Value |
|---|---|
| Accuracy | 0.99985 |
| Precision | 0.99982 |
| Recall | 0.99988 |
| F1 | 0.99985 |
| ROC-AUC | 1.00000 |
| PR-AUC | 1.00000 |
| False-positive rate | 0.00005 (11 of 213,722 benign) |
| False negatives | 7 of 60,242 attacks |

**Stage 2 · attack typing (attack rows only)**

| Metric | Value |
|---|---|
| Accuracy | 0.99992 |
| Weighted F1 | 0.99992 |
| Macro F1 | 0.98913 |

Macro-F1 dips only on statistically tiny classes — Infiltration/Heartbleed (7 test rows) and
Web Attack (15 test rows). Weighted F1 is the honest headline for a class-imbalanced problem.

**Generalisation checks** (`python src/train.py` prints these):

- Train − validation F1 gap: **+0.000115** (no overfitting).
- 3-fold cross-validation F1: **0.99944 ± 0.00024**.

### Honest caveat: near-duplicate leakage

CICIDS-2017 contains many repeated and near-repeated flows. Exact duplicates are removed before
splitting, but near-duplicates remain in both train and test. A coarse-fingerprint check in
`src/evaluate.py` reports how much of the test set shares a rounded fingerprint with training
rows, so test scores should be read as an **upper bound**. In production, every escalation still
needs an analyst.

---

## The Streamlit console

Launch it with `streamlit run app.py`. Six pages, in order:

| Page | What it shows |
|---|---|
| **Overview** | Risk banner with a flagged-share gauge, KPI row, network topology, detection split, attack-family bar |
| **Network map** | Full-width interactive topology of devices and flows, busiest devices and heaviest links |
| **Threat feed** | Ranked, filterable queue of escalated flows with confidence bands |
| **Device inspector** | One endpoint: connections, flagged share, retained flagged flows |
| **Model & data** | Stage descriptions, measured quality, and this run's inputs |
| **Guide** | Plain-language tour of every element on screen |

The sidebar exposes a **sensitivity** slider (the Stage-1 cut-off) and the loaded model's F1.
Deep links are supported: `/?view=network-map` and `/?demo=1` (loads the bundled demo capture).

The bundled `data/samples/demo_capture.csv` is a realistic ~3,100-flow sample drawn from the test
split with synthetic source/destination IPs, so the topology and inspector have something to show
before you upload anything.

---

## Dataset

[CICIDS-2017](https://www.unb.ca/cic/datasets/ids-2017.html) from the Canadian Institute for
Cybersecurity. The raw CSVs are not committed; obtain them from the official source.

Pipeline (in order):

1. **`src/data_loader.py`** — combines the five daily CSVs into
   `data/processed/combined_shuffled.parquet` via DuckDB and creates a stratified EDA sample.
2. **`src/preprocessing.py`** — strips whitespace, drops leaky/computed/constant columns,
   removes exact duplicates on the feature set, maps the raw labels to `Attack Type`, excludes
   `ATTEMPTED` rows, splits **70 / 15 / 15** (stratified), and selects the 34 modelled features
   by random-forest importance (`> 0.005`). Writes `train.parquet`, `validation.parquet`,
   `test.parquet` and `attempted.parquet`.
3. **`src/train.py`** — trains both stages, tunes the threshold, runs a K-fold sanity check and
   writes the bundle, metrics and report.
4. **`src/evaluate.py`** — re-scores the bundle on the test split (with the near-duplicate
   slice) and saves figures.

The resulting splits:

| Split | Rows |
|---|---|
| Train | 1,278,495 |
| Validation | 273,963 |
| Test | 273,964 |

---

## Project structure

```text
.
├── app.py                     # Streamlit console (six pages)
├── src/
│   ├── data_loader.py         # DuckDB CSV → parquet + EDA sample
│   ├── preprocessing.py       # clean, dedup, split, feature-select
│   ├── train.py               # two-stage training + CV + report
│   ├── evaluate.py            # standalone test evaluation + figures
│   ├── inference.py           # shared SentinelDetector, labels, thresholds
│   └── utils.py
├── data/
│   ├── raw/                   # CICIDS-2017 CSVs (not committed)
│   ├── processed/             # combined + train/validation/test parquet
│   └── samples/
│       └── demo_capture.csv   # bundled demo capture
├── models/
│   ├── SentinelAi_model.joblib
│   ├── metrics.json
│   └── label_mapping.json
├── reports/
│   ├── model_report.md
│   ├── evaluation.json
│   └── *.png                  # confusion matrices
├── notebooks/
│   └── eda.ipynb
├── .streamlit/config.toml     # dark theme
├── pyproject.toml / uv.lock / requirements.txt
└── README.md
```

---

## Getting started

Requires Python ≥ 3.12.

### With uv (recommended)

```bash
uv sync
uv run streamlit run app.py
```

### With pip / venv

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Then open <http://localhost:8501>. Click **Load demo capture**, or upload a CSV containing the 34
model features (Source IP / Destination IP columns are optional — the map is skipped without
them).

### Reproduce the models

```bash
python src/data_loader.py       # build combined parquet from data/raw CSVs
python src/preprocessing.py     # clean, dedup, split, select features
python src/train.py             # train both stages, write bundle + report
python src/evaluate.py          # optional: standalone test evaluation + figures
```

`python src/train.py --no-cv` skips the K-fold sanity check for a faster run.
`python src/evaluate.py --no-plots` skips figure generation.

---

## Tech stack

Python 3.12 · scikit-learn (HistGradientBoosting) · pandas · NumPy · DuckDB · PyArrow ·
Streamlit · Plotly · NetworkX · joblib.

---

## Scope and limits

SentinelAI is an **offline** analysis tool. It reads historical flow captures; it does not
capture packets or monitor a live network. Predictions are decision support: a clear device
means *no flow involving it crossed the cut-off in this file*, not that the device is safe.
