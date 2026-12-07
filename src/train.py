"""Train the two-stage SentinelAI intrusion detector.

Stage 1  binary gate      benign vs attack          (supervised, calibrated)
Stage 2  attack typing    which attack family       (multi-class)

Design notes
------------
* Everything is fitted on the training split only.  The validation split is
  used for the Stage-1 decision threshold and the Stage-2 early-stopping split.
  The test split is touched once, for the final report.
* Both models are gradient-boosted trees with early stopping, leaf-size and
  L2 constraints.  That combination keeps the capacity in check, which is what
  prevents both overfitting (memorising rows) and underfitting (a gate that
  misses attacks, like a single Isolation Forest trained on benign rows only).
* The script prints train / validation / test scores side by side so the
  generalisation gap is visible and auditable.

Run with:  python src/train.py
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from inference import ATTACK_LABELS, TARGET_COLUMNS, SentinelDetector

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODEL_PATH = MODELS_DIR / "SentinelAi_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
LABELS_PATH = MODELS_DIR / "label_mapping.json"
REPORT_PATH = REPORTS_DIR / "model_report.md"

RANDOM_STATE = 42


# --------------------------------------------------------------------------- io
def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    paths = {
        "train": PROCESSED_DIR / "train.parquet",
        "validation": PROCESSED_DIR / "validation.parquet",
        "test": PROCESSED_DIR / "test.parquet",
    }
    missing = [name for name, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing processed splits: {missing}. Run `python src/preprocessing.py` first."
        )

    train = pd.read_parquet(paths["train"])
    validation = pd.read_parquet(paths["validation"])
    test = pd.read_parquet(paths["test"])

    features = [c for c in train.columns if c not in TARGET_COLUMNS]
    leaked = [c for c in features if c not in validation.columns or c not in test.columns]
    if leaked:
        raise ValueError(f"Splits disagree on feature columns: {leaked}")

    return train, validation, test, features


def resolve_labels(frame: pd.DataFrame) -> dict[int, str]:
    """Readable family names for the encoded attack codes.

    Prefer the curated table so the bundle never stores the raw LabelEncoder text
    (which joins several sub-attacks into one long string). A stale on-disk
    mapping only fills codes the curated table does not know about.
    """
    codes = sorted(int(c) for c in frame["Attack Type"].unique())

    stored: dict[int, str] = {}
    if LABELS_PATH.exists():
        try:
            stored = {
                int(k): str(v)
                for k, v in json.loads(LABELS_PATH.read_text(encoding="utf-8")).items()
            }
        except (ValueError, TypeError):
            stored = {}

    resolved: dict[int, str] = {}
    for code in codes:
        if code in ATTACK_LABELS:
            resolved[code] = ATTACK_LABELS[code]
        elif code in stored:
            resolved[code] = stored[code]
        else:
            label_values = (
                frame.loc[frame["Attack Type"] == code, "Label"].dropna().unique().tolist()
            )
            resolved[code] = (
                " / ".join(sorted(str(v) for v in label_values))
                if label_values
                else f"Class {code}"
            )
    return resolved


def clean_matrix(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Numeric, finite matrix. Trees handle NaN natively; infinity does not."""
    X = frame.loc[:, features].apply(pd.to_numeric, errors="coerce")
    return X.replace([np.inf, -np.inf], np.nan)


# ----------------------------------------------------------------------- models
def build_stage1() -> HistGradientBoostingClassifier:
    """Binary gate. class_weight keeps recall high on the minority attack class."""
    return HistGradientBoostingClassifier(
        learning_rate=0.09,
        max_iter=400,
        max_leaf_nodes=63,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.85,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=30,
        scoring="loss",
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )


def build_stage2() -> HistGradientBoostingClassifier:
    """Attack family classifier with the same regularisation story."""
    return HistGradientBoostingClassifier(
        learning_rate=0.08,
        max_iter=500,
        max_leaf_nodes=48,
        min_samples_leaf=12,
        l2_regularization=1.0,
        max_features=0.85,
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=35,
        scoring="loss",
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )


# --------------------------------------------------------------------- metrics
def stage1_scores(y_true, proba, threshold: float) -> dict[str, Any]:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, pred)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, pred)), 6),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 6),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 6),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "false_positive_rate": round(float(fp / (fp + tn)) if (fp + tn) else 0.0, 6),
        "false_negative_rate": round(float(fn / (fn + tp)) if (fn + tp) else 0.0, 6),
        "rows": int(len(y_true)),
    }


def tune_threshold(y_true, proba) -> tuple[float, float]:
    """Pick the Stage-1 cut-off that maximises F1 on the validation split."""
    grid = np.round(np.arange(0.05, 0.951, 0.005), 3)
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        score = f1_score(y_true, (proba >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_t, best_f1 = float(t), float(score)
    return best_t, float(best_f1)


def stage2_scores(y_true, pred, labels: dict[int, str]) -> dict[str, Any]:
    names = [labels.get(int(c), f"Class {c}") for c in sorted(set(np.unique(y_true)) | set(np.unique(pred)))]
    present = sorted(set(np.unique(y_true)) | set(np.unique(pred)))
    display = [labels.get(int(c), f"Class {c}") for c in present]
    report = classification_report(
        y_true, pred, labels=present, target_names=display,
        output_dict=True, zero_division=0,
    )
    per_class = {
        labels.get(int(c), f"Class {c}"): {
            "precision": round(float(report[labels.get(int(c), f"Class {c}")]["precision"]), 6),
            "recall": round(float(report[labels.get(int(c), f"Class {c}")]["recall"]), 6),
            "f1": round(float(report[labels.get(int(c), f"Class {c}")]["f1-score"]), 6),
            "support": int(report[labels.get(int(c), f"Class {c}")]["support"]),
        }
        for c in present
    }
    return {
        "accuracy": round(float(accuracy_score(y_true, pred)), 6),
        "macro_f1": round(float(f1_score(y_true, pred, average="macro", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(y_true, pred, average="weighted", zero_division=0)), 6),
        "per_class": per_class,
        "labels_seen": names,
        "rows": int(len(y_true)),
    }


def cross_validate_stage1(
    X: pd.DataFrame,
    y: pd.Series,
    sample_size: int = 150_000,
    folds: int = 3,
) -> dict[str, Any]:
    """K-fold sanity check on a stratified sample: mean +/- std of F1."""
    if len(X) > sample_size:
        X_s, _, y_s, _ = train_test_split(
            X, y, train_size=sample_size, stratify=y, random_state=RANDOM_STATE
        )
    else:
        X_s, y_s = X, y

    scores: list[float] = []
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_s, y_s), start=1):
        model = build_stage1()
        model.fit(X_s.iloc[tr_idx], y_s.iloc[tr_idx])
        proba = model.predict_proba(X_s.iloc[va_idx])[:, 1]
        _, fold_f1 = tune_threshold(y_s.iloc[va_idx], proba)
        scores.append(fold_f1)
        print(f"    fold {fold}/{folds}: F1 = {fold_f1:.5f}")

    return {
        "folds": folds,
        "sample_rows": int(len(X_s)),
        "mean_f1": round(float(np.mean(scores)), 6),
        "std_f1": round(float(np.std(scores)), 6),
        "scores": [round(float(s), 6) for s in scores],
    }


# ------------------------------------------------------------------------ main
def main() -> None:
    parser = argparse.ArgumentParser(description="Train SentinelAI")
    parser.add_argument("--no-cv", action="store_true", help="Skip the K-fold sanity check")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("SENTINELAI · TRAINING")
    print("=" * 68)

    train, validation, test, features = load_splits()
    labels = resolve_labels(train)
    print(f"features        : {len(features)}")
    print(f"train / val / test rows: {len(train):,} / {len(validation):,} / {len(test):,}")

    X_train = clean_matrix(train, features)
    X_val = clean_matrix(validation, features)
    X_test = clean_matrix(test, features)

    y_train = train["Bin Label"].astype(int).to_numpy()
    y_val = validation["Bin Label"].astype(int).to_numpy()
    y_test = test["Bin Label"].astype(int).to_numpy()

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": len(features),
        "rows": {"train": len(train), "validation": len(validation), "test": len(test)},
        "labels": labels,
    }

    if not args.no_cv:
        print("\n[0/3] 3-fold cross-validation (Stage 1, stratified sample)")
        report["stage1_cv"] = cross_validate_stage1(X_train, pd.Series(y_train))

    # ------------------------------------------------------------- stage 1
    print("\n[1/3] Stage 1 · binary gate (HistGradientBoosting)")
    stage1 = build_stage1()
    stage1.fit(X_train, y_train)
    print(f"    iterations used: {stage1.n_iter_}")

    proba_train = stage1.predict_proba(X_train)[:, 1]
    proba_val = stage1.predict_proba(X_val)[:, 1]
    proba_test = stage1.predict_proba(X_test)[:, 1]

    threshold, val_best_f1 = tune_threshold(y_val, proba_val)
    print(f"    tuned threshold: {threshold:.3f} (validation F1 {val_best_f1:.5f})")
    print(f"    F1 at 0.50     : {f1_score(y_val, (proba_val >= 0.5).astype(int)):.5f}")

    report["stage1"] = {
        "train": stage1_scores(y_train, proba_train, threshold),
        "validation": stage1_scores(y_val, proba_val, threshold),
        "test": stage1_scores(y_test, proba_test, threshold),
        "threshold_at_0_5": stage1_scores(y_val, proba_val, 0.5),
    }
    for split in ("train", "validation", "test"):
        m = report["stage1"][split]
        print(
            f"    {split:11s} acc={m['accuracy']:.5f} prec={m['precision']:.5f} "
            f"rec={m['recall']:.5f} f1={m['f1']:.5f} pr_auc={m['pr_auc']:.5f}"
        )
    gap = report["stage1"]["train"]["f1"] - report["stage1"]["validation"]["f1"]
    report["stage1"]["generalisation_gap_f1"] = round(float(gap), 6)
    print(f"    train-minus-validation F1 gap: {gap:+.6f}")

    # ------------------------------------------------------------- stage 2
    print("\n[2/3] Stage 2 · attack typing (HistGradientBoosting)")
    attack_train = train["Bin Label"].astype(int) == 1
    attack_val = validation["Bin Label"].astype(int) == 1
    attack_test = test["Bin Label"].astype(int) == 1

    stage2 = build_stage2()
    stage2.fit(X_train[attack_train], train.loc[attack_train, "Attack Type"].astype(int))
    print(f"    iterations used: {stage2.n_iter_}")

    y2_train = train.loc[attack_train, "Attack Type"].astype(int).to_numpy()
    y2_val = validation.loc[attack_val, "Attack Type"].astype(int).to_numpy()
    y2_test = test.loc[attack_test, "Attack Type"].astype(int).to_numpy()

    report["stage2"] = {
        "train": stage2_scores(y2_train, stage2.predict(X_train[attack_train]), labels),
        "validation": stage2_scores(y2_val, stage2.predict(X_val[attack_val]), labels),
        "test": stage2_scores(y2_test, stage2.predict(X_test[attack_test]), labels),
    }
    for split in ("train", "validation", "test"):
        m = report["stage2"][split]
        print(
            f"    {split:11s} acc={m['accuracy']:.5f} macroF1={m['macro_f1']:.4f} "
            f"weightedF1={m['weighted_f1']:.5f}"
        )
    gap2 = report["stage2"]["train"]["macro_f1"] - report["stage2"]["validation"]["macro_f1"]
    report["stage2"]["generalisation_gap_macro_f1"] = round(float(gap2), 6)

    # ---------------------------------------------------- end-to-end scoring
    print("\n[3/3] End-to-end report on the untouched test split")
    detector = SentinelDetector(
        {
            "stage1": stage1,
            "stage2": stage2,
            "features": features,
            "threshold": threshold,
            "labels": labels,
            "metrics": {},
            "version": 2,
        }
    )
    framed = detector.predict_frame(test, threshold=threshold)
    e2e_pred = (framed["status"] == "ATTACK").astype(int).to_numpy()
    e2e = stage1_scores(y_test, framed["attack_probability"].to_numpy(), threshold)
    report["end_to_end"] = e2e
    print(
        f"    flagged {int(e2e_pred.sum()):,} of {len(e2e_pred):,} flows · "
        f"F1={e2e['f1']:.5f} · FPR={e2e['false_positive_rate']:.5f}"
    )

    # --------------------------------------------------------------- persist
    report["confusion_matrix_stage1_test"] = {
        "labels": ["benign", "attack"],
        "matrix": [
            [e2e["true_negative"], e2e["false_positive"]],
            [e2e["false_negative"], e2e["true_positive"]],
        ],
    }

    bundle = {
        "version": 2,
        "stage1": stage1,
        "stage2": stage2,
        "features": features,
        "threshold": threshold,
        "labels": labels,
        "metrics": report,
        "trained_at": report["generated_at"],
        "training_rows": report["rows"],
    }
    joblib.dump(bundle, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    LABELS_PATH.write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")
    REPORT_PATH.write_text(render_markdown(report), encoding="utf-8")

    print(f"\nSaved model   : {MODEL_PATH}")
    print(f"Saved metrics : {METRICS_PATH}")
    print(f"Saved report  : {REPORT_PATH}")


def render_markdown(report: dict[str, Any]) -> str:
    s1, s2 = report["stage1"], report["stage2"]
    e2e = report["end_to_end"]

    def row(name: str) -> str:
        m = s1[name]
        return (
            f"| {name} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} "
            f"| {m['f1']:.4f} | {m['pr_auc']:.4f} | {m['false_positive_rate']:.4f} |"
        )

    per_class = s2["test"]["per_class"]
    class_rows = "\n".join(
        f"| {name} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['support']:,} |"
        for name, m in per_class.items()
    )
    cv = report.get("stage1_cv")

    return f"""# SentinelAI · Model report

Generated: {report['generated_at']}

## Data
- Train: {report['rows']['train']:,} rows
- Validation: {report['rows']['validation']:,} rows
- Test: {report['rows']['test']:,} rows
- Features: {report['features']}

## Stage 1 · binary gate
Threshold tuned on validation: **{s1['validation']['threshold']:.3f}**

| Split | Accuracy | Precision | Recall | F1 | PR-AUC | FPR |
|---|---|---|---|---|---|---|
{row('train')}
{row('validation')}
{row('test')}

Train − validation F1 gap: **{s1['generalisation_gap_f1']:+.6f}**
{f"- 3-fold CV F1: **{cv['mean_f1']:.5f} ± {cv['std_f1']:.5f}** ({cv['folds']} folds, {cv['sample_rows']:,} rows)" if cv else ""}

Confusion matrix (test, rows = truth):
```
            pred benign   pred attack
benign      {e2e['true_negative']:>11,}   {e2e['false_positive']:>11,}
attack      {e2e['false_negative']:>11,}   {e2e['true_positive']:>11,}
```

## Stage 2 · attack typing (attack rows only)

| Split | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| train | {s2['train']['accuracy']:.5f} | {s2['train']['macro_f1']:.4f} | {s2['train']['weighted_f1']:.5f} |
| validation | {s2['validation']['accuracy']:.5f} | {s2['validation']['macro_f1']:.4f} | {s2['validation']['weighted_f1']:.5f} |
| test | {s2['test']['accuracy']:.5f} | {s2['test']['macro_f1']:.4f} | {s2['test']['weighted_f1']:.5f} |

Train − validation macro F1 gap: **{s2['generalisation_gap_macro_f1']:+.6f}**

### Per-class (test)
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
{class_rows}

## Notes
CICIDS-2017 contains many near-duplicate flows. The random split is
deduplicated on exact feature values before splitting, but near-duplicates can
still inflate scores. Treat the numbers above as an upper bound and pair them
with analyst review in production.
"""


if __name__ == "__main__":
    main()
