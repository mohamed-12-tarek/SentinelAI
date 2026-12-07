"""Evaluate a trained SentinelAI bundle on the held-out test split.

Usage:
    python src/evaluate.py                # full report
    python src/evaluate.py --no-plots     # numbers only

Outputs reports/evaluation.json and two PNG figures in reports/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402

from inference import SentinelDetector, locate_model  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

INK = "#010812"
SURFACE = "#001845"
AQUA = "#00f5d4"
BLUE = "#00bbf9"
PAPER = "#f5f5f5"
MUTED = "#9db2c6"
RED = "#ff4d6d"


def near_duplicate_fingerprint(frame: pd.DataFrame, features: list[str]) -> pd.Series:
    """Coarse signature used to measure how much of the test set is repeated.

    Continuous features are rounded to whole units.  Exact duplicates were
    removed in preprocessing; this catches near repeats that still share a
    signature with a training row.
    """
    numeric = frame[features].apply(pd.to_numeric, errors="coerce")
    continuous = [c for c in features if numeric[c].dtype.kind == "f"]
    signature = numeric[continuous].round(0).fillna(-1)
    return pd.util.hash_pandas_object(signature, index=False)


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for spine in ax.spines.values():
        spine.set_color("#123059")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(PAPER)
    ax.grid(color="#ffffff", alpha=0.06, linewidth=0.6)


def save_confusion(matrix, names, title, path):
    fig, ax = plt.subplots(figsize=(8, 6.5), dpi=160)
    fig.patch.set_facecolor(INK)
    style_axes(ax)
    ax.grid(False)
    image = ax.imshow(matrix, cmap="BuGn", aspect="auto")
    ax.set_title(title, fontsize=13, pad=14)
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    threshold = matrix.max() / 2
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if matrix.shape[0] <= 4:
                text = f"{value:,}"
            else:
                text = f"{value:,}" if value else "·"
            ax.text(
                j, i, text, ha="center", va="center", fontsize=8,
                color=INK if value > threshold else MUTED,
            )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(colors=MUTED)
    fig.tight_layout()
    fig.savefig(path, facecolor=INK)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SentinelAI")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = locate_model(PROJECT_ROOT)
    if model_path is None:
        raise FileNotFoundError("No model bundle found. Run `python src/train.py` first.")

    detector = SentinelDetector.load(model_path)
    test = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")

    print("=" * 68)
    print("SENTINELAI · EVALUATION")
    print("=" * 68)
    print(f"model      : {model_path.name} (v{detector.version})")
    print(f"threshold  : {detector.threshold:.3f}")
    print(f"test rows  : {len(test):,}")

    predictions = detector.predict_frame(test)
    y_true = test["Bin Label"].astype(int).to_numpy()
    y_pred = (predictions["status"] == "ATTACK").astype(int).to_numpy()

    binary = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp = int(binary[0, 0]), int(binary[0, 1])
    fn, tp = int(binary[1, 0]), int(binary[1, 1])
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0

    print("\nStage 1 · binary gate")
    print(f"  accuracy  {(tp + tn) / len(y_true):.6f}")
    print(f"  precision {tp / (tp + fp) if (tp + fp) else 0:.6f}")
    print(f"  recall    {tp / (tp + fn) if (tp + fn) else 0:.6f}")
    print(f"  f1        {f1:.6f}")
    print(f"  FPR       {fp / (fp + tn) if (fp + tn) else 0:.6f}")

    # Near-duplicate free slice: rows whose coarse signature never appears in train.
    fp_train = set(near_duplicate_fingerprint(train, detector.features))
    fp_test = near_duplicate_fingerprint(test, detector.features)
    unseen = ~fp_test.isin(fp_train)
    unseen_y = y_true[unseen.to_numpy()]
    unseen_pred = y_pred[unseen.to_numpy()]
    u_cm = confusion_matrix(unseen_y, unseen_pred, labels=[0, 1])
    u_tn, u_fp = int(u_cm[0, 0]), int(u_cm[0, 1])
    u_fn, u_tp = int(u_cm[1, 0]), int(u_cm[1, 1])
    u_f1 = 2 * u_tp / (2 * u_tp + u_fp + u_fn) if (2 * u_tp + u_fp + u_fn) else 0.0

    print("\nNear-duplicate-free test slice")
    print(f"  rows      {int(unseen.sum()):,} ({unseen.mean() * 100:.1f}% of test)")
    print(f"  accuracy  {(u_tp + u_tn) / max(1, len(unseen_y)):.6f}")
    print(f"  recall    {u_tp / (u_tp + u_fn) if (u_tp + u_fn) else 0:.6f}")
    print(f"  f1        {u_f1:.6f}")

    attacks = test["Bin Label"].astype(int).to_numpy() == 1
    labels_present = sorted(int(c) for c in test.loc[attacks, "Attack Type"].unique())
    names = [detector.labels.get(c, f"Class {c}") for c in labels_present]
    report = classification_report(
        test.loc[attacks, "Attack Type"].astype(int),
        predictions.loc[attacks, "attack_type"].map(
            {v: k for k, v in detector.labels.items()}
        ).fillna(-1).astype(int),
        labels=labels_present,
        target_names=names,
        zero_division=0,
    )
    print("\nStage 2 · attack typing (true attack rows)")
    print(report)

    matrix = confusion_matrix(
        test.loc[attacks, "Attack Type"].astype(int),
        predictions.loc[attacks, "attack_type"].map(
            {v: k for k, v in detector.labels.items()}
        ).fillna(-1).astype(int),
        labels=labels_present,
    )

    if not args.no_plots:
        save_confusion(
            np.array([[tn, fp], [fn, tp]]),
            ["Benign", "Attack"],
            "Stage 1 · binary gate (test)",
            REPORTS_DIR / "confusion_stage1.png",
        )
        save_confusion(
            matrix,
            names,
            "Stage 2 · attack families (test)",
            REPORTS_DIR / "confusion_stage2.png",
        )
        print(f"\nFigures written to {REPORTS_DIR}")

    payload = {
        "model": model_path.name,
        "version": detector.version,
        "threshold": detector.threshold,
        "test_rows": int(len(test)),
        "stage1": {
            "true_negative": tn, "false_positive": fp,
            "false_negative": fn, "true_positive": tp,
            "accuracy": (tp + tn) / len(y_true),
            "precision": tp / (tp + fp) if (tp + fp) else 0.0,
            "recall": tp / (tp + fn) if (tp + fn) else 0.0,
            "f1": f1,
        },
        "near_duplicate_free_slice": {
            "rows": int(unseen.sum()),
            "accuracy": (u_tp + u_tn) / max(1, len(unseen_y)),
            "recall": u_tp / (u_tp + u_fn) if (u_tp + u_fn) else 0.0,
            "f1": u_f1,
        },
        "stage2": {
            "accuracy": float((predictions.loc[attacks, "attack_type"].notna()).mean()),
            "confusion_matrix": matrix.tolist(),
            "labels": names,
        },
    }
    (REPORTS_DIR / "evaluation.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(f"JSON written to {REPORTS_DIR / 'evaluation.json'}")


if __name__ == "__main__":
    main()
