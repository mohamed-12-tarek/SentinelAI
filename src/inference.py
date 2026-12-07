"""Shared inference utilities for SentinelAI.

The training script, the evaluation script and the Streamlit app all use this
module so that preprocessing, thresholding and label decoding never diverge.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

MODEL_FILENAME = "SentinelAi_model.joblib"

# Human-readable names for the encoded "Attack Type" column produced by
# src/preprocessing.py.  The integer codes are stable because they come from a
# LabelEncoder fitted on the sorted class names.
ATTACK_LABELS: dict[int, str] = {
    0: "Benign",
    1: "Botnet",
    2: "DDoS",
    3: "DoS GoldenEye",
    4: "DoS Hulk",
    5: "DoS Slowhttptest",
    6: "DoS Slowloris",
    7: "FTP-Patator",
    8: "Infiltration / Heartbleed",
    9: "PortScan",
    10: "SSH-Patator",
    11: "Web Attack",
}

TARGET_COLUMNS = ("Label", "Attack Type", "Bin Label")


def candidate_model_paths(root: Path) -> list[Path]:
    """Every location the app has historically looked in, most specific first."""
    return [root / "models" / MODEL_FILENAME, root / MODEL_FILENAME]


def locate_model(root: Path) -> Path | None:
    for path in candidate_model_paths(root):
        if path.exists():
            return path
    return None


class SentinelDetector:
    """Two-stage detector: binary gate (Stage 1) then attack typing (Stage 2)."""

    def __init__(self, bundle: dict[str, Any]):
        self.bundle = bundle
        self.stage1 = bundle["stage1"]
        self.stage2 = bundle["stage2"]
        self.features: list[str] = list(bundle["features"])
        self.threshold: float = float(bundle.get("threshold", 0.5))
        raw_labels = bundle.get("labels") or ATTACK_LABELS
        self.labels = {int(k): v for k, v in raw_labels.items()}
        self.metrics = bundle.get("metrics", {})
        self.version = bundle.get("version", 1)

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, path: str | Path) -> "SentinelDetector":
        bundle = joblib.load(path)
        required = {"stage1", "stage2", "features"}
        missing = required.difference(bundle)
        if missing:
            raise KeyError(
                f"Model bundle is missing keys: {sorted(missing)}. "
                "Retrain with `python src/train.py`."
            )
        return cls(bundle)

    # ------------------------------------------------------------- validation
    def missing_features(self, columns) -> list[str]:
        present = {str(c).strip() for c in columns}
        return [f for f in self.features if f not in present]

    def require_features(self, frame: pd.DataFrame) -> None:
        missing = self.missing_features(frame.columns)
        if missing:
            preview = ", ".join(missing[:8])
            suffix = "" if len(missing) <= 8 else f" (+{len(missing) - 8} more)"
            raise ValueError(
                "The uploaded CSV is missing model features: "
                f"{preview}{suffix}. Use the same flow columns as the training data."
            )

    # ------------------------------------------------------------- prediction
    def predict_frame(
        self,
        frame: pd.DataFrame,
        threshold: float | None = None,
    ) -> pd.DataFrame:
        """Return status / attack type / confidence for every row.

        ``threshold`` is the Stage-1 attack probability above which a flow is
        reported as an attack.  The tuned value from training is the default.
        """
        self.require_features(frame)
        cut = self.threshold if threshold is None else float(threshold)

        X = frame.loc[:, self.features].apply(pd.to_numeric, errors="coerce")
        X = X.replace([np.inf, -np.inf], np.nan)
        attack_proba = self.stage1.predict_proba(X)[:, 1]
        is_attack = attack_proba >= cut

        result = pd.DataFrame(index=frame.index)
        result["status"] = np.where(is_attack, "ATTACK", "BENIGN")
        result["attack_probability"] = attack_proba
        result["attack_type"] = None
        result["confidence"] = np.where(
            is_attack, attack_proba, 1.0 - attack_proba
        )
        result["confidence_band"] = np.select(
            [result["confidence"] >= 0.9, result["confidence"] >= 0.65],
            ["High", "Medium"],
            default="Low",
        )

        if is_attack.any():
            attack_X = X.loc[is_attack]
            codes = self.stage2.predict(attack_X)
            result.loc[is_attack, "attack_type"] = [
                self.labels.get(int(code), f"Class {int(code)}") for code in codes
            ]
        return result

    # --------------------------------------------------------------- metadata
    def describe(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "features": len(self.features),
            "threshold": round(self.threshold, 4),
            "attack_classes": len(self.labels) - 1,
            "trained_at": self.bundle.get("trained_at"),
            "metrics": self.metrics,
        }
