"""Strict zero-leakage data loading and blind holdout vault."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from mle import RAW_CATEGORICAL_COLS, RAW_NUMERIC_COLS, TARGET_COL


class HoldoutVault:
    """Locks y_test behind an explicit vault so no training/tuning step can leak test labels.

    While `locked=True` (the default throughout EDA, preprocessing, drift estimation,
    hyperparameter search, OOF error analysis, and threshold calibration), any attempt
    to evaluate against `y_test` raises a `RuntimeError`.
    """

    def __init__(self, y_test: pd.Series | np.ndarray) -> None:
        arr = np.asarray(y_test, dtype=int).copy()
        if not set(np.unique(arr)).issubset({0, 1}):
            raise ValueError("Holdout target must be binary {0, 1}.")
        self.__y_test = arr
        self._locked: bool = True
        self.access_log: list[dict[str, Any]] = []

    @property
    def is_locked(self) -> bool:
        return self._locked

    @property
    def n_samples(self) -> int:
        return int(len(self.__y_test))

    def lock(self) -> None:
        self._locked = True

    def unlock_for_final_reporting(self) -> None:
        self._locked = False

    def evaluate_final(
        self,
        y_prob: np.ndarray,
        threshold: float = 0.5,
        tag: str = "unnamed_model",
    ) -> dict[str, Any]:
        """Compute holdout evaluation metrics ONLY after final unlocking."""
        if self._locked:
            raise RuntimeError(
                f"DATA LEAKAGE BLOCKED: Attempted to evaluate '{tag}' while HoldoutVault is LOCKED!"
            )
        probs = np.asarray(y_prob, dtype=float)
        if len(probs) != len(self.__y_test):
            raise ValueError(f"Expected {len(self.__y_test)} predictions, got {len(probs)}.")

        preds = (probs >= float(threshold)).astype(int)
        tn, fp, fn, tp = confusion_matrix(self.__y_test, preds, labels=[0, 1]).ravel()

        result = {
            "model": tag,
            "threshold": float(threshold),
            "roc_auc": float(roc_auc_score(self.__y_test, probs)),
            "pr_auc": float(average_precision_score(self.__y_test, probs)),
            "f1": float(f1_score(self.__y_test, preds, zero_division=0)),
            "precision": float(precision_score(self.__y_test, preds, zero_division=0)),
            "recall": float(recall_score(self.__y_test, preds, zero_division=0)),
            "f1_at_05": float(f1_score(self.__y_test, (probs >= 0.5).astype(int), zero_division=0)),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
            "pos_rate_pred": float(preds.mean()),
            "pos_rate_true": float(self.__y_test.mean()),
        }
        self.access_log.append({"tag": tag, "threshold": float(threshold), "f1": result["f1"]})
        return result

    def get_pr_curve(self, y_prob: np.ndarray, tag: str = "pr_curve") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (precision, recall, thresholds) on holdout ONLY when unlocked."""
        if self._locked:
            raise RuntimeError(
                f"DATA LEAKAGE BLOCKED: Attempted PR curve access '{tag}' while HoldoutVault is LOCKED!"
            )
        probs = np.asarray(y_prob, dtype=float)
        self.access_log.append({"tag": f"pr_curve:{tag}"})
        return precision_recall_curve(self.__y_test, probs)


@dataclass
class DatasetBundle:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    vault: HoldoutVault


def load_datasets(dataset_dir: str | Path = "dataset") -> DatasetBundle:
    """Load train.csv and test.csv, immediately isolating y_test inside HoldoutVault."""
    base = Path(dataset_dir)
    train_df = pd.read_csv(base / "train.csv")
    test_df = pd.read_csv(base / "test.csv")

    expected_cols = set(RAW_NUMERIC_COLS + RAW_CATEGORICAL_COLS + [TARGET_COL])
    if set(train_df.columns) != expected_cols:
        raise ValueError(f"Unexpected train columns: {train_df.columns.tolist()}")
    if set(test_df.columns) != expected_cols:
        raise ValueError(f"Unexpected test columns: {test_df.columns.tolist()}")

    feature_cols = RAW_NUMERIC_COLS + RAW_CATEGORICAL_COLS
    X_train = train_df[feature_cols].copy()
    y_train = train_df[TARGET_COL].astype(int).copy()
    X_test = test_df[feature_cols].copy()
    vault = HoldoutVault(test_df[TARGET_COL])

    return DatasetBundle(X_train=X_train, y_train=y_train, X_test=X_test, vault=vault)
