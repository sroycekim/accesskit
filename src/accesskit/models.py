"""Baseline models and evaluation for missed-care risk prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def train_baseline(X: pd.DataFrame, y: pd.Series, model_type: str = "logistic",
                   test_size: float = 0.25, seed: int = 42) -> dict:
    """Train a baseline classifier with a stratified hold-out split.

    Returns dict with fitted ``model``, hold-out data, predicted
    probabilities, and ``metrics``.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y)
    if model_type == "logistic":
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=1000, class_weight="balanced"))
    elif model_type == "gradient_boosting":
        model = HistGradientBoostingClassifier(random_state=seed)
    else:
        raise ValueError(f"unknown model_type: {model_type!r}")
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {"model": model, "X_test": X_test, "y_test": y_test,
            "y_prob": y_prob, "metrics": evaluate(y_test, y_prob)}


def evaluate(y_true, y_prob: np.ndarray) -> dict[str, float]:
    """Discrimination, calibration, and outreach-triage metrics."""
    y_true = np.asarray(y_true)
    k = max(int(0.10 * len(y_true)), 1)
    top = np.argsort(y_prob)[::-1][:k]
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "average_precision": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "prevalence": float(y_true.mean()),
        "precision_at_top_decile": float(y_true[top].mean()),
        "recall_at_top_decile": float(y_true[top].sum() / max(y_true.sum(), 1)),
    }


def calibration_table(y_true, y_prob: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Observed event rate vs. mean predicted risk, by risk decile."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": y_prob})
    df["bin"] = pd.qcut(df["p"], n_bins, duplicates="drop")
    return df.groupby("bin", observed=True).agg(
        n=("y", "size"), mean_predicted=("p", "mean"),
        observed_rate=("y", "mean")).reset_index(drop=True)
