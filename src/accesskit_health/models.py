"""Baseline models and evaluation for missed-care risk prediction."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_VALID_CALIBRATION = {"none", "sigmoid", "isotonic"}


def expected_calibration_error(y_true, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Weighted average absolute gap between bin confidence and observed rate."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    if len(y) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for idx in range(n_bins):
        if idx == n_bins - 1:
            mask = (p >= edges[idx]) & (p <= edges[idx + 1])
        else:
            mask = (p >= edges[idx]) & (p < edges[idx + 1])
        if mask.any():
            ece += (mask.sum() / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def calibration_slope_intercept(y_true, y_prob: np.ndarray) -> dict[str, float]:
    """Logistic calibration intercept and slope on logit(predicted probabilities)."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    if len(np.unique(y)) < 2:
        return {"intercept": float("nan"), "slope": float("nan")}
    logits = np.log(p / (1.0 - p)).reshape(-1, 1)
    lr_kwargs: dict[str, object] = {"max_iter": 1000}
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        lr_kwargs["alpha"] = 1e-6
    else:
        lr_kwargs["C"] = 1e6
    lr = LogisticRegression(**lr_kwargs)
    lr.fit(logits, y)
    return {
        "intercept": float(lr.intercept_[0]),
        "slope": float(lr.coef_[0][0]),
    }


def train_baseline(X: pd.DataFrame, y: pd.Series, model_type: str = "logistic",
                   test_size: float = 0.25, seed: int = 42, *,
                   class_weight: str | dict | None = None,
                   calibrate: str = "none") -> dict:
    """Train a baseline classifier with a stratified hold-out split.

    ``class_weight`` defaults to ``None`` so predicted risks reflect the
    training base rate rather than an artificial 50/50 reweighting. When
    ``calibrate`` is ``"sigmoid"`` or ``"isotonic"``, post-hoc calibration
    is fitted strictly inside the training split via ``CalibratedClassifierCV``.
    Returns dict with fitted ``model``, hold-out data, predicted
    probabilities, and ``metrics``.
    """
    if calibrate not in _VALID_CALIBRATION:
        raise ValueError(f"unknown calibrate method: {calibrate!r}")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y)
    if model_type == "logistic":
        base = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight=class_weight),
        )
    elif model_type == "gradient_boosting":
        base = HistGradientBoostingClassifier(random_state=seed)
    else:
        raise ValueError(f"unknown model_type: {model_type!r}")
    if calibrate != "none":
        model = CalibratedClassifierCV(base, method=calibrate, cv=3)
    else:
        model = base
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {"model": model, "X_test": X_test, "y_test": y_test,
            "y_prob": y_prob, "metrics": evaluate(y_test, y_prob)}


def evaluate(y_true, y_prob: np.ndarray) -> dict[str, float]:
    """Discrimination, calibration, and outreach-triage metrics."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    k = max(int(0.10 * len(y_true)), 1)
    top = np.argsort(y_prob)[::-1][:k]
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "average_precision": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob),
        "prevalence": float(y_true.mean()),
        "mean_predicted": float(y_prob.mean()),
        "precision_at_top_decile": float(y_true[top].mean()),
        "recall_at_top_decile": float(y_true[top].sum() / max(y_true.sum(), 1)),
    }


def calibration_table(y_true, y_prob: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Diagnostic only: observed event rate vs. mean predicted risk by quantile bin."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": y_prob})
    df["bin"] = pd.qcut(df["p"], n_bins, duplicates="drop")
    return df.groupby("bin", observed=True).agg(
        n=("y", "size"), mean_predicted=("p", "mean"),
        observed_rate=("y", "mean")).reset_index(drop=True)
