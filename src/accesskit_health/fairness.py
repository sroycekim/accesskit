"""Subgroup (fairness) evaluation utilities.

Access interventions allocate outreach and resources; checking that
a risk model performs consistently across demographic, geographic,
and insurance subgroups is part of responsible public-health use.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from .models import expected_calibration_error


def subgroup_metrics(groups, y_true, y_prob: np.ndarray, *,
                     include_missing: bool = True,
                     small_sample_threshold: int = 30) -> pd.DataFrame:
    """Per-subgroup prevalence, discrimination, calibration gap, Brier, and ECE."""
    g = pd.Series(groups).reset_index(drop=True)
    if include_missing:
        g = g.astype("object").where(g.notna(), "(missing)")
    df = pd.DataFrame({
        "group": g,
        "y": np.asarray(y_true),
        "p": np.asarray(y_prob, dtype=float),
    })
    if not include_missing:
        df = df.dropna(subset=["group"])
    rows = []
    for name, sub in df.groupby("group", sort=True):
        rows.append({
            "group": name, "n": len(sub),
            "prevalence": sub["y"].mean(),
            "mean_predicted": sub["p"].mean(),
            "calibration_gap": sub["p"].mean() - sub["y"].mean(),
            "brier_score": brier_score_loss(sub["y"], sub["p"]),
            "ece": expected_calibration_error(sub["y"], sub["p"], n_bins=5),
            "roc_auc": roc_auc_score(sub["y"], sub["p"]) if sub["y"].nunique() == 2 else np.nan,
            "small_sample": bool(len(sub) < small_sample_threshold),
        })
    return pd.DataFrame(rows).set_index("group")
