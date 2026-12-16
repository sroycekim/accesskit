"""Subgroup (fairness) evaluation utilities.

Access interventions allocate outreach and resources; checking that
a risk model performs consistently across demographic, geographic,
and insurance subgroups is part of responsible public-health use.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def subgroup_metrics(groups, y_true, y_prob: np.ndarray) -> pd.DataFrame:
    """Per-subgroup prevalence, discrimination, and calibration gap."""
    df = pd.DataFrame({"group": np.asarray(groups), "y": np.asarray(y_true), "p": y_prob})
    rows = []
    for name, sub in df.groupby("group"):
        rows.append({
            "group": name, "n": len(sub),
            "prevalence": sub["y"].mean(),
            "mean_predicted": sub["p"].mean(),
            "calibration_gap": sub["p"].mean() - sub["y"].mean(),
            "roc_auc": roc_auc_score(sub["y"], sub["p"]) if sub["y"].nunique() == 2 else np.nan,
        })
    return pd.DataFrame(rows).set_index("group")
