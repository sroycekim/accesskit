"""accesskit: open-source healthcare-access analytics toolkit.

Synthetic community data, provider ratios, travel-time burden,
shortage-area scoring, care-gap rates, calibrated missed-care risk
models, and subgroup fairness evaluation — for public benefit.
All bundled data generation is synthetic; no real patient data.
"""

from .fairness import subgroup_metrics
from .io import load_community_csv
from .metrics import (build_feature_matrix, care_gap_rates, provider_ratios,
                      shortage_score, travel_burden)
from .models import calibration_table, evaluate, train_baseline
from .synthetic import CommunityConfig, generate_community

__version__ = "0.1.0"

__all__ = [
    "CommunityConfig", "build_feature_matrix", "calibration_table",
    "care_gap_rates", "evaluate", "generate_community", "load_community_csv",
    "provider_ratios", "shortage_score", "subgroup_metrics", "train_baseline",
    "travel_burden",
]
