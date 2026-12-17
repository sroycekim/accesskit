"""accesskit: open-source healthcare-access analytics toolkit.

Synthetic community data, provider ratios, travel-time burden,
shortage-area scoring, care-gap rates, calibrated missed-care risk
models, subgroup fairness evaluation — plus one-command loaders for
real public data (CDC PLACES, HRSA shortage areas, Census ACS).
For public benefit; bundled sample data are public or synthetic.
"""

from .fairness import subgroup_metrics
from .io import load_community_csv
from .metrics import (build_feature_matrix, care_gap_rates, provider_ratios,
                      shortage_score, travel_burden)
from .models import calibration_table, evaluate, expected_calibration_error, train_baseline
from .public_data import (county_access_table, fetch_acs, fetch_hrsa_hpsa,
                          fetch_places, load_sample_counties,
                          national_access_table, select_top_k, state_summary)
from .synthetic import CommunityConfig, generate_community
from .uncertainty import (empirical_bayes_shrink, estimate_se_from_ci,
                          monte_carlo_rank_stability, top_k_stability_metrics)

__version__ = "0.3.0"

__all__ = [
    "CommunityConfig", "build_feature_matrix", "calibration_table",
    "care_gap_rates", "county_access_table", "empirical_bayes_shrink",
    "estimate_se_from_ci", "evaluate", "expected_calibration_error", "fetch_acs",
    "fetch_hrsa_hpsa", "fetch_places", "generate_community",
    "load_community_csv", "load_sample_counties", "monte_carlo_rank_stability",
    "national_access_table", "provider_ratios", "select_top_k",
    "state_summary", "shortage_score", "subgroup_metrics",
    "top_k_stability_metrics", "train_baseline", "travel_burden",
]
