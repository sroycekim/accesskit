"""accesskit_health: open-source healthcare-access analytics toolkit (PyPI: accesskit-health).

Synthetic community data, provider ratios, travel-time burden,
shortage-area scoring, care-gap rates, calibrated missed-care risk
models, subgroup fairness evaluation — plus one-command loaders for
real public data (CDC PLACES, HRSA shortage areas, Census ACS).
For public benefit; bundled sample data are public or synthetic.
"""

from .allocation import allocate_resources, exhaustive_optimal_allocation
from .fairness import subgroup_metrics
from .forecast import (backtest_trajectories, explain_county_drivers,
                       explain_predictive_model, project_county_trajectories,
                       recommend_county_actions)
from .io import load_community_csv
from .metrics import (build_feature_matrix, care_gap_rates, provider_ratios,
                      shortage_score, travel_burden)
from .models import calibration_table, evaluate, expected_calibration_error, train_baseline
from .public_data import (county_access_table, fetch_acs,
                          fetch_all_public_data, fetch_chrr, fetch_hrsa_hpsa,
                          fetch_hrsa_multidiscipline, fetch_places,
                          fetch_places_panel, load_sample_counties,
                          national_access_table, select_top_k, state_summary)
from .spatial import compare_border_effect, haversine_distance_km, two_step_fca
from .synthetic import CommunityConfig, generate_community
from .uncertainty import (empirical_bayes_shrink, estimate_se_from_ci,
                          monte_carlo_rank_stability, top_k_stability_metrics)
from .validation import (benjamini_hochberg, cross_validate_eb_composite,
                         evaluate_external_capture, leave_one_state_out_splits,
                         spatial_block_cv_splits, subgroup_capture_equity)

__version__ = "0.5.3"

__all__ = [
    "CommunityConfig", "allocate_resources", "backtest_trajectories",
    "benjamini_hochberg", "build_feature_matrix", "calibration_table",
    "care_gap_rates", "compare_border_effect", "county_access_table",
    "cross_validate_eb_composite", "empirical_bayes_shrink",
    "estimate_se_from_ci", "evaluate", "evaluate_external_capture",
    "exhaustive_optimal_allocation", "expected_calibration_error",
    "explain_county_drivers", "explain_predictive_model", "fetch_acs",
    "fetch_all_public_data", "fetch_chrr", "fetch_hrsa_hpsa",
    "fetch_hrsa_multidiscipline", "fetch_places", "fetch_places_panel",
    "generate_community",
    "haversine_distance_km", "leave_one_state_out_splits",
    "load_community_csv", "load_sample_counties", "monte_carlo_rank_stability",
    "national_access_table", "project_county_trajectories", "provider_ratios",
    "recommend_county_actions", "select_top_k",
    "spatial_block_cv_splits", "state_summary", "shortage_score",
    "subgroup_capture_equity", "subgroup_metrics", "top_k_stability_metrics",
    "train_baseline", "travel_burden", "two_step_fca",
]
