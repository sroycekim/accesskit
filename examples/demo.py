"""End-to-end demo: synthetic community -> access metrics -> models.

Run:  python examples/demo.py
"""

from accesskit_health import (
    CommunityConfig,
    build_feature_matrix,
    calibration_table,
    care_gap_rates,
    generate_community,
    shortage_score,
    subgroup_metrics,
    train_baseline,
    travel_burden,
)


def main() -> None:
    community = generate_community(CommunityConfig(n_residents=8000, seed=42))
    residents = community["residents"]
    print(f"Synthetic residents: {len(residents):,}, areas: {len(community['areas'])}")
    print(f"Preventive-care uptake: {residents['preventive_care_uptake'].mean():.1%}")
    burden = travel_burden(residents)
    print(f"Median travel: {burden['median_minutes']:.0f} min; "
          f"{burden['share_over_30min']:.1%} travel over 30 min")

    print("\nHighest-shortage areas:")
    print(shortage_score(community["areas"], residents).head(5)[
        ["area_id", "population", "providers_per_10k", "shortage_score", "shortage_band"]
    ].to_string(index=False))

    print("\nCare gaps by insurance:")
    print(care_gap_rates(residents, by="insurance").to_string())

    X, y = build_feature_matrix(community)
    for model_type in ("logistic", "gradient_boosting"):
        m = train_baseline(X, y, model_type=model_type)["metrics"]
        print(f"\n{model_type}: ROC-AUC {m['roc_auc']:.3f}, "
              f"avg precision {m['average_precision']:.3f}, Brier {m['brier_score']:.3f}, "
              f"precision@top-decile {m['precision_at_top_decile']:.3f}")

    result = train_baseline(X, y, model_type="gradient_boosting")
    print("\nCalibration by risk decile:")
    print(calibration_table(result["y_test"], result["y_prob"]).round(3).to_string(index=False))
    test_residents = residents.set_index("resident_id").loc[result["X_test"].index]
    print("\nSubgroup performance by insurance:")
    print(subgroup_metrics(test_residents["insurance"],
                           result["y_test"], result["y_prob"]).round(3).to_string())


if __name__ == "__main__":
    main()
