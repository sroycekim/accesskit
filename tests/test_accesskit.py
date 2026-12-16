import pandas as pd
import pytest

from accesskit import (
    CommunityConfig,
    build_feature_matrix,
    calibration_table,
    care_gap_rates,
    generate_community,
    load_community_csv,
    provider_ratios,
    shortage_score,
    subgroup_metrics,
    train_baseline,
    travel_burden,
)


@pytest.fixture(scope="module")
def community():
    return generate_community(CommunityConfig(n_residents=2000, seed=7))


def test_synthetic_reproducible(community):
    again = generate_community(CommunityConfig(n_residents=2000, seed=7))
    pd.testing.assert_frame_equal(community["residents"], again["residents"])
    assert set(community["residents"]["preventive_care_uptake"].unique()) <= {0, 1}


def test_access_gradient_exists(community):
    """Uninsured and far-travel residents should show larger care gaps."""
    gaps = care_gap_rates(community["residents"], by="insurance")
    assert gaps.loc["uninsured", "care_gap_rate"] > gaps.loc["private", "care_gap_rate"]
    burden = travel_burden(community["residents"])
    assert 0 <= burden["share_over_30min"] <= 1
    assert burden["median_minutes"] > 0


def test_provider_ratios_and_shortage(community):
    ratios = provider_ratios(community["areas"], community["providers"])
    assert (ratios["providers_per_10k"] >= 0).all()
    shortage = shortage_score(community["areas"], community["residents"])
    assert shortage["shortage_score"].between(0, 100).all()
    assert shortage["shortage_score"].is_monotonic_decreasing


def test_feature_matrix(community):
    X, y = build_feature_matrix(community)
    assert len(X) == len(y) == 2000
    assert 0 < y.mean() < 1
    assert X.notna().all().all()


@pytest.mark.parametrize("model_type", ["logistic", "gradient_boosting"])
def test_models_beat_chance(community, model_type):
    X, y = build_feature_matrix(community)
    result = train_baseline(X, y, model_type=model_type)
    assert result["metrics"]["roc_auc"] > 0.62
    table = calibration_table(result["y_test"], result["y_prob"])
    assert table["n"].sum() == len(result["y_test"])


def test_subgroup_metrics(community):
    X, y = build_feature_matrix(community)
    result = train_baseline(X, y, model_type="logistic")
    residents = community["residents"].set_index("resident_id").loc[result["X_test"].index]
    table = subgroup_metrics(residents["insurance"], result["y_test"], result["y_prob"])
    assert table["n"].sum() == len(result["y_test"])


def test_csv_roundtrip_and_validation(community, tmp_path):
    r, a = tmp_path / "residents.csv", tmp_path / "areas.csv"
    community["residents"].to_csv(r, index=False)
    community["areas"].to_csv(a, index=False)
    loaded = load_community_csv(str(r), str(a))
    X, y = build_feature_matrix(loaded)
    assert len(X) == 2000

    bad = tmp_path / "bad.csv"
    pd.DataFrame({"resident_id": [1]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_community_csv(str(bad), str(a))
