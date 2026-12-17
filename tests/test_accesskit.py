import pandas as pd
import pytest

from accesskit_health import (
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


def test_report_charts_written(community, tmp_path):
    pytest.importorskip("matplotlib")
    from accesskit_health.models import calibration_table
    from accesskit_health.viz import make_report_charts

    shortage = shortage_score(community["areas"], community["residents"])
    gaps = {by: care_gap_rates(community["residents"], by)
            for by in ("insurance", "sex")}
    X, y = build_feature_matrix(community)
    result = train_baseline(X, y, model_type="logistic")
    calibration = calibration_table(result["y_test"], result["y_prob"])
    charts = make_report_charts(community["residents"], shortage, gaps,
                                calibration, tmp_path)
    assert set(charts) == {"travel_distribution", "shortage_by_area",
                           "care_gaps", "calibration"}
    for path in charts.values():
        assert path.exists() and path.stat().st_size > 1000


def test_sample_counties_bundled():
    from accesskit_health import load_sample_counties

    df = load_sample_counties()
    assert len(df) == 58  # California counties
    assert {"county_fips", "county", "access2_pct", "lacktrpt_pct",
            "latitude", "longitude"} <= set(df.columns)
    assert df["county_fips"].str.len().eq(5).all()


def test_public_data_validation_and_acs_key(monkeypatch):
    from accesskit_health import fetch_acs, fetch_hrsa_hpsa, fetch_places

    with pytest.raises(ValueError, match="unknown state"):
        fetch_places("XX")
    with pytest.raises(ValueError, match="unknown state"):
        fetch_hrsa_hpsa("XX")
    monkeypatch.delenv("CENSUS_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="free API key"):
        fetch_acs("CA")


def test_app_importable_when_streamlit_present():
    pytest.importorskip("streamlit")
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "accesskit_app", Path(__file__).parent.parent / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # must not run the UI on import
    assert hasattr(module, "main")


def _fake_national(monkeypatch):
    """Small multi-state county table without network."""
    import numpy as np

    import accesskit_health.public_data as pdmod

    rng = np.random.default_rng(3)
    rows = []
    for state, fips in [("CA", "06"), ("TX", "48"), ("MS", "28")]:
        for i in range(12):
            rows.append({
                "county_fips": f"{fips}{i:03d}", "county": f"{state}County{i}",
                "state": state, "population": int(rng.integers(5_000, 900_000)),
                "population_18plus": 10_000,
                "latitude": 32 + rng.random() * 8,
                "longitude": -120 + rng.random() * 25,
                "access2_pct": rng.uniform(4, 28),
                "lacktrpt_pct": rng.uniform(2, 18),
                "foodinsecu_pct": rng.uniform(5, 25),
                "ghlth_pct": rng.uniform(10, 32),
                "checkup_pct": rng.uniform(55, 85),
            })
    places = pd.DataFrame(rows)
    hpsa = places[["county_fips", "county"]].copy()
    hpsa["n_hpsa_designations"] = rng.integers(0, 6, len(hpsa))
    hpsa["max_hpsa_score"] = rng.uniform(0, 25, len(hpsa))
    hpsa["mean_hpsa_score"] = hpsa["max_hpsa_score"] / 2
    hpsa["hpsa_designation_population"] = 1000
    monkeypatch.setattr(pdmod, "fetch_places",
                        lambda *a, **k: places.copy())
    monkeypatch.setattr(pdmod, "fetch_hrsa_hpsa",
                        lambda *a, **k: hpsa.copy())
    return places


def test_national_table_and_state_summary(monkeypatch):
    from accesskit_health import national_access_table, state_summary

    _fake_national(monkeypatch)
    df = national_access_table()
    assert len(df) == 36
    assert df["access_burden_score"].between(0, 100).all()
    assert df["access_burden_score"].is_monotonic_decreasing
    assert df["national_rank"].tolist() == list(range(1, 37))
    assert df.groupby("state")["state_rank"].max().eq(12).all()
    states = state_summary(df)
    assert set(states["state"]) == {"CA", "TX", "MS"}
    assert states["burden_pop_weighted"].is_monotonic_decreasing
    assert (states["n_counties"] == 12).all()


def test_national_maps_written(monkeypatch, tmp_path):
    pytest.importorskip("matplotlib")
    from accesskit_health import national_access_table, state_summary
    from accesskit_health.maps import (plot_measure_small_multiples,
                                plot_national_map,
                                plot_state_tile_cartogram)

    _fake_national(monkeypatch)
    df = national_access_table()
    for fn, name in [(lambda: plot_national_map(df, tmp_path / "m.png"), "m"),
                     (lambda: plot_state_tile_cartogram(
                         state_summary(df), tmp_path / "t.png"), "t"),
                     (lambda: plot_measure_small_multiples(
                         df, tmp_path / "s.png"), "s")]:
        path = fn()
        assert path.exists() and path.stat().st_size > 10_000, name


def test_plotly_choropleth_html(monkeypatch, tmp_path):
    pytest.importorskip("plotly")
    from accesskit_health import national_access_table
    from accesskit_health.maps import write_plotly_choropleth

    _fake_national(monkeypatch)
    out = write_plotly_choropleth(national_access_table(),
                                  tmp_path / "map.html")
    text = out.read_text()
    assert "choropleth" in text and "geojson-counties-fips" in text


def test_cli_national_report(monkeypatch, tmp_path):
    from accesskit_health.cli import main

    _fake_national(monkeypatch)
    assert main(["national", "--out", str(tmp_path / "nat")]) == 0
    for name in ["report.md", "summary.json",
                 "county_access_national.csv", "state_summary.csv",
                 "national_access_map.png", "state_tile_cartogram.png"]:
        assert (tmp_path / "nat" / name).exists(), name
    assert main(["county", "--state", "all",
                 "--out", str(tmp_path / "nat2")]) == 0
