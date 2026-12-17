"""Targeted unit tests covering error branches, mocked network loaders, and edge cases."""

from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import pytest


def test_public_data_mocked_http_and_validation_branches(monkeypatch, tmp_path):
    import accesskit_health.public_data as pdmod
    from accesskit_health import (
        county_access_table,
        fetch_acs,
        fetch_hrsa_hpsa,
        fetch_places,
        select_top_k,
        state_summary,
    )

    # 1. Mock _get_json and urlopen for fetch_places (cache miss, year param, cache hit, empty error)
    places_rows = [
        {
            "locationid": "06001", "locationname": "Alameda", "stateabbr": "CA",
            "totalpopulation": "1600000", "totalpop18plus": "1200000",
            "measureid": "ACCESS2", "data_value": "8.5", "year": "2023",
            "geolocation": {"coordinates": [-122.1, 37.7]},
        },
        {
            "locationid": "US", "locationname": "United States", "stateabbr": "US",
            "totalpopulation": "330000000", "totalpop18plus": "250000000",
            "measureid": "ACCESS2", "data_value": "10.0", "year": "2023",
            "geolocation": None,
        },
    ]

    def fake_urlopen(req, timeout=60):
        url = req.full_url
        if "swc5-untb" in url:
            body = json.dumps(places_rows).encode("utf-8")
        elif "BCD_HPSA_FCT_DET_PC" in url:
            csv_text = (
                "HPSA ID,Designation Type,Primary State Abbreviation,HPSA Status,"
                "HPSA Score,HPSA Designation Population,HPSA Shortage,"
                "HPSA Estimated Underserved Population,Common County Name,"
                "State and County Federal Information Processing Standard Code\n"
                "H1,Geographic HPSA,CA,Designated,18,20000,2.5,15000,\"Alameda, CA\",06001\n"
            )
            body = csv_text.encode("utf-8")
        elif "api.census.gov" in url:
            acs_rows = [
                ["NAME", "B01003_001E", "B19301_001E", "B17001_002E", "B17001_001E",
                 "B25044_003E", "B25044_010E", "B25044_001E", "state", "county"],
                ["Alameda County, California", "1600000", "55000", "160000", "1600000",
                 "20000", "30000", "500000", "06", "001"],
            ]
            body = json.dumps(acs_rows).encode("utf-8")
        else:
            body = b"[]"

        class _Resp:
            def __init__(self, payload: bytes):
                self._buf = io.BytesIO(payload)
            def read(self, n=-1):
                return self._buf.read(n)
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        return _Resp(body)

    monkeypatch.setattr(pdmod.urllib.request, "urlopen", fake_urlopen)

    # fetch_places default national -> writes cache, then cache hit
    p_nat = fetch_places("all", measures=pdmod.DEFAULT_PLACES_MEASURES, cache_dir=tmp_path)
    assert len(p_nat) == 1
    assert (tmp_path / "places_national.csv").exists()
    p_cached = fetch_places("all", measures=pdmod.DEFAULT_PLACES_MEASURES, cache_dir=tmp_path)
    assert len(p_cached) == 1

    # fetch_places with year & state != ALL
    p_yr = fetch_places("CA", measures=["ACCESS2"], year="2023", cache_dir=tmp_path)
    assert p_yr["county_fips"].tolist() == ["06001"]

    # Empty response error (scoped so fetch_acs uses fake_urlopen cleanly)
    with monkeypatch.context() as m:
        m.setattr(pdmod, "_get_json", lambda *a, **k: [])
        with pytest.raises(RuntimeError, match="returned no rows"):
            fetch_places("CA", cache_dir=tmp_path, refresh=True)

    # fetch_hrsa_hpsa stream download + empty state
    h_ca = fetch_hrsa_hpsa("CA", cache_dir=tmp_path, refresh=True)
    assert len(h_ca) == 1
    h_wy = fetch_hrsa_hpsa("WY", cache_dir=tmp_path, detailed=True)
    assert h_wy.empty and "n_unique_hpsa_ids" in h_wy.columns

    # fetch_acs with explicit api_key
    acs = fetch_acs("CA", api_key="dummy-test-key")
    assert acs["county_fips"].tolist() == ["06001"]
    assert acs["poverty_rate_pct"].iloc[0] == 10.0

    # Validation errors on county_access_table and select_top_k
    sample = pd.DataFrame([
        {"county_fips": "06001", "county": "A", "state": "CA", "population": 10_000,
         "access2_pct": 10.0, "lacktrpt_pct": 8.0, "foodinsecu_pct": 12.0, "ghlth_pct": 14.0, "checkup_pct": 70.0},
        {"county_fips": "06003", "county": "B", "state": "CA", "population": 20_000,
         "access2_pct": 15.0, "lacktrpt_pct": 10.0, "foodinsecu_pct": 16.0, "ghlth_pct": 18.0, "checkup_pct": 68.0},
    ])
    monkeypatch.setattr(pdmod, "fetch_places", lambda *a, **k: sample.copy())
    monkeypatch.setattr(pdmod, "fetch_hrsa_hpsa", lambda *a, **k: pd.DataFrame([
        {"county_fips": "06001", "county": "A", "n_hpsa_designations": 1,
         "max_hpsa_score": 10.0, "mean_hpsa_score": 10.0, "hpsa_designation_population": 5000.0},
        {"county_fips": "06001", "county": "A", "n_hpsa_designations": 1,
         "max_hpsa_score": 10.0, "mean_hpsa_score": 10.0, "hpsa_designation_population": 5000.0},
    ]))
    with pytest.raises(ValueError, match="duplicate county_fips in HRSA"):
        county_access_table("CA", include_hrsa=True)

    for bad_kw in [
        {"scoring_mode": "bad"},
        {"missing_policy": "bad"},
        {"min_components": 0},
        {"tie_policy": "bad"},
        {"duplicate_fips": "bad"},
        {"hrsa_missing_policy": "bad"},
    ]:
        with pytest.raises(ValueError):
            county_access_table("CA", include_hrsa=False, **bad_kw)

    monkeypatch.setattr(pdmod, "fetch_places", lambda *a, **k: sample[["county_fips", "county", "state", "population"]].copy())
    with pytest.raises(ValueError, match="no access burden"):
        county_access_table("CA", include_hrsa=False)

    monkeypatch.setattr(pdmod, "fetch_places", lambda *a, **k: sample.copy())
    strict_tbl = county_access_table("CA", include_hrsa=False)
    ss_leg = state_summary(strict_tbl, legacy=True)
    assert len(ss_leg) == 1

    # select_top_k edge cases
    assert select_top_k(strict_tbl, 0).empty
    assert len(select_top_k(strict_tbl, 1, higher_is_worse=False)) == 1
    with pytest.raises(ValueError, match="non-negative"):
        select_top_k(strict_tbl, -1)
    with pytest.raises(ValueError, match="boundary_policy"):
        select_top_k(strict_tbl, 1, boundary_policy="bad")
    with pytest.raises(KeyError, match="missing score column"):
        select_top_k(strict_tbl, 1, score_col="nonexistent")

    # No-tie exclude_ties branch
    assert len(select_top_k(strict_tbl, 1, boundary_policy="exclude_ties")) == 1


def test_models_io_fairness_spatial_validation_allocation_edge_branches(tmp_path):
    from accesskit_health import (
        CommunityConfig,
        allocate_resources,
        benjamini_hochberg,
        build_feature_matrix,
        evaluate_external_capture,
        exhaustive_optimal_allocation,
        expected_calibration_error,
        generate_community,
        load_community_csv,
        subgroup_metrics,
        train_baseline,
    )
    from accesskit_health.models import calibration_slope_intercept
    from accesskit_health.spatial import two_step_fca
    from accesskit_health.uncertainty import empirical_bayes_shrink, monte_carlo_rank_stability

    # models edge cases
    assert np.isnan(expected_calibration_error([], []))
    single = calibration_slope_intercept([1, 1, 1], [0.5, 0.7, 0.9])
    assert np.isnan(single["slope"])

    comm = generate_community(CommunityConfig(n_residents=300, seed=5))
    X, y = build_feature_matrix(comm)
    with pytest.raises(ValueError, match="unknown calibrate"):
        train_baseline(X, y, calibrate="bad")
    with pytest.raises(ValueError, match="unknown model_type"):
        train_baseline(X, y, model_type="bad")

    # fairness include_missing=False
    sm = subgroup_metrics(pd.Series(["a", "a", np.nan, "b", "b"]), [0, 1, 1, 0, 1], [0.2, 0.8, 0.7, 0.3, 0.9], include_missing=False)
    assert "(missing)" not in sm.index

    # io.py providers.csv & negative travel_minutes
    r_p, a_p, p_p = tmp_path / "r.csv", tmp_path / "a.csv", tmp_path / "p.csv"
    comm["residents"].to_csv(r_p, index=False)
    comm["areas"].to_csv(a_p, index=False)
    comm["providers"].to_csv(p_p, index=False)
    loaded = load_community_csv(str(r_p), str(a_p), str(p_p))
    assert len(loaded["providers"]) == len(comm["providers"])

    bad_p = tmp_path / "bad_p.csv"
    pd.DataFrame({"provider_id": [1]}).to_csv(bad_p, index=False)
    with pytest.raises(ValueError, match="providers.csv"):
        load_community_csv(str(r_p), str(a_p), str(bad_p))

    neg_r = comm["residents"].copy()
    neg_r.loc[0, "travel_minutes"] = -5.0
    neg_r.to_csv(r_p, index=False)
    with pytest.raises(ValueError, match="travel_minutes"):
        load_community_csv(str(r_p), str(a_p))

    # spatial edge errors
    d = np.array([[0.0, 5.0], [5.0, 0.0]])
    with pytest.raises(ValueError, match="unknown decay"):
        two_step_fca([10, 10], [1, 1], d, decay="bad")
    with pytest.raises(ValueError, match="gaussian_sigma"):
        two_step_fca([10, 10], [1, 1], d, decay="gaussian", gaussian_sigma=0.0)

    # uncertainty edge branches (groups, n=0/1, tau2=0, require_all, common_core, leave_one_out, errors)
    assert empirical_bayes_shrink([np.nan], [1.0])["eb_mean"].isna().all()
    eb1 = empirical_bayes_shrink([10.0], [2.0])
    assert eb1["eb_mean"].iloc[0] == 10.0
    eb_zero_tau = empirical_bayes_shrink([10.0, 10.1, 9.9], [5.0, 5.0, 5.0])
    assert eb_zero_tau["tau2"].iloc[0] == 0.0
    eb_grp = empirical_bayes_shrink([10.0, 12.0, 20.0, 22.0], [1.0, 1.0, 1.0, 1.0], groups=["A", "A", "B", "B"])
    assert eb_grp["prior_mean"].nunique() == 2

    df_mc = pd.DataFrame({
        "county_fips": ["01001", "01003", "01005", "01007"],
        "m1": [10.0, 12.0, 14.0, 16.0],
        "m2": [10.0, 12.0, np.nan, 16.0],
    })
    assert monte_carlo_rank_stability(df_mc, ["m1", "m2"], n_sim=12, missing_policy="require_all")["summary"]["n_counties"] == 4
    assert monte_carlo_rank_stability(df_mc, ["m1", "m2"], n_sim=12, missing_policy="common_core")["summary"]["n_counties"] == 4
    assert monte_carlo_rank_stability(df_mc, ["m1", "m2"], n_sim=12, weight_mode="leave_one_out")["summary"]["weight_mode"] == "leave_one_out"
    for kw in [{"corr_mode": "bad"}, {"weight_mode": "bad"}, {"missing_policy": "bad"}, {"n_sim": 2}]:
        with pytest.raises(ValueError):
            monte_carlo_rank_stability(df_mc, ["m1", "m2"], **kw)

    # validation edge branches
    assert np.isnan(benjamini_hochberg([np.nan])).all()
    assert evaluate_external_capture(pd.DataFrame({"county_fips": ["01001"], "s": [np.nan], "o": [1.0]}), "s", "o").empty
    inv_df = pd.DataFrame({
        "county_fips": [f"01{i:03d}" for i in range(1, 11)],
        "state": ["AL"] * 5 + ["CA"] * 5,
        "m1": np.linspace(10, 20, 10),
        "m1_low": np.linspace(5, 15, 10),
        "m1_high": np.linspace(15, 25, 10),
        "extra": np.linspace(1, 10, 10),
        "outcome": np.linspace(100, 10, 10),
    })
    ev_inv = evaluate_external_capture(inv_df, "m1", "outcome", k_list=(3,), top_pct=0.2, higher_outcome_is_worse=False)
    assert ev_inv["enrichment_ratio"].iloc[0] > 1.0
    from accesskit_health.validation import cross_validate_eb_composite, leave_one_state_out_splits
    cv_extra = cross_validate_eb_composite(
        inv_df, measure_cols=["m1"], ci_low_cols=["m1_low"], ci_high_cols=["m1_high"],
        outcome_col="outcome", splits=leave_one_state_out_splits(inv_df["state"]),
        extra_cols=["extra"], higher_outcome_is_worse=False,
    )
    assert cv_extra["oof_spearman_r"] > 0.5

    # allocation edge branches
    small = pd.DataFrame([
        {"county_fips": "01001", "need": 50.0, "cost": 5.0, "group": "rural"},
        {"county_fips": "01003", "need": 40.0, "cost": 5.0, "group": "urban"},
    ])
    assert allocate_resources(small, budget=0.0, need_col="need", cost_col="cost")["n_selected"] == 0
    assert allocate_resources(small, budget=0.0, need_col="need", cost_col="cost", group_col="group", min_group_budget_share={"rural": 0.5})["status"] == "infeasible"
    assert allocate_resources(small, budget=10.0, need_col="need", cost_col="cost", max_selected=1)["n_selected"] == 1
    assert exhaustive_optimal_allocation(small, budget=2.0, need_col="need", cost_col="cost", group_col="group", min_group_budget_share={"rural": 0.5})["status"] == "infeasible"
    with pytest.raises(ValueError):
        allocate_resources(small, budget=5.0, need_col="need", cost_col="cost", method="bad")
    with pytest.raises(ValueError):
        allocate_resources(small, budget=-1.0, need_col="need", cost_col="cost")
    with pytest.raises(ValueError):
        allocate_resources(small, budget=5.0, need_col="need", cost_col="cost", min_group_budget_share={"rural": 0.5})
    with pytest.raises(ValueError):
        exhaustive_optimal_allocation(pd.DataFrame({"county_fips": [str(i) for i in range(19)], "need": np.ones(19), "cost": np.ones(19)}), budget=5.0, need_col="need", cost_col="cost")


def test_version_and_metadata_aligned():
    import re
    from pathlib import Path
    import accesskit_health

    root = Path(__file__).resolve().parent.parent
    pyproject_text = (root / "pyproject.toml").read_text()
    citation_text = (root / "CITATION.cff").read_text()
    readme_text = (root / "README.md").read_text()

    py_ver = re.search(r'^version\s*=\s*"([^"]+)"', pyproject_text, re.M).group(1)
    cit_ver = re.search(r"^version:\s*(\S+)", citation_text, re.M).group(1)
    assert accesskit_health.__version__ == py_ver == cit_ver == "0.5.0"
    assert f"Version {py_ver}" in readme_text
    assert "accesskit[" not in readme_text


def test_cli_web_subcommand_dispatch(monkeypatch, tmp_path):
    from accesskit_health.cli import main
    import accesskit_health.server as srv

    captured = {}
    monkeypatch.setattr(srv, "main", lambda args: captured.setdefault("args", list(args)))
    rc = main(["web", "--host", "0.0.0.0", "--port", "8601", "--no-browser", "--cache-dir", str(tmp_path)])
    assert rc == 0
    assert captured["args"] == ["--host", "0.0.0.0", "--port", "8601", "--cache-dir", str(tmp_path)]

    captured.clear()
    rc2 = main(["serve", "--port", "8602"])
    assert rc2 == 0
    assert "--open" in captured["args"]
    assert "8602" in captured["args"]
