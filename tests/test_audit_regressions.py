"""Regression tests for audit findings (cache paths, CLI forwarding, and scoring rigor)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def test_default_cache_dir_priority(monkeypatch, tmp_path):
    from accesskit.public_data import default_cache_dir

    acc = tmp_path / "acc_cache"
    xdg = tmp_path / "xdg_cache"

    monkeypatch.setenv("ACCESSKIT_CACHE", str(acc))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    assert default_cache_dir() == acc

    monkeypatch.delenv("ACCESSKIT_CACHE", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    assert default_cache_dir() == xdg / "accesskit"

    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    assert default_cache_dir() == Path.home() / ".cache" / "accesskit"


def test_cli_forwards_cache_dir_and_refresh(monkeypatch, tmp_path):
    import accesskit.public_data as pdmod
    from accesskit.cli import main

    calls: list[tuple[str, tuple, dict]] = []

    sample_places = pd.DataFrame([
        {
            "county_fips": "06001",
            "county": "Alpha",
            "state": "CA",
            "population": 100_000,
            "population_18plus": 80_000,
            "latitude": 37.5,
            "longitude": -121.9,
            "access2_pct": 8.0,
            "lacktrpt_pct": 5.0,
            "foodinsecu_pct": 10.0,
            "ghlth_pct": 12.0,
            "checkup_pct": 74.0,
        },
        {
            "county_fips": "06003",
            "county": "Beta",
            "state": "CA",
            "population": 50_000,
            "population_18plus": 40_000,
            "latitude": 38.5,
            "longitude": -120.0,
            "access2_pct": 12.0,
            "lacktrpt_pct": 8.0,
            "foodinsecu_pct": 14.0,
            "ghlth_pct": 16.0,
            "checkup_pct": 70.0,
        },
    ])
    sample_hrsa = pd.DataFrame([
        {
            "county_fips": "06001",
            "county": "Alpha",
            "n_hpsa_designations": 1,
            "max_hpsa_score": 14.0,
            "mean_hpsa_score": 14.0,
            "hpsa_designation_population": 10_000.0,
        },
    ])

    def fake_fetch_places(state="all", *args, **kwargs):
        calls.append(("fetch_places", (state,), kwargs))
        return sample_places.copy()

    def fake_fetch_hrsa(state="all", *args, **kwargs):
        calls.append(("fetch_hrsa_hpsa", (state,), kwargs))
        return sample_hrsa.copy()

    monkeypatch.setattr(pdmod, "fetch_places", fake_fetch_places)
    monkeypatch.setattr(pdmod, "fetch_hrsa_hpsa", fake_fetch_hrsa)

    cache_dir = tmp_path / "ext_cache"

    assert main([
        "fetch", "places", "--state", "CA",
        "--cache-dir", str(cache_dir), "--refresh",
        "--out", str(tmp_path / "places.csv"),
    ]) == 0
    assert calls[-1] == ("fetch_places", ("CA",), {"cache_dir": str(cache_dir), "refresh": True})

    assert main([
        "fetch", "hrsa", "--state", "CA",
        "--cache-dir", str(cache_dir), "--refresh",
        "--out", str(tmp_path / "hrsa.csv"),
    ]) == 0
    assert calls[-1] == ("fetch_hrsa_hpsa", ("CA",), {"cache_dir": str(cache_dir), "refresh": True})

    assert main([
        "county", "--state", "CA",
        "--cache-dir", str(cache_dir), "--refresh",
        "--out", str(tmp_path / "county_ca"),
    ]) == 0
    assert calls[-2] == ("fetch_places", ("CA",), {"cache_dir": str(cache_dir), "refresh": True})
    assert calls[-1] == ("fetch_hrsa_hpsa", ("CA",), {"cache_dir": str(cache_dir), "refresh": True})

    assert main([
        "national",
        "--cache-dir", str(cache_dir), "--refresh",
        "--out", str(tmp_path / "nat"),
    ]) == 0
    assert calls[-2] == ("fetch_places", ("all",), {"cache_dir": str(cache_dir), "refresh": True})
    assert calls[-1] == ("fetch_hrsa_hpsa", ("all",), {"cache_dir": str(cache_dir), "refresh": True})


def _make_places_df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_county_access_table_row_order_invariance(monkeypatch):
    import numpy as np
    import accesskit.public_data as pdmod
    from accesskit import county_access_table

    places = _make_places_df([
        {"county_fips": "06001", "county": "Alpha", "state": "CA", "population": 100_000,
         "population_18plus": 80_000, "latitude": 37.0, "longitude": -122.0,
         "access2_pct": 10.0, "lacktrpt_pct": 10.0, "foodinsecu_pct": 10.0, "ghlth_pct": 10.0},
        {"county_fips": "06003", "county": "Beta", "state": "CA", "population": 100_000,
         "population_18plus": 80_000, "latitude": 37.1, "longitude": -122.1,
         "access2_pct": 10.0, "lacktrpt_pct": 10.0, "foodinsecu_pct": 10.0, "ghlth_pct": 10.0},
        {"county_fips": "06005", "county": "Gamma", "state": "CA", "population": 100_000,
         "population_18plus": 80_000, "latitude": 37.2, "longitude": -122.2,
         "access2_pct": 12.0, "lacktrpt_pct": 8.0, "foodinsecu_pct": 10.0, "ghlth_pct": 10.0},
        {"county_fips": "06007", "county": "Delta", "state": "CA", "population": 100_000,
         "population_18plus": 80_000, "latitude": 37.3, "longitude": -122.3,
         "access2_pct": 14.0, "lacktrpt_pct": 6.0, "foodinsecu_pct": 12.0, "ghlth_pct": 8.0},
        {"county_fips": "06009", "county": "Epsilon", "state": "CA", "population": 100_000,
         "population_18plus": 80_000, "latitude": 37.4, "longitude": -122.4,
         "access2_pct": 20.0, "lacktrpt_pct": 18.0, "foodinsecu_pct": 22.0, "ghlth_pct": 24.0},
    ])

    for policy in ("fips", "min", "average", "dense"):
        monkeypatch.setattr(pdmod, "fetch_places", lambda *a, **k: places.copy())
        res_orig = county_access_table("CA", include_hrsa=False, tie_policy=policy)
        monkeypatch.setattr(
            pdmod,
            "fetch_places",
            lambda *a, **k: places.sample(frac=1.0, random_state=17).reset_index(drop=True),
        )
        res_shuf = county_access_table("CA", include_hrsa=False, tie_policy=policy)

        pd.testing.assert_series_equal(res_orig["county_fips"], res_shuf["county_fips"])
        pd.testing.assert_series_equal(res_orig["access_burden_score_raw"], res_shuf["access_burden_score_raw"])
        pd.testing.assert_series_equal(res_orig["access_burden_score"], res_shuf["access_burden_score"])
        pd.testing.assert_series_equal(res_orig["state_rank"], res_shuf["state_rank"])
        assert res_orig["national_rank"].isna().all()
        assert res_orig["score_scope"].eq("state:CA").all()
        assert np.isclose(res_orig["access_burden_score_raw"].iloc[0], 100.0)


def test_county_access_table_no_prerounding_rank_distortion(monkeypatch):
    import numpy as np
    import accesskit.public_data as pdmod
    from accesskit import county_access_table

    # With 250 counties, 1 rank step in 1 of 4 components = 100 / (250 * 4) = 0.10,
    # and 2 counties separated by 0.04 in raw score round to the same 0.1 display value.
    n = 250
    rng = np.random.default_rng(123)
    places = pd.DataFrame({
        "county_fips": [f"06{i:03d}" for i in range(1, n + 1)],
        "county": [f"C{i}" for i in range(1, n + 1)],
        "state": "CA",
        "population": np.full(n, 50_000),
        "population_18plus": np.full(n, 40_000),
        "latitude": np.full(n, 36.0),
        "longitude": np.full(n, -120.0),
        "access2_pct": rng.uniform(5, 25, n),
        "lacktrpt_pct": rng.uniform(3, 15, n),
        "foodinsecu_pct": rng.uniform(6, 22, n),
        "ghlth_pct": rng.uniform(8, 28, n),
    })
    monkeypatch.setattr(pdmod, "fetch_places", lambda *a, **k: places.copy())
    strict_orig = county_access_table("CA", include_hrsa=False, scoring_mode="strict")
    legacy_orig = county_access_table("CA", include_hrsa=False, scoring_mode="legacy")

    monkeypatch.setattr(
        pdmod,
        "fetch_places",
        lambda *a, **k: places.iloc[::-1].reset_index(drop=True),
    )
    strict_rev = county_access_table("CA", include_hrsa=False, scoring_mode="strict")
    legacy_rev = county_access_table("CA", include_hrsa=False, scoring_mode="legacy")

    assert strict_orig["access_burden_score_raw"].is_monotonic_decreasing
    assert strict_orig["county_fips"].tolist() == strict_rev["county_fips"].tolist()
    assert legacy_orig["county_fips"].tolist() != legacy_rev["county_fips"].tolist()


def test_county_access_table_explicit_tie_policies(monkeypatch):
    import accesskit.public_data as pdmod
    from accesskit import county_access_table, select_top_k

    # 06001 and 06003 are identical -> tied for rank 1; 06005 is strictly lower -> rank 3 (or 2 dense)
    places = _make_places_df([
        {"county_fips": "06005", "county": "Gamma", "state": "CA", "population": 100_000,
         "population_18plus": 80_000, "latitude": 37.2, "longitude": -122.2,
         "access2_pct": 5.0, "lacktrpt_pct": 5.0, "foodinsecu_pct": 5.0, "ghlth_pct": 5.0},
        {"county_fips": "06003", "county": "Beta", "state": "CA", "population": 100_000,
         "population_18plus": 80_000, "latitude": 37.1, "longitude": -122.1,
         "access2_pct": 20.0, "lacktrpt_pct": 20.0, "foodinsecu_pct": 20.0, "ghlth_pct": 20.0},
        {"county_fips": "06001", "county": "Alpha", "state": "CA", "population": 100_000,
         "population_18plus": 80_000, "latitude": 37.0, "longitude": -122.0,
         "access2_pct": 20.0, "lacktrpt_pct": 20.0, "foodinsecu_pct": 20.0, "ghlth_pct": 20.0},
    ])
    monkeypatch.setattr(pdmod, "fetch_places", lambda *a, **k: places.copy())

    r_min = county_access_table("CA", include_hrsa=False, tie_policy="min")
    assert r_min["state_rank"].tolist() == [1, 1, 3]

    r_avg = county_access_table("CA", include_hrsa=False, tie_policy="average")
    assert r_avg["state_rank"].tolist() == [1.5, 1.5, 3.0]

    r_dense = county_access_table("CA", include_hrsa=False, tie_policy="dense")
    assert r_dense["state_rank"].tolist() == [1, 1, 2]

    r_fips = county_access_table("CA", include_hrsa=False, tie_policy="fips")
    assert r_fips["county_fips"].tolist() == ["06001", "06003", "06005"]
    assert r_fips["state_rank"].tolist() == [1, 2, 3]

    top_inc = select_top_k(r_fips, 1, boundary_policy="include_ties")
    assert top_inc["county_fips"].tolist() == ["06001", "06003"]

    top_exc = select_top_k(r_fips, 1, boundary_policy="exclude_ties")
    assert top_exc.empty

    top_canon = select_top_k(r_fips, 1, boundary_policy="canonical_fips")
    assert top_canon["county_fips"].tolist() == ["06001"]


def test_county_access_table_missing_policy_and_all_nan_county(monkeypatch):
    import numpy as np
    import accesskit.public_data as pdmod
    from accesskit import county_access_table

    places = _make_places_df([
        {"county_fips": "06001", "county": "AllNaN", "state": "CA", "population": 10_000,
         "population_18plus": 8_000, "latitude": 37.0, "longitude": -122.0,
         "access2_pct": np.nan, "lacktrpt_pct": np.nan, "foodinsecu_pct": np.nan, "ghlth_pct": np.nan},
        {"county_fips": "06003", "county": "Partial3", "state": "CA", "population": 10_000,
         "population_18plus": 8_000, "latitude": 37.1, "longitude": -122.1,
         "access2_pct": 25.0, "lacktrpt_pct": 12.0, "foodinsecu_pct": 18.0, "ghlth_pct": np.nan},
        {"county_fips": "06005", "county": "Complete4", "state": "CA", "population": 10_000,
         "population_18plus": 8_000, "latitude": 37.2, "longitude": -122.2,
         "access2_pct": 15.0, "lacktrpt_pct": 8.0, "foodinsecu_pct": 10.0, "ghlth_pct": 14.0},
    ])
    monkeypatch.setattr(pdmod, "fetch_places", lambda *a, **k: places.copy())

    res_avail = county_access_table("CA", include_hrsa=False, missing_policy="available_mean")
    by_fips = res_avail.set_index("county_fips")
    assert by_fips.loc["06001", "n_components_available"] == 0
    assert by_fips.loc["06001", "n_components_total"] == 4
    assert pd.isna(by_fips.loc["06001", "access_burden_score"])
    assert pd.isna(by_fips.loc["06001", "state_rank"])
    assert by_fips.loc["06003", "n_components_available"] == 3

    res_req = county_access_table("CA", include_hrsa=False, missing_policy="require_all")
    by_req = res_req.set_index("county_fips")
    assert pd.isna(by_req.loc["06003", "access_burden_score"])
    assert pd.isna(by_req.loc["06003", "state_rank"])
    assert by_req.loc["06005", "state_rank"] == 1

    res_min4 = county_access_table("CA", include_hrsa=False, missing_policy="min_components", min_components=4)
    assert pd.isna(res_min4.set_index("county_fips").loc["06003", "access_burden_score"])


def test_county_access_table_duplicate_fips_and_invalid_population(monkeypatch):
    import numpy as np
    import pytest
    import accesskit.public_data as pdmod
    from accesskit import county_access_table

    places_dup = _make_places_df([
        {"county_fips": "06001", "county": "Dup", "state": "CA", "population": 100_000,
         "population_18plus": 80_000, "latitude": 37.0, "longitude": -122.0,
         "access2_pct": 15.0, "lacktrpt_pct": 10.0, "foodinsecu_pct": 10.0, "ghlth_pct": 10.0},
        {"county_fips": "06001", "county": "Dup", "state": "CA", "population": 100_000,
         "population_18plus": 80_000, "latitude": 37.0, "longitude": -122.0,
         "access2_pct": 15.0, "lacktrpt_pct": 10.0, "foodinsecu_pct": 10.0, "ghlth_pct": 10.0},
    ])
    monkeypatch.setattr(pdmod, "fetch_places", lambda *a, **k: places_dup.copy())
    with pytest.raises(ValueError, match="duplicate county_fips"):
        county_access_table("CA", include_hrsa=False)

    legacy_dup = county_access_table("CA", include_hrsa=False, scoring_mode="legacy")
    assert len(legacy_dup) == 2

    places_pop = _make_places_df([
        {"county_fips": "06001", "county": "ZeroPop", "state": "CA", "population": 0,
         "population_18plus": 0, "latitude": 37.0, "longitude": -122.0,
         "access2_pct": 10.0, "lacktrpt_pct": 10.0, "foodinsecu_pct": 10.0, "ghlth_pct": 10.0},
        {"county_fips": "06003", "county": "NaNPop", "state": "CA", "population": np.nan,
         "population_18plus": 0, "latitude": 37.1, "longitude": -122.1,
         "access2_pct": 15.0, "lacktrpt_pct": 12.0, "foodinsecu_pct": 12.0, "ghlth_pct": 12.0},
    ])
    hrsa_pop = pd.DataFrame([
        {"county_fips": "06001", "county": "ZeroPop", "n_hpsa_designations": 2,
         "max_hpsa_score": 18.0, "mean_hpsa_score": 15.0, "hpsa_designation_population": 500.0},
    ])
    monkeypatch.setattr(pdmod, "fetch_places", lambda *a, **k: places_pop.copy())
    monkeypatch.setattr(pdmod, "fetch_hrsa_hpsa", lambda *a, **k: hrsa_pop.copy())
    res_pop = county_access_table("CA", include_hrsa=True)
    assert res_pop["hpsa_per_100k"].isna().all()
    assert not np.isinf(res_pop["hpsa_per_100k"].fillna(0)).any()


def test_county_access_table_hrsa_join_and_missingness_separation(monkeypatch):
    import numpy as np
    import accesskit.public_data as pdmod
    from accesskit import county_access_table

    places = _make_places_df([
        {"county_fips": "06001", "county": "MatchedValid", "state": "CA", "population": 100_000,
         "population_18plus": 80_000, "latitude": 37.0, "longitude": -122.0,
         "access2_pct": 10.0, "lacktrpt_pct": 10.0, "foodinsecu_pct": 10.0, "ghlth_pct": 10.0},
        {"county_fips": "06003", "county": "AbsentHRSA", "state": "CA", "population": 50_000,
         "population_18plus": 40_000, "latitude": 37.1, "longitude": -122.1,
         "access2_pct": 15.0, "lacktrpt_pct": 12.0, "foodinsecu_pct": 15.0, "ghlth_pct": 15.0},
        {"county_fips": "06005", "county": "MatchedNaNScore", "state": "CA", "population": 50_000,
         "population_18plus": 40_000, "latitude": 37.2, "longitude": -122.2,
         "access2_pct": 12.0, "lacktrpt_pct": 11.0, "foodinsecu_pct": 12.0, "ghlth_pct": 12.0},
    ])
    hrsa = pd.DataFrame([
        {"county_fips": "06001", "county": "MatchedValid", "n_hpsa_designations": 2,
         "max_hpsa_score": 16.0, "mean_hpsa_score": 14.0, "hpsa_designation_population": 10_000.0},
        {"county_fips": "06005", "county": "MatchedNaNScore", "n_hpsa_designations": 1,
         "max_hpsa_score": np.nan, "mean_hpsa_score": np.nan, "hpsa_designation_population": np.nan},
    ])
    monkeypatch.setattr(pdmod, "fetch_places", lambda *a, **k: places.copy())
    monkeypatch.setattr(pdmod, "fetch_hrsa_hpsa", lambda *a, **k: hrsa.copy())

    strict_df = county_access_table("CA", include_hrsa=True).set_index("county_fips")
    assert bool(strict_df.loc["06001", "hrsa_matched"]) is True
    assert bool(strict_df.loc["06003", "hrsa_matched"]) is False
    assert bool(strict_df.loc["06005", "hrsa_matched"]) is True
    assert strict_df.loc["06003", "n_hpsa_designations"] == 0
    assert pd.isna(strict_df.loc["06003", "max_hpsa_score"])
    assert pd.isna(strict_df.loc["06005", "max_hpsa_score"])
    assert strict_df.loc["06003", "hpsa_designation_population"] == 0.0
    assert pd.isna(strict_df.loc["06005", "hpsa_designation_population"])

    legacy_df = county_access_table("CA", include_hrsa=True, scoring_mode="legacy").set_index("county_fips")
    assert legacy_df.loc["06003", "max_hpsa_score"] == 0.0
    assert legacy_df.loc["06005", "max_hpsa_score"] == 0.0


def test_state_summary_weighted_mean_ignores_nan_population_and_handles_all_nan():
    import numpy as np
    from accesskit import state_summary

    counties = pd.DataFrame([
        {
            "county_fips": "06001", "county": "BigMissing", "state": "CA", "population": 900_000,
            "access_burden_score": 50.0, "access2_pct": np.nan, "lacktrpt_pct": 10.0,
            "checkup_pct": 70.0, "n_hpsa_designations": 1,
        },
        {
            "county_fips": "06003", "county": "SmallValid", "state": "CA", "population": 100_000,
            "access_burden_score": 70.0, "access2_pct": 20.0, "lacktrpt_pct": 10.0,
            "checkup_pct": 70.0, "n_hpsa_designations": 2,
        },
        {
            "county_fips": "48001", "county": "TxAllNaN", "state": "TX", "population": 50_000,
            "access_burden_score": np.nan, "access2_pct": np.nan, "lacktrpt_pct": np.nan,
            "checkup_pct": np.nan, "n_hpsa_designations": 0,
        },
    ])
    ss = state_summary(counties).set_index("state")
    assert ss.loc["CA", "uninsured_pct_pop_weighted"] == 20.0
    assert ss.loc["CA", "burden_pop_weighted"] == 52.0
    assert pd.isna(ss.loc["TX", "burden_pop_weighted"])
    assert pd.isna(ss.loc["TX", "highest_burden_county"])


def test_legacy_mode_reproduces_v030_behavior(monkeypatch):
    import accesskit.public_data as pdmod
    from accesskit import county_access_table

    places = _make_places_df([
        {"county_fips": "06001", "county": "Alpha", "state": "CA", "population": 100_000,
         "population_18plus": 80_000, "latitude": 37.0, "longitude": -122.0,
         "access2_pct": 10.0, "lacktrpt_pct": 10.0, "foodinsecu_pct": 10.0, "ghlth_pct": 10.0},
        {"county_fips": "06003", "county": "Beta", "state": "CA", "population": 100_000,
         "population_18plus": 80_000, "latitude": 37.1, "longitude": -122.1,
         "access2_pct": 10.0, "lacktrpt_pct": 10.0, "foodinsecu_pct": 10.0, "ghlth_pct": 10.0},
    ])
    hrsa = pd.DataFrame([
        {"county_fips": "06001", "county": "Alpha", "n_hpsa_designations": 1,
         "max_hpsa_score": 14.0, "mean_hpsa_score": 14.0, "hpsa_designation_population": 10_000.0},
    ])
    monkeypatch.setattr(pdmod, "fetch_places", lambda *a, **k: places.copy())
    monkeypatch.setattr(pdmod, "fetch_hrsa_hpsa", lambda *a, **k: hrsa.copy())
    leg = county_access_table("CA", include_hrsa=True, scoring_mode="legacy")
    assert leg["national_rank"].tolist() == [1, 2]
    assert leg.set_index("county_fips").loc["06003", "max_hpsa_score"] == 0.0
    assert "access_burden_score_raw" not in leg.columns
