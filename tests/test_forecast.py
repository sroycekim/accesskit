"""Tests for multi-horizon forecasting, explainability, and action playbooks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from accesskit_health.forecast import (
    backtest_trajectories,
    explain_county_drivers,
    explain_predictive_model,
    project_county_trajectories,
    recommend_county_actions,
)


def _make_sample_scored_df(n: int = 80, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    states = ["CA", "TX", "GA", "MS"]
    fips = [f"{i + 1001:05d}" for i in range(n)]
    access2 = rng.uniform(6.0, 28.0, size=n)
    lacktrpt = rng.uniform(3.0, 16.0, size=n)
    food = rng.uniform(6.0, 24.0, size=n)
    ghlth = rng.uniform(10.0, 29.0, size=n)
    hpsa_100k = rng.uniform(0.0, 15.0, size=n)
    df = pd.DataFrame(
        {
            "county_fips": fips,
            "county": [f"County {i}" for i in range(n)],
            "state": [states[i % len(states)] for i in range(n)],
            "population": rng.integers(12_000, 450_000, size=n),
            "access2_pct": access2,
            "access2_ci_low": np.clip(access2 - 1.4, 0, 100),
            "access2_ci_high": np.clip(access2 + 1.4, 0, 100),
            "lacktrpt_pct": lacktrpt,
            "foodinsecu_pct": food,
            "ghlth_pct": ghlth,
            "checkup_pct": rng.uniform(64.0, 82.0, size=n),
            "diabetes_pct": rng.uniform(7.0, 18.0, size=n),
            "hpsa_per_100k_raw": hpsa_100k,
        }
    )
    df.loc[n - 1, ["lacktrpt_pct", "foodinsecu_pct"]] = np.nan

    ranks = pd.DataFrame(
        {c: df[c].rank(pct=True, na_option="keep") * 100.0 for c in [
            "access2_pct", "lacktrpt_pct", "foodinsecu_pct", "ghlth_pct", "hpsa_per_100k_raw"
        ]}
    )
    df["access_burden_score_raw"] = ranks.mean(axis=1, skipna=True)
    df["access_burden_score"] = df["access_burden_score_raw"].round(1)
    df["preventable_hosp"] = (
        1800.0 + 45.0 * df["access2_pct"] + 30.0 * df["ghlth_pct"] + rng.normal(0, 120, size=n)
    )
    df["broadband_pct"] = rng.uniform(62.0, 94.0, size=n)
    df["rural_pct"] = rng.uniform(5.0, 95.0, size=n)
    return df


def _make_history_panel(current_df: pd.DataFrame, years=(2019, 2020, 2021, 2022, 2023), seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(current_df)
    slopes = np.linspace(-1.5, 2.2, n)
    frames = []
    for k, yr in enumerate(years):
        dt = yr - years[-1]
        w = pd.DataFrame(
            {
                "county_fips": current_df["county_fips"],
                "state": current_df["state"],
                "county": current_df["county"],
                "brfss_year": yr,
                "access2_pct": np.clip(current_df["access2_pct"] + 0.35 * slopes * dt + rng.normal(0, 0.25, n), 1.0, 60.0),
                "ghlth_pct": np.clip(current_df["ghlth_pct"] + 0.25 * slopes * dt + rng.normal(0, 0.2, n), 3.0, 60.0),
                "diabetes_pct": np.clip(current_df["diabetes_pct"] + 0.15 * slopes * dt + rng.normal(0, 0.15, n), 2.0, 40.0),
                "checkup_pct": np.clip(current_df["checkup_pct"] - 0.20 * slopes * dt + rng.normal(0, 0.2, n), 30.0, 95.0),
            }
        )
        frames.append(w)
    return pd.concat(frames, ignore_index=True)


def test_explain_county_drivers_exact_additivity():
    df = _make_sample_scored_df()
    for target_fips in [df.iloc[0]["county_fips"], df.iloc[-1]["county_fips"]]:
        res = explain_county_drivers(df, target_fips)
        assert res["sum_check_error"] < 1e-9
        contrib_sum = float(res["drivers"]["contribution"].sum())
        assert abs((res["base_score"] + contrib_sum) - res["county_score"]) < 1e-9
        assert set(["feature", "label", "domain", "raw_value", "ref_value", "percentile", "contribution", "direction"]).issubset(res["drivers"].columns)


def test_project_county_trajectories_multiwave_and_policy():
    df = _make_sample_scored_df()
    hist = _make_history_panel(df)

    out1 = project_county_trajectories(
        df,
        history_panel=hist,
        horizons=(1, 2, 5, 10),
        policy_deltas={"access2_pct": -3.0, "lacktrpt_pct": -2.0},
    )
    out2 = project_county_trajectories(
        df,
        history_panel=hist,
        horizons=(1, 2, 5, 10),
        policy_deltas={"access2_pct": -3.0, "lacktrpt_pct": -2.0},
    )

    traj = out1["trajectories"]
    summ = out1["summary"]
    pd.testing.assert_frame_equal(traj, out2["trajectories"])
    pd.testing.assert_frame_equal(summ, out2["summary"])

    assert sorted(traj["horizon"].unique().tolist()) == [0, 1, 2, 5, 10]
    assert (traj["projected_score"] >= 0.0).all() and (traj["projected_score"] <= 100.0).all()
    assert (traj["ci95_low"] <= traj["ci80_low"]).all()
    assert (traj["ci80_high"] <= traj["ci95_high"]).all()

    # Uncertainty cone must widen strictly from 1Y to 10Y for non-saturated interiors
    one_y = traj[traj["horizon"] == 1].set_index("county_fips")
    ten_y = traj[traj["horizon"] == 10].set_index("county_fips")
    interior = (ten_y["ci95_high"] < 100.0) & (ten_y["ci95_low"] > 0.0)
    w1 = one_y.loc[interior, "ci95_high"] - one_y.loc[interior, "ci95_low"]
    w10 = ten_y.loc[interior, "ci95_high"] - ten_y.loc[interior, "ci95_low"]
    assert (w10 > w1).all()

    # Policy counterfactual reduces mean burden at 5y and 10y
    five_y = traj[traj["horizon"] == 5]
    assert five_y["counterfactual_score"].mean() < five_y["projected_score"].mean()
    assert (five_y["policy_impact"] <= 1e-9).all()

    valid_regimes = {
        "Accelerating Crisis",
        "Chronic High Burden",
        "Emerging Watchlist",
        "Stabilizing / Lower Burden",
    }
    assert set(summ["regime"].unique()).issubset(valid_regimes)


def test_project_county_trajectories_single_year_fallback():
    df = _make_sample_scored_df(30)
    out = project_county_trajectories(df, history_panel=None, horizons=(1, 2, 5, 10))
    assert len(out["summary"]) == 30
    assert (out["summary"]["n_history_waves"] == 1).all()
    assert (out["summary"]["ci95_width_10y"] > 0).all()


def test_backtest_trajectories_returns_calibrated_metrics():
    df = _make_sample_scored_df(60)
    hist = _make_history_panel(df)
    bt = backtest_trajectories(hist, holdout_years=1, damping=0.82)
    assert bt["n_counties"] == 60
    assert bt["mae"] >= 0.0
    assert bt["rmse"] >= bt["mae"]
    assert 0.0 <= bt["coverage_80"] <= 1.0
    assert 0.0 <= bt["coverage_95"] <= 1.0
    assert bt["test_year"] == 2023


def test_explain_predictive_model_permutation_and_local():
    df = _make_sample_scored_df(90)
    feats = ["access2_pct", "ghlth_pct", "lacktrpt_pct", "foodinsecu_pct", "broadband_pct"]
    res = explain_predictive_model(
        df,
        target_col="preventable_hosp",
        feature_cols=feats,
        county_fips=df.iloc[5]["county_fips"],
        n_repeats=4,
    )
    assert res["metrics"]["n_test"] >= 15
    assert np.isfinite(res["metrics"]["r2"])
    assert res["importances"]["importance_mean"].is_monotonic_decreasing
    assert not res["local_explanations"].empty
    assert not res["pdp_df"].empty
    assert "not a causal" in res["caveat"].lower()


def test_recommend_county_actions_all_horizons_and_guardrails():
    df = _make_sample_scored_df(40)
    hist = _make_history_panel(df)
    proj = project_county_trajectories(df, history_panel=hist)["summary"]
    target_fips = df.iloc[0]["county_fips"]
    drivers = explain_county_drivers(df, target_fips)["drivers"]
    row = df[df["county_fips"] == target_fips].iloc[0]
    trow = proj[proj["county_fips"] == target_fips].iloc[0]

    actions = recommend_county_actions(
        row,
        drivers,
        trow,
        chrr_row={
            "broadband_pct": 66.0,
            "rural_pct": 72.0,
            "pcp_rate_per100k": 24.0,
            "other_pcp_rate_per100k": 55.0,
            "preventable_hosp": 3950.0,
        },
        hrsa_multi_row={
            "pc_hpsa_max": 20.0,
            "mh_hpsa_max": 18.0,
            "dh_hpsa_max": 17.0,
            "mua_designated": 1,
            "mua_min_imu": 48.0,
        },
    )
    horizons = set(actions["horizon"])
    assert {"0–1 yr Immediate", "1–2 yr Near-Term", "5–10 yr Structural"}.issubset(horizons)
    guardrails = " ".join(actions["readiness_guardrail"].astype(str)).lower()
    assert "broadband" in guardrails
    titles = " ".join(actions["action_title"].astype(str)).lower()
    assert "behavioral" in titles or "mental" in titles
    assert "dental" in titles or "oral" in titles


def test_forecast_edge_cases_and_validation():
    df = _make_sample_scored_df(45)
    two_wave = _make_history_panel(df, years=(2022, 2023))
    res_2w = project_county_trajectories(
        df,
        history_panel=two_wave,
        horizons=(1, 2, 5, 10),
        policy_deltas={"hpsa_scale": 0.70, "foodinsecu_pct": -2.0},
    )
    assert (res_2w["summary"]["n_history_waves"] == 2).all()

    # Single-wave panel exercises the n_w == 1 slope path
    one_wave = _make_history_panel(df, years=(2023,))
    res_1w = project_county_trajectories(df, history_panel=one_wave)
    assert (res_1w["summary"]["n_history_waves"] == 1).all()

    with pytest.raises(ValueError, match="damping"):
        project_county_trajectories(df, damping=0.0)

    with pytest.raises(ValueError, match="reference"):
        explain_county_drivers(df, df.iloc[0]["county_fips"], reference="invalid")

    with pytest.raises(KeyError, match="not found"):
        explain_county_drivers(df, "99999")

    with pytest.raises(ValueError, match="Insufficient"):
        explain_predictive_model(df.head(10), "preventable_hosp", ["access2_pct", "ghlth_pct"])

    # Low-burden stabilizing county still receives an immediate preventive action
    low_row = pd.Series({"access2_pct": 5.0, "lacktrpt_pct": 2.0})
    low_drv = pd.DataFrame(
        {
            "feature": ["access2_pct", "lacktrpt_pct"],
            "raw_value": [5.0, 2.0],
            "contribution": [-8.0, -5.0],
        }
    )
    low_traj = pd.Series({"annual_slope_eb": -0.2, "regime": "Stabilizing / Lower Burden"})
    low_actions = recommend_county_actions(low_row, low_drv, low_traj)
    assert "0–1 yr Immediate" in set(low_actions["horizon"])

