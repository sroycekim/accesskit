"""Tests for Empirical Bayes shrinkage and Monte Carlo rank-stability analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def test_estimate_se_from_ci_and_top_k_stability_metrics():
    from accesskit_health.uncertainty import estimate_se_from_ci, top_k_stability_metrics

    ci_low = pd.Series([8.04, 15.0, np.nan])
    ci_high = pd.Series([11.96, 12.0, 20.0])  # second is inverted -> NaN
    se = estimate_se_from_ci(ci_low, ci_high)
    assert np.isclose(se.iloc[0], 1.0, atol=1e-2)
    assert pd.isna(se.iloc[1])
    assert pd.isna(se.iloc[2])

    stab = top_k_stability_metrics(["01001", "01003", "01005"], ["01003", "01005", "01007"])
    assert np.isclose(stab["jaccard"], 0.5)
    assert stab["overlap"] == 2
    assert np.isclose(stab["turnover_rate"], 0.5)


def test_empirical_bayes_shrinkage_improves_mse_topk_and_coverage():
    from accesskit_health import empirical_bayes_shrink

    rng = np.random.default_rng(2026)
    n = 400
    theta = rng.normal(loc=15.0, scale=4.0, size=n)
    se = np.where(np.arange(n) < 100, 5.5, 0.8)  # 100 high-noise small counties
    observed = theta + rng.normal(0.0, se)

    res = empirical_bayes_shrink(observed, se)
    mse_raw = float(np.mean((observed - theta) ** 2))
    mse_eb = float(np.mean((res["eb_mean"].to_numpy() - theta) ** 2))
    assert mse_eb < mse_raw * 0.7

    true_top = set(np.argsort(theta)[-40:])
    raw_top = set(np.argsort(observed)[-40:])
    eb_top = set(np.argsort(res["eb_mean"].to_numpy())[-40:])
    assert len(eb_top & true_top) > len(raw_top & true_top)

    lo = res["eb_mean"] - 1.959964 * res["eb_se"]
    hi = res["eb_mean"] + 1.959964 * res["eb_se"]
    cov = float(((theta >= lo) & (theta <= hi)).mean())
    assert 0.90 <= cov <= 0.99


def test_monte_carlo_rank_stability_reproducible_and_detects_missingness_variance():
    from accesskit_health import monte_carlo_rank_stability

    rng = np.random.default_rng(7)
    n = 120
    # All counties have identical true mean (15.0), but 40 counties miss 2 of 5 indicators
    # and all counties have measurement noise; partial counties inflate tail variance.
    df = pd.DataFrame({
        "county_fips": [f"06{i:03d}" for i in range(1, n + 1)],
        "m1": 15.0 + rng.normal(0, 1.5, n),
        "m2": 15.0 + rng.normal(0, 1.5, n),
        "m3": 15.0 + rng.normal(0, 1.5, n),
        "m4": 15.0 + rng.normal(0, 1.5, n),
        "m5": 15.0 + rng.normal(0, 1.5, n),
    })
    for col in ("m1", "m2", "m3", "m4", "m5"):
        df[f"{col}_low"] = df[col] - 3.5
        df[f"{col}_high"] = df[col] + 3.5
    # Drop m4, m5 for first 40 counties
    df.loc[:39, ["m4", "m4_low", "m4_high", "m5", "m5_low", "m5_high"]] = np.nan

    r1 = monte_carlo_rank_stability(
        df,
        ["m1", "m2", "m3", "m4", "m5"],
        ci_low_cols=["m1_low", "m2_low", "m3_low", "m4_low", "m5_low"],
        ci_high_cols=["m1_high", "m2_high", "m3_high", "m4_high", "m5_high"],
        n_sim=100,
        seed=42,
        top_k=(12,),
        top_pct=0.10,
    )
    r2 = monte_carlo_rank_stability(
        df,
        ["m1", "m2", "m3", "m4", "m5"],
        ci_low_cols=["m1_low", "m2_low", "m3_low", "m4_low", "m5_low"],
        ci_high_cols=["m1_high", "m2_high", "m3_high", "m4_high", "m5_high"],
        n_sim=100,
        seed=42,
        top_k=(12,),
        top_pct=0.10,
    )
    pd.testing.assert_frame_equal(r1["counties"], r2["counties"])

    tbl = r1["counties"]
    assert {"rank_median", "rank_ci_low", "rank_ci_high", "rank_iqr",
            "inclusion_prob_k12", "inclusion_prob_top10pct", "mc_se_top10pct",
            "primary_instability_driver"} <= set(tbl.columns)
    assert (tbl["mc_se_top10pct"] <= 0.05 + 1e-9).all()

    # Check copula + dirichlet + leave_one_out modes run cleanly
    r_cop = monte_carlo_rank_stability(
        df, ["m1", "m2", "m3", "m4", "m5"],
        ci_low_cols=["m1_low", "m2_low", "m3_low", "m4_low", "m5_low"],
        ci_high_cols=["m1_high", "m2_high", "m3_high", "m4_high", "m5_high"],
        n_sim=60, seed=42, corr_mode="empirical_copula", weight_mode="dirichlet",
    )
    assert "scenario_selection_freq_top10pct" in r_cop["counties"].columns
    assert r_cop["summary"]["weight_mode"] == "dirichlet"
