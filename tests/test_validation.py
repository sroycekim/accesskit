"""Tests for independent external capture, BH-FDR, and spatial/state CV."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def test_external_capture_and_bh_fdr():
    from accesskit_health.validation import benjamini_hochberg, evaluate_external_capture

    df = pd.DataFrame({
        "county_fips": [f"06{i:03d}" for i in range(1, 21)],
        "score": np.linspace(10, 95, 20),
        "outcome": np.linspace(100, 500, 20),
    })
    res = evaluate_external_capture(df, "score", "outcome", k_list=(5,), top_pct=0.20)
    row = res.iloc[0]
    assert row["selected_n"] == 5
    assert row["enrichment_ratio"] > 1.3
    assert np.isclose(row["external_topk_recall"], 1.0)
    assert np.isclose(row["spearman_r"], 1.0)

    q = benjamini_hochberg(np.array([0.001, 0.01, 0.04, 0.50]))
    assert np.allclose(q, [0.004, 0.02, 0.05333333, 0.50], atol=1e-6)
    assert (np.diff(q) >= 0).all()


def test_loso_and_spatial_block_cv_zero_leakage():
    from accesskit_health.validation import (
        cross_validate_eb_composite,
        leave_one_state_out_splits,
        spatial_block_cv_splits,
        subgroup_capture_equity,
    )

    rng = np.random.default_rng(11)
    n = 60
    df = pd.DataFrame({
        "county_fips": [f"{st}{i:03d}" for st, i in zip(np.repeat(["01", "06", "48"], 20), range(n))],
        "state": np.repeat(["AL", "CA", "TX"], 20),
        "latitude": np.concatenate([rng.normal(32.8, 0.5, 20), rng.normal(36.7, 0.5, 20), rng.normal(31.0, 0.5, 20)]),
        "longitude": np.concatenate([rng.normal(-86.8, 0.5, 20), rng.normal(-119.4, 0.5, 20), rng.normal(-99.0, 0.5, 20)]),
        "m1": rng.uniform(5, 25, n),
        "m2": rng.uniform(5, 25, n),
        "m1_low": 0.0,
        "m1_high": 0.0,
        "m2_low": 0.0,
        "m2_high": 0.0,
        "group": np.where(np.arange(n) % 2 == 0, "rural", "urban"),
    })
    df["m1_low"] = df["m1"] - 2.0
    df["m1_high"] = df["m1"] + 2.0
    df["m2_low"] = df["m2"] - 2.0
    df["m2_high"] = df["m2"] + 2.0
    df["outcome"] = 2.0 * df["m1"] + 1.5 * df["m2"] + rng.normal(0, 1.0, n)

    loso = list(leave_one_state_out_splits(df["state"]))
    assert len(loso) == 3
    for tr, te in loso:
        assert len(set(tr) & set(te)) == 0
        assert len(tr) + len(te) == n

    sp = list(spatial_block_cv_splits(df["latitude"], df["longitude"], n_splits=3, seed=42))
    assert len(sp) == 3
    covered = sorted(idx for _, te in sp for idx in te)
    assert covered == list(range(n))

    cv_res = cross_validate_eb_composite(
        df,
        measure_cols=["m1", "m2"],
        ci_low_cols=["m1_low", "m2_low"],
        ci_high_cols=["m1_high", "m2_high"],
        outcome_col="outcome",
        splits=loso,
    )
    assert len(cv_res["folds"]) == 3
    assert cv_res["oof_spearman_r"] > 0.7

    eq = subgroup_capture_equity(df, "m1", "outcome", "group", k=12)
    assert set(eq["group"]) == {"rural", "urban"}
