"""Tests for constrained and uncertainty-penalized resource allocation scenarios."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def test_exact_and_robust_milp_match_exhaustive_ground_truth():
    from accesskit_health.allocation import allocate_resources, exhaustive_optimal_allocation

    rng = np.random.default_rng(101)
    n = 12
    df = pd.DataFrame({
        "county_fips": [f"06{i:03d}" for i in range(1, n + 1)],
        "need": rng.uniform(40, 95, n).round(2),
        "cost": rng.uniform(2, 10, n).round(2),
        "uncertainty": rng.uniform(1, 15, n).round(2),
        "group": np.where(np.arange(n) < 6, "rural", "urban"),
    })
    budget = 25.0

    # Exact MILP vs exhaustive optimum (lambda=0)
    ex0 = exhaustive_optimal_allocation(df, budget=budget, need_col="need", cost_col="cost")
    milp0 = allocate_resources(df, budget=budget, need_col="need", cost_col="cost", method="exact_milp")
    assert milp0["status"] == "optimal"
    assert milp0["constraint_violations"] == 0
    assert np.isclose(milp0["objective_raw"], ex0["objective_raw"], atol=1e-6)
    assert np.isclose(milp0["optimality_gap"], 0.0, atol=1e-6)

    # Greedy / cost_benefit heuristics cannot exceed exact MILP
    greedy = allocate_resources(df, budget=budget, need_col="need", cost_col="cost", method="greedy_rank")
    cb = allocate_resources(df, budget=budget, need_col="need", cost_col="cost", method="cost_benefit")
    assert greedy["status"] == "heuristic"
    assert cb["status"] == "heuristic"
    assert greedy["objective_raw"] <= milp0["objective_raw"] + 1e-6
    assert cb["objective_raw"] <= milp0["objective_raw"] + 1e-6

    # Robust MILP (lambda=1.5) vs exhaustive penalized optimum + group equity floor
    ex_rob = exhaustive_optimal_allocation(
        df, budget=budget, need_col="need", cost_col="cost",
        uncertainty_col="uncertainty", uncertainty_penalty=1.5,
        group_col="group", min_group_budget_share={"rural": 0.50},
    )
    rob = allocate_resources(
        df, budget=budget, need_col="need", cost_col="cost",
        uncertainty_col="uncertainty", method="robust_milp", uncertainty_penalty=1.5,
        group_col="group", min_group_budget_share={"rural": 0.50},
    )
    assert rob["status"] == "optimal"
    assert rob["constraint_violations"] == 0
    assert rob["group_budget_shares"]["rural"] >= 0.50 - 1e-6
    assert np.isclose(rob["objective_penalized"], ex_rob["objective_penalized"], atol=1e-6)


def test_uncertainty_penalty_monotonicity_and_infeasible_detection():
    from accesskit_health.allocation import allocate_resources

    # County 1: high need (90), high uncertainty (40), cost 5
    # County 2: slightly lower need (85), low uncertainty (2), cost 5
    df = pd.DataFrame([
        {"county_fips": "06001", "need": 90.0, "cost": 5.0, "uncertainty": 40.0, "group": "urban"},
        {"county_fips": "06003", "need": 85.0, "cost": 5.0, "uncertainty": 2.0, "group": "rural"},
    ])
    r_zero = allocate_resources(
        df, budget=5.0, need_col="need", cost_col="cost",
        uncertainty_col="uncertainty", method="robust_milp", uncertainty_penalty=0.0,
    )
    r_pen = allocate_resources(
        df, budget=5.0, need_col="need", cost_col="cost",
        uncertainty_col="uncertainty", method="robust_milp", uncertainty_penalty=1.0,
    )
    assert r_zero["selected_df"]["county_fips"].tolist() == ["06001"]
    assert r_pen["selected_df"]["county_fips"].tolist() == ["06003"]

    # Infeasible: rural floor 0.80 with budget 5.0 when only urban county fits or rural cost > budget
    df_inf = pd.DataFrame([
        {"county_fips": "06001", "need": 90.0, "cost": 4.0, "group": "urban"},
        {"county_fips": "06003", "need": 85.0, "cost": 10.0, "group": "rural"},
    ])
    inf_res = allocate_resources(
        df_inf, budget=5.0, need_col="need", cost_col="cost",
        group_col="group", min_group_budget_share={"rural": 0.50},
        method="exact_milp",
    )
    assert inf_res["status"] == "infeasible"
    assert inf_res["selected_df"].empty
