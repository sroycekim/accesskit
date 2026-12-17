"""Constrained and uncertainty-penalized resource-allocation scenarios.

Note: Without empirically validated intervention costs and causal effect sizes,
this module models stylized budget-allocation scenarios (not clinical efficacy).
"""

from __future__ import annotations

import time
from typing import Mapping

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

_VALID_METHODS = {"greedy_rank", "cost_benefit", "exact_milp", "robust_milp"}


def _evaluate_selection(
    work: pd.DataFrame,
    selected_mask: np.ndarray,
    budget: float,
    need: np.ndarray,
    cost: np.ndarray,
    penalized: np.ndarray,
    group_col: str | None,
    min_group_budget_share: Mapping[str, float] | None,
    max_selected: int | None,
) -> dict[str, object]:
    sel_cost = float(cost[selected_mask].sum())
    violations = 0
    if sel_cost > budget + 1e-9:
        violations += 1
    if max_selected is not None and int(selected_mask.sum()) > max_selected:
        violations += 1

    group_shares: dict[str, float] = {}
    if group_col is not None and group_col in work.columns:
        grp_vals = work[group_col].astype(str).to_numpy()
        for g in sorted(set(grp_vals)):
            g_cost = float(cost[selected_mask & (grp_vals == g)].sum())
            group_shares[g] = g_cost / sel_cost if sel_cost > 0 else 0.0
        if min_group_budget_share:
            for g, req in min_group_budget_share.items():
                if sel_cost == 0 or group_shares.get(str(g), 0.0) < req - 1e-9:
                    violations += 1

    return {
        "selected_df": work.loc[selected_mask].copy().reset_index(drop=True),
        "n_selected": int(selected_mask.sum()),
        "objective_raw": float(need[selected_mask].sum()),
        "objective_penalized": float(penalized[selected_mask].sum()),
        "total_cost": sel_cost,
        "budget_utilization": float(sel_cost / budget) if budget > 0 else 0.0,
        "constraint_violations": int(violations),
        "group_budget_shares": group_shares,
    }


def allocate_resources(
    df: pd.DataFrame,
    *,
    budget: float,
    need_col: str,
    cost_col: str,
    uncertainty_col: str | None = None,
    method: str = "exact_milp",
    uncertainty_penalty: float = 0.0,
    group_col: str | None = None,
    min_group_budget_share: Mapping[str, float] | None = None,
    max_selected: int | None = None,
    id_col: str = "county_fips",
) -> dict[str, object]:
    """Allocate discrete county outreach budgets under cost and equity constraints.

    Methods:
    - ``"greedy_rank"``: sort by descending penalized need, pick while budget allows.
    - ``"cost_benefit"``: sort by descending penalized need / cost ratio.
    - ``"exact_milp"``: exact binary knapsack MILP maximizing ``need`` (``lambda=0``).
    - ``"robust_milp"``: exact binary MILP maximizing ``need - uncertainty_penalty * uncertainty``.
    """
    t0 = time.perf_counter()
    if method not in _VALID_METHODS:
        raise ValueError(f"unknown allocation method: {method!r}")
    if budget < 0:
        raise ValueError(f"budget must be non-negative, got {budget!r}")

    work = df.copy()
    work[need_col] = pd.to_numeric(work[need_col], errors="coerce")
    work[cost_col] = pd.to_numeric(work[cost_col], errors="coerce")
    work = work.dropna(subset=[need_col, cost_col]).copy()
    work = work[work[cost_col] > 0].reset_index(drop=True)
    if id_col in work.columns:
        work = work.sort_values(id_col, kind="mergesort").reset_index(drop=True)

    n = len(work)
    need = work[need_col].to_numpy(dtype=float)
    cost = work[cost_col].to_numpy(dtype=float)
    if uncertainty_col is not None and uncertainty_col in work.columns:
        unc = pd.to_numeric(work[uncertainty_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    else:
        unc = np.zeros(n, dtype=float)
    lam = 0.0 if method == "exact_milp" else float(uncertainty_penalty)
    penalized = need - lam * unc

    empty_mask = np.zeros(n, dtype=bool)
    if n == 0 or budget == 0:
        out = _evaluate_selection(
            work, empty_mask, budget, need, cost, penalized,
            group_col, min_group_budget_share, max_selected,
        )
        out["status"] = "infeasible" if min_group_budget_share else "optimal"
        out["optimality_gap"] = 0.0
        out["runtime_seconds"] = round(time.perf_counter() - t0, 4)
        return out

    if method in ("greedy_rank", "cost_benefit"):
        key = penalized if method == "greedy_rank" else (penalized / cost)
        order = np.argsort(-key, kind="mergesort")
        mask = np.zeros(n, dtype=bool)
        rem = float(budget)
        cnt = 0
        for idx in order:
            if penalized[idx] <= 0:
                continue
            if cost[idx] <= rem + 1e-12 and (max_selected is None or cnt < max_selected):
                mask[idx] = True
                rem -= cost[idx]
                cnt += 1
        out = _evaluate_selection(
            work, mask, budget, need, cost, penalized,
            group_col, min_group_budget_share, max_selected,
        )
        out["status"] = "heuristic"
        out["optimality_gap"] = None
        out["runtime_seconds"] = round(time.perf_counter() - t0, 4)
        return out

    # MILP formulation: minimize -penalized @ x
    constraints = [LinearConstraint(cost.reshape(1, -1), -np.inf, budget)]
    if max_selected is not None:
        constraints.append(LinearConstraint(np.ones((1, n)), -np.inf, float(max_selected)))

    if min_group_budget_share:
        if group_col is None or group_col not in work.columns:
            raise ValueError("group_col must exist when min_group_budget_share is specified")
        grp_vals = work[group_col].astype(str).to_numpy()
        for g, req in min_group_budget_share.items():
            g_mask = (grp_vals == str(g)).astype(float)
            if req > 0:
                # Require non-empty feasible selection in group g when share > 0
                if not ((grp_vals == str(g)) & (cost <= budget + 1e-9)).any():
                    out = _evaluate_selection(
                        work, empty_mask, budget, need, cost, penalized,
                        group_col, min_group_budget_share, max_selected,
                    )
                    out["status"] = "infeasible"
                    out["optimality_gap"] = None
                    out["runtime_seconds"] = round(time.perf_counter() - t0, 4)
                    return out
                constraints.append(LinearConstraint(g_mask.reshape(1, -1), 1.0, np.inf))
            # sum_{i in g} (1 - req)*c_i x_i - sum_{i not in g} req*c_i x_i >= 0
            row = np.where(grp_vals == str(g), (1.0 - req) * cost, -req * cost)
            constraints.append(LinearConstraint(row.reshape(1, -1), 0.0, np.inf))

    res = milp(
        c=-penalized,
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(0.0, 1.0),
        constraints=constraints,
    )
    if not res.success or res.x is None:
        out = _evaluate_selection(
            work, empty_mask, budget, need, cost, penalized,
            group_col, min_group_budget_share, max_selected,
        )
        out["status"] = "infeasible"
        out["optimality_gap"] = None
        out["runtime_seconds"] = round(time.perf_counter() - t0, 4)
        return out

    mask = res.x > 0.5
    out = _evaluate_selection(
        work, mask, budget, need, cost, penalized,
        group_col, min_group_budget_share, max_selected,
    )
    out["status"] = "optimal"
    # HiGHS returns exact integer optimum; report mip_gap if provided else 0.0
    mip_gap = float(getattr(res, "mip_gap", 0.0) or 0.0)
    out["optimality_gap"] = mip_gap
    out["runtime_seconds"] = round(time.perf_counter() - t0, 4)
    return out


def exhaustive_optimal_allocation(
    df: pd.DataFrame,
    *,
    budget: float,
    need_col: str,
    cost_col: str,
    uncertainty_col: str | None = None,
    uncertainty_penalty: float = 0.0,
    group_col: str | None = None,
    min_group_budget_share: Mapping[str, float] | None = None,
    max_selected: int | None = None,
    id_col: str = "county_fips",
) -> dict[str, object]:
    """Brute-force exact solver for small instances (N <= 18) to verify MILP."""
    if len(df) > 18:
        raise ValueError("exhaustive_optimal_allocation supports N <= 18")
    work = df.copy().reset_index(drop=True)
    if id_col in work.columns:
        work = work.sort_values(id_col, kind="mergesort").reset_index(drop=True)
    n = len(work)
    need = pd.to_numeric(work[need_col], errors="coerce").to_numpy(dtype=float)
    cost = pd.to_numeric(work[cost_col], errors="coerce").to_numpy(dtype=float)
    unc = (
        pd.to_numeric(work[uncertainty_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if uncertainty_col and uncertainty_col in work.columns else np.zeros(n)
    )
    pen = need - float(uncertainty_penalty) * unc

    best_obj = -np.inf
    best_mask = np.zeros(n, dtype=bool)
    for bits in range(1 << n):
        mask = np.array([(bits >> i) & 1 for i in range(n)], dtype=bool)
        ev = _evaluate_selection(
            work, mask, budget, need, cost, pen,
            group_col, min_group_budget_share, max_selected,
        )
        if ev["constraint_violations"] == 0 and ev["objective_penalized"] > best_obj:
            best_obj = float(ev["objective_penalized"])
            best_mask = mask

    if best_obj == -np.inf:
        out = _evaluate_selection(
            work, np.zeros(n, dtype=bool), budget, need, cost, pen,
            group_col, min_group_budget_share, max_selected,
        )
        out["status"] = "infeasible"
        return out
    out = _evaluate_selection(
        work, best_mask, budget, need, cost, pen,
        group_col, min_group_budget_share, max_selected,
    )
    out["status"] = "optimal"
    return out
