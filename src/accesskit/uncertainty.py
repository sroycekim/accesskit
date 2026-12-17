"""Uncertainty propagation, Empirical Bayes shrinkage, and selection stability."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

_Z_95 = 1.959963984540054
_VALID_CORR_MODES = {"independent", "empirical_copula"}
_VALID_WEIGHT_MODES = {"equal", "dirichlet", "leave_one_out"}
_VALID_MISSING_POLICIES = {"available_mean", "require_all", "common_core"}


def estimate_se_from_ci(ci_low: pd.Series | np.ndarray,
                        ci_high: pd.Series | np.ndarray,
                        z: float = _Z_95) -> pd.Series:
    """Recover standard error from symmetric 95% confidence limits.

    Invalid, missing, or inverted bounds (``ci_high < ci_low``) yield ``NaN``.
    """
    lo = pd.to_numeric(pd.Series(ci_low), errors="coerce")
    hi = pd.to_numeric(pd.Series(ci_high), errors="coerce")
    valid = lo.notna() & hi.notna() & (hi >= lo) & (z > 0)
    se = pd.Series(np.nan, index=lo.index, dtype=float)
    se.loc[valid] = (hi.loc[valid] - lo.loc[valid]) / (2.0 * z)
    return se


def _eb_group_shrink(vals: np.ndarray, ses: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """DerSimonian-Laird Empirical Bayes normal-normal shrinkage."""
    n = len(vals)
    eb_mean = np.full(n, np.nan, dtype=float)
    eb_se = np.full(n, np.nan, dtype=float)
    shrink_w = np.full(n, np.nan, dtype=float)

    valid = np.isfinite(vals) & np.isfinite(ses) & (ses > 0)
    if valid.sum() == 0:
        return eb_mean, eb_se, shrink_w, float("nan"), float("nan")
    if valid.sum() == 1:
        idx = np.where(valid)[0][0]
        eb_mean[idx] = vals[idx]
        eb_se[idx] = ses[idx]
        shrink_w[idx] = 1.0
        return eb_mean, eb_se, shrink_w, float(vals[idx]), 0.0

    y = vals[valid]
    s2 = ses[valid] ** 2
    w_fe = 1.0 / s2
    mu_fe = float(np.sum(w_fe * y) / np.sum(w_fe))
    q_stat = float(np.sum(w_fe * ((y - mu_fe) ** 2)))
    df_k = len(y) - 1
    denom_c = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = max((q_stat - df_k) / denom_c, 0.0) if denom_c > 0 else 0.0

    w_re = 1.0 / (s2 + tau2) if tau2 > 0 else w_fe
    mu_re = float(np.sum(w_re * y) / np.sum(w_re))

    # Shrinkage weight B_i = tau2 / (tau2 + s_i^2); if tau2 == 0, B_i = 0 (all shrink to prior)
    if tau2 == 0.0:
        b = np.zeros_like(s2)
        post_var = np.full_like(s2, 1.0 / np.sum(w_fe))
    else:
        b = tau2 / (tau2 + s2)
        post_var = 1.0 / ((1.0 / s2) + (1.0 / tau2))

    eb_mean[valid] = b * y + (1.0 - b) * mu_re
    eb_se[valid] = np.sqrt(post_var)
    shrink_w[valid] = b
    return eb_mean, eb_se, shrink_w, mu_re, float(tau2)


def empirical_bayes_shrink(values: pd.Series | np.ndarray,
                           se: pd.Series | np.ndarray,
                           groups: pd.Series | np.ndarray | None = None) -> pd.DataFrame:
    """Empirical Bayes precision-weighted shrinkage toward prior mean.

    Implements DerSimonian-Laird between-area variance ``tau2`` and shrinks
    high-SE small-area estimates toward the prior mean (globally or within each
    ``group``). Returns ``eb_mean``, ``eb_se``, ``shrinkage_weight``,
    ``prior_mean``, and ``tau2``.
    """
    val_s = pd.to_numeric(pd.Series(values), errors="coerce")
    se_s = pd.to_numeric(pd.Series(se), errors="coerce")
    out = pd.DataFrame(index=val_s.index)
    out["eb_mean"] = np.nan
    out["eb_se"] = np.nan
    out["shrinkage_weight"] = np.nan
    out["prior_mean"] = np.nan
    out["tau2"] = np.nan

    if groups is None:
        m, s, w, mu, t2 = _eb_group_shrink(val_s.to_numpy(dtype=float),
                                            se_s.to_numpy(dtype=float))
        out["eb_mean"] = m
        out["eb_se"] = s
        out["shrinkage_weight"] = w
        out["prior_mean"] = mu
        out["tau2"] = t2
        return out

    grp_s = pd.Series(groups, index=val_s.index)
    for _, idx in grp_s.groupby(grp_s, dropna=False).groups.items():
        pos = val_s.index.get_indexer(idx)
        m, s, w, mu, t2 = _eb_group_shrink(
            val_s.iloc[pos].to_numpy(dtype=float),
            se_s.iloc[pos].to_numpy(dtype=float),
        )
        out.iloc[pos, out.columns.get_loc("eb_mean")] = m
        out.iloc[pos, out.columns.get_loc("eb_se")] = s
        out.iloc[pos, out.columns.get_loc("shrinkage_weight")] = w
        out.iloc[pos, out.columns.get_loc("prior_mean")] = mu
        out.iloc[pos, out.columns.get_loc("tau2")] = t2
    return out


def top_k_stability_metrics(selected_a, selected_b) -> dict[str, float]:
    """Jaccard similarity, overlap count, and turnover rate between two ID sets."""
    a = set(selected_a)
    b = set(selected_b)
    union = a | b
    overlap = len(a & b)
    jaccard = overlap / len(union) if union else 1.0
    return {
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "overlap": int(overlap),
        "jaccard": float(jaccard),
        "turnover_rate": float(1.0 - jaccard),
    }


def _col_percentiles(mat: np.ndarray) -> np.ndarray:
    """Compute column-wise pandas-equivalent average percentile ranks (0..1], preserving NaN."""
    n_rows, n_cols = mat.shape
    out = np.full_like(mat, np.nan, dtype=float)
    for j in range(n_cols):
        col = mat[:, j]
        valid = np.isfinite(col)
        cnt = int(valid.sum())
        if cnt > 0:
            out[valid, j] = rankdata(col[valid], method="average") / cnt
    return out


def _simulate_ranks(
    means: np.ndarray,
    ses: np.ndarray,
    weights_mat: np.ndarray,
    directions: np.ndarray,
    bounds: tuple[float, float],
    corr_chol: np.ndarray | None,
    rng: np.random.Generator,
    missing_policy: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Run vectorized/batched Monte Carlo composite scoring and ranking."""
    n_rows, n_cols = means.shape
    n_sim = weights_mat.shape[0]
    valid_mask = np.isfinite(means)
    if missing_policy == "require_all":
        row_ok = valid_mask.all(axis=1)
    elif missing_policy == "common_core":
        col_ok = valid_mask.mean(axis=0) >= 0.99
        if not col_ok.any():
            col_ok = np.ones(n_cols, dtype=bool)
        means = means[:, col_ok]
        ses = ses[:, col_ok]
        weights_mat = weights_mat[:, col_ok]
        directions = directions[col_ok]
        if corr_chol is not None:
            corr_chol = np.linalg.cholesky(
                np.corrcoef(np.nan_to_num(means, nan=0.0), rowvar=False)
                if means.shape[1] > 1 else np.eye(1)
            )
        valid_mask = np.isfinite(means)
        row_ok = valid_mask.any(axis=1)
        n_cols = means.shape[1]
    else:
        row_ok = valid_mask.any(axis=1)

    ranks = np.full((n_rows, n_sim), np.nan, dtype=float)
    scores = np.full((n_rows, n_sim), np.nan, dtype=float)
    lo_b, hi_b = bounds
    se_safe = np.where(np.isfinite(ses) & (ses > 0), ses, 0.0)

    for s in range(n_sim):
        if corr_chol is not None and n_cols > 1:
            z = rng.standard_normal((n_rows, n_cols)) @ corr_chol.T
        else:
            z = rng.standard_normal((n_rows, n_cols))
        draw = means + z * se_safe
        draw = np.where(valid_mask, np.clip(draw, lo_b, hi_b), np.nan)
        oriented = draw * directions[None, :]
        pcts = _col_percentiles(oriented)

        w = weights_mat[s]
        w_broad = np.where(valid_mask, w[None, :], 0.0)
        w_sum = w_broad.sum(axis=1)
        comp = np.full(n_rows, np.nan, dtype=float)
        ok = row_ok & (w_sum > 0)
        num = np.nansum(np.where(valid_mask, pcts, 0.0) * w_broad, axis=1)
        comp[ok] = (num[ok] / w_sum[ok]) * 100.0
        scores[:, s] = comp

        if ok.any():
            # Rank descending (1 = highest burden)
            r = rankdata(-comp[ok], method="min")
            ranks[ok, s] = r
    return ranks, scores


def monte_carlo_rank_stability(
    df: pd.DataFrame,
    value_cols: list[str],
    *,
    ci_low_cols: list[str] | None = None,
    ci_high_cols: list[str] | None = None,
    se_cols: list[str] | None = None,
    n_sim: int = 500,
    seed: int = 42,
    weight_mode: str = "equal",
    dirichlet_alpha: float = 10.0,
    corr_mode: str = "independent",
    missing_policy: str = "available_mean",
    top_k: tuple[int, ...] = (50, 100),
    top_pct: float = 0.10,
    id_col: str = "county_fips",
    higher_is_worse: list[bool] | None = None,
    bounds: tuple[float, float] = (0.0, 100.0),
) -> dict[str, object]:
    """Propagate input CI uncertainty and weight/missingness scenarios into ranks.

    When ``weight_mode == "equal"``, outputs ``inclusion_prob_k*`` /
    ``inclusion_prob_top10pct`` reflecting CI measurement uncertainty. When
    ``weight_mode`` is ``"dirichlet"`` or ``"leave_one_out"``, outputs
    ``scenario_selection_freq_*`` so arbitrary weight variations are never
    misinterpreted as calibrated probabilities.
    """
    if corr_mode not in _VALID_CORR_MODES:
        raise ValueError(f"unknown corr_mode: {corr_mode!r}")
    if weight_mode not in _VALID_WEIGHT_MODES:
        raise ValueError(f"unknown weight_mode: {weight_mode!r}")
    if missing_policy not in _VALID_MISSING_POLICIES:
        raise ValueError(f"unknown missing_policy: {missing_policy!r}")
    if n_sim < 10:
        raise ValueError(f"n_sim must be >= 10, got {n_sim!r}")

    n_rows = len(df)
    n_cols = len(value_cols)
    means = df[value_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    if se_cols is not None:
        ses = df[se_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    elif ci_low_cols is not None and ci_high_cols is not None:
        ses = np.column_stack([
            estimate_se_from_ci(df[lo], df[hi]).to_numpy(dtype=float)
            for lo, hi in zip(ci_low_cols, ci_high_cols)
        ])
    else:
        ses = np.zeros_like(means)

    directions = (
        np.array([1.0 if h else -1.0 for h in higher_is_worse], dtype=float)
        if higher_is_worse is not None else np.ones(n_cols, dtype=float)
    )

    corr_chol = None
    if corr_mode == "empirical_copula" and n_cols > 1:
        corr_df = df[value_cols].apply(pd.to_numeric, errors="coerce").corr(method="spearman")
        cmat = corr_df.fillna(0.0).to_numpy(dtype=float, copy=True)
        np.fill_diagonal(cmat, 1.0)
        # Ensure positive semi-definite
        eigvals, eigvecs = np.linalg.eigh(cmat)
        eigvals = np.maximum(eigvals, 1e-6)
        cmat_psd = (eigvecs * eigvals) @ eigvecs.T
        d = np.sqrt(np.diag(cmat_psd))
        cmat_psd = cmat_psd / np.outer(d, d)
        corr_chol = np.linalg.cholesky(cmat_psd)

    rng = np.random.default_rng(seed)
    if weight_mode == "equal":
        w_mat = np.full((n_sim, n_cols), 1.0 / n_cols, dtype=float)
        freq_prefix = "inclusion_prob"
    elif weight_mode == "dirichlet":
        w_mat = rng.dirichlet(np.full(n_cols, dirichlet_alpha), size=n_sim)
        freq_prefix = "scenario_selection_freq"
    else:  # leave_one_out
        w_mat = np.zeros((n_sim, n_cols), dtype=float)
        for s in range(n_sim):
            drop_j = s % n_cols
            w_mat[s, :] = 1.0
            w_mat[s, drop_j] = 0.0
            if w_mat[s].sum() > 0:
                w_mat[s] /= w_mat[s].sum()
        freq_prefix = "scenario_selection_freq"

    ranks, scores = _simulate_ranks(
        means, ses, w_mat, directions, bounds, corr_chol, rng, missing_policy)

    valid_counts = np.isfinite(ranks).sum(axis=0)
    top10_k = np.maximum(np.ceil(valid_counts * top_pct).astype(int), 1)

    out = pd.DataFrame(index=df.index)
    if id_col in df.columns:
        out[id_col] = df[id_col].values
    out["n_components_available"] = np.isfinite(means).sum(axis=1).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out["score_median"] = np.nanmedian(scores, axis=1)
        out["rank_median"] = np.nanmedian(ranks, axis=1)
        out["rank_ci_low"] = np.nanpercentile(ranks, 2.5, axis=1)
        out["rank_ci_high"] = np.nanpercentile(ranks, 97.5, axis=1)
        out["rank_iqr"] = (
            np.nanpercentile(ranks, 75.0, axis=1) - np.nanpercentile(ranks, 25.0, axis=1)
        )

    for k in top_k:
        col_name = f"{freq_prefix}_k{k}"
        sel_k = ranks <= k
        out[col_name] = np.mean(sel_k, axis=1)

    sel_pct = ranks <= top10_k[None, :]
    p_top = np.mean(sel_pct, axis=1)
    out[f"{freq_prefix}_top10pct"] = p_top
    out["mc_se_top10pct"] = np.sqrt(p_top * (1.0 - p_top) / n_sim)

    # Driver attribution (CI vs Dirichlet-weight vs Leave-one-out IQR)
    diag_n = min(max(40, n_sim // 4), 100)
    rng_diag = np.random.default_rng(seed + 101)
    r_ci, _ = _simulate_ranks(
        means, ses, np.full((diag_n, n_cols), 1.0 / n_cols),
        directions, bounds, None, rng_diag, missing_policy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        iqr_ci = np.nanpercentile(r_ci, 75.0, axis=1) - np.nanpercentile(r_ci, 25.0, axis=1)

        w_dir = rng_diag.dirichlet(np.full(n_cols, dirichlet_alpha), size=diag_n)
        r_wt, _ = _simulate_ranks(
            means, np.zeros_like(ses), w_dir,
            directions, bounds, None, rng_diag, missing_policy)
        iqr_wt = np.nanpercentile(r_wt, 75.0, axis=1) - np.nanpercentile(r_wt, 25.0, axis=1)

        w_loo = np.ones((n_cols, n_cols), dtype=float)
        for j in range(n_cols):
            w_loo[j, j] = 0.0
        r_loo, _ = _simulate_ranks(
            means, np.zeros_like(ses), w_loo,
            directions, bounds, None, rng_diag, missing_policy)
        iqr_loo = np.nanpercentile(r_loo, 75.0, axis=1) - np.nanpercentile(r_loo, 25.0, axis=1)

    out["iqr_ci_only"] = iqr_ci
    out["iqr_weight_only"] = iqr_wt
    out["iqr_loo_only"] = iqr_loo
    driver_stack = np.column_stack([
        np.nan_to_num(iqr_ci, nan=-1.0),
        np.nan_to_num(iqr_wt, nan=-1.0),
        np.nan_to_num(iqr_loo, nan=-1.0),
    ])
    driver_names = np.array(["ci_uncertainty", "weight_sensitivity", "indicator_leave_one_out"])
    has_any = driver_stack.max(axis=1) > 0
    out["primary_instability_driver"] = np.where(
        has_any, driver_names[driver_stack.argmax(axis=1)], "stable_zero_iqr"
    )

    # Convergence check: first 100 draws (or half) vs full n_sim
    smoke_n = min(100, n_sim // 2)
    p_smoke = np.mean(sel_pct[:, :smoke_n], axis=1)
    max_conv_diff = float(np.max(np.abs(p_top - p_smoke)))
    mean_conv_diff = float(np.mean(np.abs(p_top - p_smoke)))

    summary = {
        "n_counties": int(n_rows),
        "n_sim": int(n_sim),
        "seed": int(seed),
        "weight_mode": weight_mode,
        "corr_mode": corr_mode,
        "missing_policy": missing_policy,
        "median_rank_iqr": float(np.nanmedian(out["rank_iqr"])),
        "mean_mc_se_top10pct": float(np.mean(out["mc_se_top10pct"])),
        "max_mc_se_top10pct": float(np.max(out["mc_se_top10pct"])),
        "smoke_n": int(smoke_n),
        "convergence_mean_abs_diff": mean_conv_diff,
        "convergence_max_abs_diff": max_conv_diff,
    }
    return {"counties": out, "summary": summary, "ranks": ranks, "scores": scores}
