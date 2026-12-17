"""External outcome capture, Benjamini-Hochberg FDR, and spatial/state CV."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.cluster import KMeans

from .public_data import select_top_k
from .uncertainty import empirical_bayes_shrink, estimate_se_from_ci


def benjamini_hochberg(p_values: np.ndarray | list[float]) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted q-values, preserving NaN."""
    p = np.asarray(p_values, dtype=float)
    q = np.full_like(p, np.nan, dtype=float)
    valid = np.isfinite(p)
    m = int(valid.sum())
    if m == 0:
        return q
    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * m / np.arange(1, m + 1, dtype=float)
    # Enforce monotonicity from largest to smallest
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out_v = np.empty_like(pv)
    out_v[order] = adj
    q[valid] = out_v
    return q


def evaluate_external_capture(
    df: pd.DataFrame,
    score_col: str,
    outcome_col: str,
    k_list: tuple[int, ...] = (50, 100),
    top_pct: float | None = 0.10,
    *,
    higher_score_is_worse: bool = True,
    higher_outcome_is_worse: bool = True,
    boundary_policy: str = "include_ties",
    id_col: str = "county_fips",
) -> pd.DataFrame:
    """Evaluate how well a screening score captures an independent external outcome."""
    work = df[[id_col, score_col, outcome_col]].copy()
    work[score_col] = pd.to_numeric(work[score_col], errors="coerce")
    work[outcome_col] = pd.to_numeric(work[outcome_col], errors="coerce")
    work = work.dropna(subset=[score_col, outcome_col]).reset_index(drop=True)
    if work.empty:
        return pd.DataFrame()

    out_orient = work[outcome_col] if higher_outcome_is_worse else -work[outcome_col]
    score_orient = work[score_col] if higher_score_is_worse else -work[score_col]
    rho, p_rho = spearmanr(score_orient, out_orient)
    tau, _ = kendalltau(score_orient, out_orient)

    n = len(work)
    mean_all = float(work[outcome_col].mean())
    pct_ref = 0.10 if top_pct is None else top_pct
    ext_k = max(int(np.ceil(n * pct_ref)), 1)
    ext_top = select_top_k(
        work, ext_k, score_col=outcome_col, id_col=id_col,
        boundary_policy="include_ties", higher_is_worse=higher_outcome_is_worse,
    )
    ext_top_ids = set(ext_top[id_col])

    budgets = [(f"k{k}", k) for k in k_list]
    if top_pct is not None:
        budgets.append((f"top{int(round(top_pct * 100))}pct", ext_k))

    rows = []
    for label, k in budgets:
        sel = select_top_k(
            work, k, score_col=score_col, id_col=id_col,
            boundary_policy=boundary_policy, higher_is_worse=higher_score_is_worse,
        )
        sel_ids = set(sel[id_col])
        mean_sel = float(sel[outcome_col].mean()) if len(sel) else float("nan")
        if higher_outcome_is_worse:
            enrichment = mean_sel / mean_all if mean_all != 0 else float("nan")
        else:
            # Lower outcome value (e.g. PCP supply) means worse deficit; report inverse ratio
            enrichment = mean_all / mean_sel if mean_sel != 0 else float("nan")
        ext_recall = len(sel_ids & ext_top_ids) / max(len(ext_top_ids), 1)
        rows.append({
            "budget": label,
            "k_target": int(k),
            "n_evaluated": int(n),
            "selected_n": int(len(sel)),
            "mean_outcome_selected": mean_sel,
            "mean_outcome_all": mean_all,
            "enrichment_ratio": float(enrichment),
            "external_topk_recall": float(ext_recall),
            "spearman_r": float(rho),
            "kendall_tau": float(tau),
            "p_value": float(p_rho),
        })
    return pd.DataFrame(rows)


def leave_one_state_out_splits(states: pd.Series | np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate (train_idx, test_idx) splits leaving out one state at a time."""
    st = pd.Series(states).reset_index(drop=True)
    splits = []
    all_idx = np.arange(len(st))
    for val in st.dropna().unique():
        te_mask = (st == val).to_numpy()
        tr_idx = all_idx[~te_mask]
        te_idx = all_idx[te_mask]
        if len(tr_idx) > 0 and len(te_idx) > 0:
            splits.append((tr_idx, te_idx))
    return splits


def spatial_block_cv_splits(lat: pd.Series | np.ndarray,
                            lon: pd.Series | np.ndarray,
                            n_splits: int = 5,
                            seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate spatially blocked CV folds via KMeans clustering on standardized coordinates."""
    la = pd.to_numeric(pd.Series(lat), errors="coerce").to_numpy(dtype=float)
    lo = pd.to_numeric(pd.Series(lon), errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(la) & np.isfinite(lo)
    coords = np.column_stack([la[valid], lo[valid]])
    coords_std = (coords - coords.mean(axis=0)) / np.maximum(coords.std(axis=0), 1e-6)
    km = KMeans(n_clusters=n_splits, random_state=seed, n_init=10)
    labels = np.full(len(la), -1, dtype=int)
    labels[valid] = km.fit_predict(coords_std)
    all_idx = np.arange(len(la))
    splits = []
    for k in range(n_splits):
        te = all_idx[labels == k]
        tr = all_idx[(labels != k) & (labels >= 0)]
        if len(tr) > 0 and len(te) > 0:
            splits.append((tr, te))
    return splits


def cross_validate_eb_composite(
    df: pd.DataFrame,
    *,
    measure_cols: list[str],
    ci_low_cols: list[str],
    ci_high_cols: list[str],
    outcome_col: str,
    splits: Iterable[tuple[np.ndarray, np.ndarray]],
    extra_cols: list[str] | None = None,
    higher_outcome_is_worse: bool = True,
) -> dict[str, object]:
    """Cross-validate EB shrinkage + percentile scaling with zero train/test leakage.

    Training fold parameters (EB ``prior_mean``, ``tau2``, and empirical CDF
    reference values) are fitted exclusively on ``train_idx`` and applied to
    ``test_idx``.
    """
    extra_cols = extra_cols or []
    oof_scores = np.full(len(df), np.nan, dtype=float)
    fold_rows = []

    for fold_id, (tr_idx, te_idx) in enumerate(splits):
        tr = df.iloc[tr_idx]
        te = df.iloc[te_idx]
        te_pcts = []
        for mcol, lcol, hcol in zip(measure_cols, ci_low_cols, ci_high_cols):
            tr_vals = pd.to_numeric(tr[mcol], errors="coerce")
            tr_se = estimate_se_from_ci(tr[lcol], tr[hcol])
            eb_tr = empirical_bayes_shrink(tr_vals, tr_se)
            prior_mean = float(eb_tr["prior_mean"].dropna().iloc[0])
            tau2 = float(eb_tr["tau2"].dropna().iloc[0])

            te_vals = pd.to_numeric(te[mcol], errors="coerce")
            te_se = estimate_se_from_ci(te[lcol], te[hcol])
            s2 = te_se ** 2
            if tau2 > 0:
                b = tau2 / (tau2 + s2)
                te_eb = b * te_vals + (1.0 - b) * prior_mean
            else:
                te_eb = pd.Series(prior_mean, index=te_vals.index, dtype=float)
                te_eb = te_eb.where(te_vals.notna(), np.nan)

            ref_sorted = np.sort(eb_tr["eb_mean"].dropna().to_numpy(dtype=float))
            te_arr = te_eb.to_numpy(dtype=float)
            pct = np.full(len(te_arr), np.nan, dtype=float)
            valid = np.isfinite(te_arr) & (len(ref_sorted) > 0)
            if valid.any():
                # Empirical CDF relative to training fold only
                pct[valid] = np.searchsorted(ref_sorted, te_arr[valid], side="right") / len(ref_sorted)
            te_pcts.append(pct)

        for ecol in extra_cols:
            tr_e = pd.to_numeric(tr[ecol], errors="coerce").dropna().to_numpy(dtype=float)
            ref_e = np.sort(tr_e)
            te_e = pd.to_numeric(te[ecol], errors="coerce").to_numpy(dtype=float)
            pct = np.full(len(te_e), np.nan, dtype=float)
            valid = np.isfinite(te_e) & (len(ref_e) > 0)
            if valid.any():
                pct[valid] = np.searchsorted(ref_e, te_e[valid], side="right") / len(ref_e)
            te_pcts.append(pct)

        stacked = np.column_stack(te_pcts)
        valid_counts = np.isfinite(stacked).sum(axis=1)
        fold_score = np.where(valid_counts > 0, np.nanmean(stacked, axis=1) * 100.0, np.nan)
        oof_scores[te_idx] = fold_score

        y_te = pd.to_numeric(te[outcome_col], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(fold_score) & np.isfinite(y_te)
        if ok.sum() >= 5:
            y_orient = y_te[ok] if higher_outcome_is_worse else -y_te[ok]
            rho, pval = spearmanr(fold_score[ok], y_orient)
        else:
            rho, pval = float("nan"), float("nan")
        fold_rows.append({
            "fold": fold_id,
            "n_train": int(len(tr_idx)),
            "n_test": int(len(te_idx)),
            "n_eval": int(ok.sum()),
            "spearman_r": float(rho),
            "p_value": float(pval),
        })

    y_all = pd.to_numeric(df[outcome_col], errors="coerce").to_numpy(dtype=float)
    ok_all = np.isfinite(oof_scores) & np.isfinite(y_all)
    y_all_orient = y_all[ok_all] if higher_outcome_is_worse else -y_all[ok_all]
    oof_rho, oof_p = spearmanr(oof_scores[ok_all], y_all_orient) if ok_all.sum() >= 5 else (np.nan, np.nan)
    return {
        "folds": pd.DataFrame(fold_rows),
        "oof_scores": oof_scores,
        "oof_spearman_r": float(oof_rho),
        "oof_p_value": float(oof_p),
    }


def subgroup_capture_equity(
    df: pd.DataFrame,
    score_col: str,
    outcome_col: str,
    group_col: str,
    k: int,
    *,
    higher_score_is_worse: bool = True,
    higher_outcome_is_worse: bool = True,
    id_col: str = "county_fips",
) -> pd.DataFrame:
    """Compare selection rates and external capture across subgroups at budget ``k``."""
    work = df[[id_col, score_col, outcome_col, group_col]].dropna(
        subset=[score_col, outcome_col, group_col]
    ).copy()
    sel = select_top_k(
        work, k, score_col=score_col, id_col=id_col,
        boundary_policy="include_ties", higher_is_worse=higher_score_is_worse,
    )
    sel_ids = set(sel[id_col])
    ext_k = max(int(np.ceil(len(work) * 0.10)), 1)
    ext_top = select_top_k(
        work, ext_k, score_col=outcome_col, id_col=id_col,
        boundary_policy="include_ties", higher_is_worse=higher_outcome_is_worse,
    )
    ext_ids = set(ext_top[id_col])

    work["_selected"] = work[id_col].isin(sel_ids)
    work["_ext_high"] = work[id_col].isin(ext_ids)
    rows = []
    for grp, sub in work.groupby(group_col, sort=True):
        n_ext = int(sub["_ext_high"].sum())
        captured_ext = int((sub["_selected"] & sub["_ext_high"]).sum())
        rows.append({
            "group": grp,
            "n_counties": int(len(sub)),
            "n_selected": int(sub["_selected"].sum()),
            "selection_rate": float(sub["_selected"].mean()),
            "n_external_high_burden": n_ext,
            "external_capture_recall": float(captured_ext / n_ext) if n_ext else np.nan,
            "mean_outcome_all": float(sub[outcome_col].mean()),
            "mean_outcome_selected": float(sub.loc[sub["_selected"], outcome_col].mean()) if sub["_selected"].any() else np.nan,
        })
    return pd.DataFrame(rows)
