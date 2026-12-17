"""Multi-horizon trajectory forecasting, model explainability, and action playbooks.

Provides:
- ``project_county_trajectories``: Empirical-Bayes damped-trend projections at
  1-, 2-, 5-, and 10-year horizons with widening prediction intervals and
  counterfactual policy scenarios.
- ``backtest_trajectories``: Walk-forward historical hold-out backtest against
  multi-wave CDC PLACES releases.
- ``explain_county_drivers``: Exact additive percentile-rank attribution
  explaining why a county sits above or below benchmark (zero residual error).
- ``explain_predictive_model``: Hold-out gradient-boosted model predicting
  external clinical outcomes with permutation importance, local perturbation
  attributions, and partial dependence curves.
- ``recommend_county_actions``: Horizon-grouped interventions triggered by
  driver decomposition, trajectory regime, HRSA multi-discipline shortages, and
  CHR&R readiness guardrails (broadband, rurality, preventable hospitalizations).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from .uncertainty import empirical_bayes_shrink, estimate_se_from_ci

_Z_80 = 1.2815515655446004
_Z_95 = 1.959963984540054

DEFAULT_COMPONENT_META: dict[str, tuple[str, str]] = {
    "access2_pct": ("Uninsured Adults (18-64)", "Financial Access"),
    "lacktrpt_pct": ("Transportation Barriers", "Social / Mobility"),
    "foodinsecu_pct": ("Food Insecurity", "Social Needs (HRSN)"),
    "ghlth_pct": ("Fair or Poor Health", "Population Burden"),
    "hpsa_per_100k_raw": ("Primary Care HPSA Density", "Workforce Shortage"),
    "max_hpsa_score": ("Peak Primary Care HPSA Score", "Workforce Shortage"),
}

_WAVE_PROXY_WEIGHTS: tuple[tuple[str, bool], ...] = (
    ("access2_pct", True),   # higher -> higher burden
    ("ghlth_pct", True),     # higher -> higher burden
    ("diabetes_pct", True),  # higher -> higher burden
    ("checkup_pct", False),  # lower -> higher burden (inverted)
)


def _norm_fips(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.strip()
        .str.zfill(5)
    )


def _compute_wave_proxy_scores(history_panel: pd.DataFrame) -> pd.DataFrame:
    """Compute within-wave cross-sectional percentile proxy burden scores."""
    hp = history_panel.copy()
    hp["county_fips"] = _norm_fips(hp["county_fips"])
    hp["brfss_year"] = pd.to_numeric(hp["brfss_year"], errors="coerce")
    hp = hp[hp["brfss_year"].notna()].copy()

    def _score_wave(group: pd.DataFrame) -> pd.Series:
        comp_ranks = []
        for col, higher_is_worse in _WAVE_PROXY_WEIGHTS:
            if col not in group.columns:
                continue
            vals = pd.to_numeric(group[col], errors="coerce")
            if vals.notna().sum() < 2:
                continue
            pct = vals.rank(pct=True, na_option="keep") * 100.0
            comp_ranks.append(pct if higher_is_worse else 100.0 - pct)
        if not comp_ranks:
            return pd.Series(np.nan, index=group.index, dtype=float)
        return pd.concat(comp_ranks, axis=1).mean(axis=1, skipna=True)

    hp["_wave_proxy_score"] = np.nan
    for _yr, idx in hp.groupby("brfss_year", sort=False).groups.items():
        hp.loc[idx, "_wave_proxy_score"] = _score_wave(hp.loc[idx]).to_numpy()
    return hp


def _estimate_panel_slopes(
    history_panel: pd.DataFrame,
    state_map: dict[str, str],
) -> tuple[pd.DataFrame, float]:
    """Fit OLS burden slopes per county and shrink via Empirical Bayes."""
    hp = _compute_wave_proxy_scores(history_panel)
    rows = []
    step_changes: list[float] = []

    for fips, grp in hp.groupby("county_fips", sort=False):
        sub = grp[["brfss_year", "_wave_proxy_score"]].dropna().sort_values("brfss_year")
        n_w = len(sub)
        if n_w == 0:
            continue
        latest_yr = int(sub["brfss_year"].iloc[-1])
        if n_w == 1:
            rows.append(
                {
                    "county_fips": fips,
                    "state": state_map.get(fips, "US"),
                    "annual_slope_raw": np.nan,
                    "slope_se_raw": np.nan,
                    "n_history_waves": 1,
                    "latest_wave_year": latest_yr,
                }
            )
            continue

        t = sub["brfss_year"].to_numpy(dtype=float)
        y = sub["_wave_proxy_score"].to_numpy(dtype=float)
        dt = np.diff(t)
        dy = np.diff(y)
        valid_dt = dt > 0
        if valid_dt.any():
            step_changes.extend((dy[valid_dt] / np.sqrt(dt[valid_dt])).tolist())

        t_c = t - t.mean()
        sxx = float(np.sum(t_c ** 2))
        slope = float(np.sum(t_c * (y - y.mean())) / sxx) if sxx > 0 else 0.0
        if n_w >= 3 and sxx > 0:
            resid = y - (y.mean() + slope * t_c)
            s2 = float(np.sum(resid ** 2) / (n_w - 2))
            slope_se = float(np.sqrt(max(s2, 0.25) / sxx))
        else:
            # Two waves have zero residual degrees of freedom -> wider structural SE.
            slope_se = 1.6
        rows.append(
            {
                "county_fips": fips,
                "state": state_map.get(fips, "US"),
                "annual_slope_raw": slope,
                "slope_se_raw": max(slope_se, 0.35),
                "n_history_waves": n_w,
                "latest_wave_year": latest_yr,
            }
        )

    slope_df = pd.DataFrame(rows)
    if slope_df.empty:
        return slope_df, 1.5

    valid_mask = slope_df["annual_slope_raw"].notna() & slope_df["slope_se_raw"].notna()
    slope_df["annual_slope_eb"] = 0.0
    slope_df["slope_se_eb"] = 1.6
    if valid_mask.any():
        eb = empirical_bayes_shrink(
            slope_df.loc[valid_mask, "annual_slope_raw"],
            slope_df.loc[valid_mask, "slope_se_raw"],
            groups=slope_df.loc[valid_mask, "state"],
        )
        slope_df.loc[valid_mask, "annual_slope_eb"] = eb["eb_mean"].fillna(0.0).to_numpy()
        slope_df.loc[valid_mask, "slope_se_eb"] = eb["eb_se"].fillna(1.25).to_numpy()

    if step_changes:
        arr = np.asarray(step_changes, dtype=float)
        rms_sd = float(np.sqrt(np.mean(arr ** 2)))
        mad_sd = 1.4826 * float(np.median(np.abs(arr - np.median(arr))))
        sigma_rw = float(np.clip(max(mad_sd, rms_sd), 1.2, 10.0))
    else:
        sigma_rw = 1.8
    return slope_df, sigma_rw


def _estimate_meas_sigma(df: pd.DataFrame) -> pd.Series:
    """Derive baseline score-scale measurement sigma from PLACES 95% CIs."""
    se_parts = []
    for stem in ("access2", "lacktrpt", "foodinsecu", "ghlth"):
        lo_col, hi_col = f"{stem}_ci_low", f"{stem}_ci_high"
        if lo_col in df.columns and hi_col in df.columns:
            se = estimate_se_from_ci(df[lo_col], df[hi_col])
            # Convert percentage-point SE to percentile-score uncertainty conservatively.
            val = pd.to_numeric(df.get(f"{stem}_pct"), errors="coerce")
            iqr = float(val.quantile(0.75) - val.quantile(0.25)) if val.notna().sum() > 5 else 4.0
            scale = 50.0 / max(iqr, 2.5)
            se_parts.append((se * scale * 0.45).clip(0.5, 6.0))
    if not se_parts:
        return pd.Series(2.0, index=df.index, dtype=float)
    combined = pd.concat(se_parts, axis=1).mean(axis=1, skipna=True)
    return combined.fillna(2.0).clip(0.8, 6.0)


def _compute_counterfactual_shift(
    df: pd.DataFrame,
    policy_deltas: dict[str, float] | None,
) -> pd.Series:
    """Compute exact t=0 score shift from target shifts against empirical CDF."""
    if not policy_deltas:
        return pd.Series(0.0, index=df.index, dtype=float)

    comp_cols = [c for c in ("access2_pct", "lacktrpt_pct", "foodinsecu_pct", "ghlth_pct") if c in df.columns]
    if "hpsa_per_100k_raw" in df.columns:
        comp_cols.append("hpsa_per_100k_raw")
    elif "max_hpsa_score" in df.columns:
        comp_cols.append("max_hpsa_score")

    if not comp_cols:
        return pd.Series(0.0, index=df.index, dtype=float)

    base_ranks = []
    cf_ranks = []
    hpsa_scale = policy_deltas.get("hpsa_scale")

    for col in comp_cols:
        raw = pd.to_numeric(df[col], errors="coerce")
        valid_arr = np.sort(raw.dropna().to_numpy(dtype=float))
        if len(valid_arr) < 2:
            continue
        r_base = raw.rank(pct=True, na_option="keep") * 100.0

        cf_vals = raw.copy()
        if col in policy_deltas and policy_deltas[col] is not None:
            cf_vals = np.maximum(cf_vals + float(policy_deltas[col]), 0.0)
        elif col in ("hpsa_per_100k_raw", "max_hpsa_score") and hpsa_scale is not None:
            cf_vals = np.maximum(cf_vals * float(hpsa_scale), 0.0)

        r_cf = pd.Series(np.nan, index=df.index, dtype=float)
        mask = cf_vals.notna()
        if mask.any():
            vals = cf_vals.loc[mask].to_numpy(dtype=float)
            left = np.searchsorted(valid_arr, vals, side="left")
            right = np.searchsorted(valid_arr, vals, side="right")
            # Average position plus 1 matching pandas pct rank midpoint scaling.
            r_cf.loc[mask] = ((left + right + 1.0) / (2.0 * len(valid_arr))) * 100.0
            r_cf.loc[mask] = r_cf.loc[mask].clip(0.0, 100.0)

        base_ranks.append(r_base)
        cf_ranks.append(r_cf)

    if not base_ranks:
        return pd.Series(0.0, index=df.index, dtype=float)

    base_score = pd.concat(base_ranks, axis=1).mean(axis=1, skipna=True)
    cf_score = pd.concat(cf_ranks, axis=1).mean(axis=1, skipna=True)
    return (cf_score - base_score).fillna(0.0)


def _classify_regime(current_score: float, slope_eb: float) -> str:
    if not np.isfinite(current_score):
        return "Stabilizing / Lower Burden"
    if current_score >= 65.0 and slope_eb > 0.35:
        return "Accelerating Crisis"
    if current_score >= 65.0:
        return "Chronic High Burden"
    if slope_eb > 0.55:
        return "Emerging Watchlist"
    return "Stabilizing / Lower Burden"


def project_county_trajectories(
    current_df: pd.DataFrame,
    *,
    history_panel: pd.DataFrame | None = None,
    horizons: tuple[int, ...] = (1, 2, 5, 10),
    score_col: str = "access_burden_score_raw",
    damping: float = 0.82,
    policy_deltas: dict[str, float] | None = None,
    base_year: int = 2025,
) -> dict[str, pd.DataFrame]:
    """Project 1-, 2-, 5-, and 10-year damped Empirical-Bayes county trajectories.

    Uses multi-wave longitudinal indicator history when available (shrinking noisy
    county slopes toward their state/national prior) and falls back cleanly to a
    gentle mean-reversion prior when only cross-sectional data are supplied.
    """
    if not (0.0 < damping <= 1.0):
        raise ValueError(f"damping must be in (0, 1], got {damping!r}")

    df = current_df.copy()
    df["county_fips"] = _norm_fips(df["county_fips"])
    use_score_col = score_col if score_col in df.columns else "access_burden_score"
    df["_base_score"] = pd.to_numeric(df[use_score_col], errors="coerce")
    scope_mean = float(df["_base_score"].mean()) if df["_base_score"].notna().any() else 50.0

    state_map = dict(zip(df["county_fips"], df.get("state", pd.Series("US", index=df.index))))
    if history_panel is not None and len(history_panel):
        slope_df, sigma_rw = _estimate_panel_slopes(history_panel, state_map)
        df = df.merge(
            slope_df[
                [
                    "county_fips",
                    "annual_slope_raw",
                    "annual_slope_eb",
                    "slope_se_eb",
                    "n_history_waves",
                    "latest_wave_year",
                ]
            ],
            on="county_fips",
            how="left",
        )
    else:
        df["annual_slope_raw"] = np.nan
        df["annual_slope_eb"] = np.nan
        df["slope_se_eb"] = np.nan
        df["n_history_waves"] = 1
        df["latest_wave_year"] = base_year
        sigma_rw = 1.6

    # Gentle fallback slope for single-wave counties.
    fallback_slope = np.clip(-0.12 * ((df["_base_score"] - scope_mean) / 50.0), -0.35, 0.35)
    df["annual_slope_eb"] = df["annual_slope_eb"].fillna(fallback_slope).clip(-6.0, 6.0)
    df["slope_se_eb"] = df["slope_se_eb"].fillna(1.6).clip(0.25, 4.0)
    df["n_history_waves"] = df["n_history_waves"].fillna(1).astype(int)
    df["latest_wave_year"] = df["latest_wave_year"].fillna(base_year).astype(int)

    sigma_meas = _estimate_meas_sigma(df)
    policy_full_shift = _compute_counterfactual_shift(df, policy_deltas)

    clean_horizons = sorted({0, *[int(h) for h in horizons if int(h) >= 0]})
    traj_parts = []
    for h in clean_horizons:
        if h == 0:
            damp_sum = 0.0
            rw_var = 0.0
            ramp = 0.0
        else:
            damp_sum = float(sum(damping ** k for k in range(1, h + 1)))
            rw_var = (sigma_rw ** 2) * float(sum(damping ** (2 * (k - 1)) for k in range(1, h + 1)))
            ramp = float(min(1.0, 0.15 + 0.30 * h))

        proj = np.clip(df["_base_score"] + df["annual_slope_eb"] * damp_sum, 0.0, 100.0)
        sig_h = np.sqrt((sigma_meas ** 2) + ((damp_sum * df["slope_se_eb"]) ** 2) + rw_var)
        cf_score = np.clip(proj + ramp * policy_full_shift, 0.0, 100.0)

        part = pd.DataFrame(
            {
                "county_fips": df["county_fips"],
                "county": df.get("county", df["county_fips"]),
                "state": df.get("state", "US"),
                "horizon": h,
                "year": base_year + h,
                "baseline_score": df["_base_score"],
                "projected_score": proj,
                "ci80_low": np.clip(proj - _Z_80 * sig_h, 0.0, 100.0),
                "ci80_high": np.clip(proj + _Z_80 * sig_h, 0.0, 100.0),
                "ci95_low": np.clip(proj - _Z_95 * sig_h, 0.0, 100.0),
                "ci95_high": np.clip(proj + _Z_95 * sig_h, 0.0, 100.0),
                "counterfactual_score": cf_score,
                "policy_impact": cf_score - proj,
                "annual_slope_eb": df["annual_slope_eb"],
                "n_history_waves": df["n_history_waves"],
            }
        )
        traj_parts.append(part)

    trajectories = pd.concat(traj_parts, ignore_index=True)

    summary = pd.DataFrame(
        {
            "county_fips": df["county_fips"],
            "county": df.get("county", df["county_fips"]),
            "state": df.get("state", "US"),
            "population": pd.to_numeric(df.get("population", np.nan), errors="coerce"),
            "current_score": df["_base_score"],
            "annual_slope_raw": df["annual_slope_raw"],
            "annual_slope_eb": df["annual_slope_eb"],
            "n_history_waves": df["n_history_waves"],
            "latest_wave_year": df["latest_wave_year"],
        }
    )

    for h_target in (1, 2, 5, 10):
        sub_h = trajectories[trajectories["horizon"] == h_target]
        if len(sub_h):
            m = sub_h.set_index("county_fips")["projected_score"]
            summary[f"proj_{h_target}y"] = summary["county_fips"].map(m)
        else:
            summary[f"proj_{h_target}y"] = np.nan

    summary["delta_5y"] = summary["proj_5y"] - summary["current_score"]
    summary["delta_10y"] = summary["proj_10y"] - summary["current_score"]

    ten_h = trajectories[trajectories["horizon"] == 10]
    if len(ten_h):
        w10 = (ten_h["ci95_high"] - ten_h["ci95_low"]).set_axis(ten_h["county_fips"])
        cf10 = ten_h.set_index("county_fips")["counterfactual_score"]
        summary["ci95_width_10y"] = summary["county_fips"].map(w10)
        summary["counterfactual_10y"] = summary["county_fips"].map(cf10)
    else:
        summary["ci95_width_10y"] = np.nan
        summary["counterfactual_10y"] = np.nan

    summary["regime"] = [
        _classify_regime(float(c) if pd.notna(c) else np.nan, float(s) if pd.notna(s) else 0.0)
        for c, s in zip(summary["current_score"], summary["annual_slope_eb"])
    ]
    return {"trajectories": trajectories, "summary": summary}


def backtest_trajectories(
    history_panel: pd.DataFrame,
    *,
    holdout_years: int = 1,
    damping: float = 0.82,
) -> dict[str, object]:
    """Run a walk-forward temporal backtest on the longitudinal PLACES panel."""
    hp = _compute_wave_proxy_scores(history_panel)
    years = sorted(int(y) for y in hp["brfss_year"].dropna().unique())
    if len(years) <= holdout_years:
        raise ValueError("Need more historical waves than holdout_years for backtest.")

    test_year = years[-holdout_years]
    train_years = [y for y in years if y < test_year]
    horizon = test_year - train_years[-1]

    train_panel = hp[hp["brfss_year"].isin(train_years)].copy()
    last_train = train_panel[train_panel["brfss_year"] == train_years[-1]].copy()
    last_train = last_train.rename(columns={"_wave_proxy_score": "access_burden_score_raw"})

    proj = project_county_trajectories(
        last_train,
        history_panel=train_panel,
        horizons=(horizon,),
        score_col="access_burden_score_raw",
        damping=damping,
        base_year=train_years[-1],
    )["trajectories"]
    pred = proj[proj["horizon"] == horizon].copy()

    test_obs = hp[hp["brfss_year"] == test_year][["county_fips", "_wave_proxy_score"]].rename(
        columns={"_wave_proxy_score": "observed_score"}
    )
    eval_df = pred.merge(test_obs, on="county_fips", how="inner")
    eval_df = eval_df[eval_df["observed_score"].notna() & eval_df["projected_score"].notna()].copy()

    err = eval_df["observed_score"] - eval_df["projected_score"]
    naive_err = eval_df["observed_score"] - eval_df["baseline_score"]
    in80 = (eval_df["observed_score"] >= eval_df["ci80_low"]) & (eval_df["observed_score"] <= eval_df["ci80_high"])
    in95 = (eval_df["observed_score"] >= eval_df["ci95_low"]) & (eval_df["observed_score"] <= eval_df["ci95_high"])

    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "naive_persistence_mae": float(np.abs(naive_err).mean()),
        "coverage_80": float(in80.mean()),
        "coverage_95": float(in95.mean()),
        "n_counties": int(len(eval_df)),
        "train_years": train_years,
        "test_year": int(test_year),
        "eval_df": eval_df,
    }


def explain_county_drivers(
    df: pd.DataFrame,
    county_fips: str,
    *,
    component_cols: list[str] | None = None,
    component_labels: dict[str, tuple[str, str]] | None = None,
    reference: str = "median",
) -> dict[str, object]:
    """Compute exact additive component attributions for one county's composite score.

    Guarantees ``abs((base_score + sum(contribution)) - county_score) < 1e-9``.
    """
    if reference not in {"median", "mean"}:
        raise ValueError(f"reference must be 'median' or 'mean', got {reference!r}")

    work = df.copy()
    work["county_fips"] = _norm_fips(work["county_fips"])
    target_fips = str(county_fips).strip().zfill(5)
    matches = work[work["county_fips"] == target_fips]
    if matches.empty:
        raise KeyError(f"county_fips {target_fips!r} not found in DataFrame")
    target_row = matches.iloc[0]

    if component_cols is None:
        cols = [c for c in ("access2_pct", "lacktrpt_pct", "foodinsecu_pct", "ghlth_pct") if c in work.columns]
        if "hpsa_per_100k_raw" in work.columns:
            cols.append("hpsa_per_100k_raw")
        elif "max_hpsa_score" in work.columns:
            cols.append("max_hpsa_score")
    else:
        cols = [c for c in component_cols if c in work.columns]

    labels = component_labels or DEFAULT_COMPONENT_META
    avail_cols = [c for c in cols if pd.notna(pd.to_numeric(target_row[c], errors="coerce"))]
    if not avail_cols:
        raise ValueError(f"No non-null scoring components found for {target_fips}")

    weight = 1.0 / len(avail_cols)
    driver_rows = []
    base_score = 0.0
    county_score = 0.0

    for col in avail_cols:
        series = pd.to_numeric(work[col], errors="coerce")
        ranks = series.rank(pct=True, na_option="keep") * 100.0
        c_val = float(pd.to_numeric(target_row[col], errors="coerce"))
        c_rank = float(ranks.loc[matches.index[0]])
        ref_rank = float(ranks.median() if reference == "median" else ranks.mean())
        ref_val = float(series.median() if reference == "median" else series.mean())

        contrib = weight * (c_rank - ref_rank)
        base_score += weight * ref_rank
        county_score += weight * c_rank

        label, domain = labels.get(col, (col, "Indicator"))
        driver_rows.append(
            {
                "feature": col,
                "label": label,
                "domain": domain,
                "raw_value": c_val,
                "ref_value": ref_val,
                "percentile": c_rank,
                "contribution": contrib,
                "direction": "+ Risk Driver" if contrib >= 0 else "- Protective Factor",
            }
        )

    drivers_df = pd.DataFrame(driver_rows).sort_values("contribution", ascending=False).reset_index(drop=True)
    net_gap = float(drivers_df["contribution"].sum())
    sum_check_error = float(abs((base_score + net_gap) - county_score))
    return {
        "county_fips": target_fips,
        "county": str(target_row.get("county", target_fips)),
        "state": str(target_row.get("state", "US")),
        "base_score": float(base_score),
        "county_score": float(county_score),
        "net_gap": net_gap,
        "sum_check_error": sum_check_error,
        "drivers": drivers_df,
    }


def explain_predictive_model(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    *,
    feature_labels: dict[str, str] | None = None,
    county_fips: str | None = None,
    test_size: float = 0.25,
    n_repeats: int = 8,
    seed: int = 42,
) -> dict[str, object]:
    """Train a hold-out HistGradientBoostingRegressor and explain its predictions."""
    work = df.copy()
    if "county_fips" in work.columns:
        work["county_fips"] = _norm_fips(work["county_fips"])

    present_feats = [c for c in feature_cols if c in work.columns]
    if target_col not in work.columns or len(present_feats) < 2:
        raise ValueError("Need valid target_col and at least 2 present feature_cols.")

    y_all = pd.to_numeric(work[target_col], errors="coerce")
    X_all = work[present_feats].apply(pd.to_numeric, errors="coerce")
    valid = y_all.notna() & (X_all.notna().sum(axis=1) >= 2)
    X = X_all.loc[valid]
    y = y_all.loc[valid]
    if len(X) < 30:
        raise ValueError(f"Insufficient complete observations ({len(X)}) for predictive model.")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed)
    min_leaf = max(5, min(20, len(X_train) // 8))
    model = HistGradientBoostingRegressor(
        max_depth=4,
        learning_rate=0.06,
        max_iter=150,
        min_samples_leaf=min_leaf,
        random_state=seed,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = float(np.mean(np.abs(y_test.to_numpy() - y_pred)))
    r2 = float(model.score(X_test, y_test))
    rho_val = spearmanr(y_test.to_numpy(), y_pred).statistic
    spearman_rho = float(rho_val) if np.isfinite(rho_val) else 0.0

    perm = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=n_repeats,
        random_state=seed,
        scoring="r2",
    )
    lbls = feature_labels or {}
    imp_df = (
        pd.DataFrame(
            {
                "feature": present_feats,
                "label": [lbls.get(f, f) for f in present_feats],
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    local_df = pd.DataFrame(columns=["feature", "label", "county_value", "median_value", "local_effect"])
    if county_fips is not None and "county_fips" in work.columns:
        tfips = str(county_fips).strip().zfill(5)
        cmatch = work[work["county_fips"] == tfips]
        if not cmatch.empty:
            c_idx = cmatch.index[0]
            c_vec = X_all.loc[[c_idx]].copy()
            medians = X_train.median()
            base_pred = float(model.predict(c_vec)[0])
            loc_rows = []
            for col in present_feats:
                perturbed = c_vec.copy()
                perturbed[col] = medians[col]
                pert_pred = float(model.predict(perturbed)[0])
                c_raw = float(c_vec[col].iloc[0]) if pd.notna(c_vec[col].iloc[0]) else np.nan
                loc_rows.append(
                    {
                        "feature": col,
                        "label": lbls.get(col, col),
                        "county_value": c_raw,
                        "median_value": float(medians[col]),
                        "local_effect": base_pred - pert_pred,
                    }
                )
            local_df = pd.DataFrame(loc_rows).sort_values(
                "local_effect", key=lambda s: s.abs(), ascending=False
            ).reset_index(drop=True)

    # 1D partial dependence for top-ranked predictor.
    top_feat = str(imp_df.iloc[0]["feature"])
    feat_vals = X_train[top_feat].dropna()
    grid = np.linspace(float(feat_vals.quantile(0.05)), float(feat_vals.quantile(0.95)), 20)
    sample_X = X_test.iloc[: min(250, len(X_test))].copy()
    pdp_rows = []
    for g in grid:
        tmp = sample_X.copy()
        tmp[top_feat] = g
        preds = model.predict(tmp)
        pdp_rows.append({"feature": top_feat, "label": lbls.get(top_feat, top_feat), "x": float(g), "y_mean": float(np.mean(preds))})

    return {
        "metrics": {
            "r2": r2,
            "mae": mae,
            "spearman_rho": spearman_rho,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
        },
        "importances": imp_df,
        "local_explanations": local_df,
        "pdp_df": pd.DataFrame(pdp_rows),
        "caveat": "Predictive association only; not a causal effect estimate.",
    }


def _safe_float(mapping: object, key: str) -> float:
    if mapping is None:
        return float("nan")
    try:
        val = mapping.get(key)  # type: ignore[union-attr]
    except Exception:
        val = np.nan
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def recommend_county_actions(
    county_row: pd.Series | dict[str, object],
    driver_df: pd.DataFrame,
    traj_row: pd.Series | dict[str, object],
    *,
    chrr_row: pd.Series | dict[str, object] | None = None,
    hrsa_multi_row: pd.Series | dict[str, object] | None = None,
) -> pd.DataFrame:
    """Translate driver attribution, trajectory regime, and public-data guardrails into actions."""
    broadband = _safe_float(chrr_row, "broadband_pct")
    rural = _safe_float(chrr_row, "rural_pct")
    prev_hosp = _safe_float(chrr_row, "preventable_hosp")
    pcp_rate = _safe_float(chrr_row, "pcp_rate_per100k")
    mh_hpsa = _safe_float(hrsa_multi_row, "mh_hpsa_max")
    dh_hpsa = _safe_float(hrsa_multi_row, "dh_hpsa_max")
    pc_hpsa = _safe_float(hrsa_multi_row, "pc_hpsa_max")
    mua_flag = _safe_float(hrsa_multi_row, "mua_designated")
    mua_imu = _safe_float(hrsa_multi_row, "mua_min_imu")

    slope = _safe_float(traj_row, "annual_slope_eb")
    regime = str(traj_row.get("regime", "Stabilizing / Lower Burden")) if hasattr(traj_row, "get") else "Stabilizing / Lower Burden"

    pos_drivers = driver_df[driver_df["contribution"] > 0.5].sort_values("contribution", ascending=False)
    top_features = set(pos_drivers["feature"].astype(str).tolist())
    driver_contrib = dict(zip(driver_df["feature"], driver_df["contribution"]))
    driver_raw = dict(zip(driver_df["feature"], driver_df["raw_value"]))

    broadband_low = np.isfinite(broadband) and broadband < 75.0
    if broadband_low:
        tele_guardrail = f"Broadband guardrail active ({broadband:.1f}% household broadband < 75%): avoid home-video-only telehealth; use clinic/library kiosks + BEAD broadband co-funding."
    elif np.isfinite(broadband):
        tele_guardrail = f"Broadband readiness adequate ({broadband:.1f}% household broadband); maintain audio-only fallback for low-income seniors."
    else:
        tele_guardrail = "Broadband coverage unverified locally; pair digital portals with telephone/community-hub access."

    rural_note = f"Rural population share {rural:.1f}%." if np.isfinite(rural) else "Check spatial travel times across county borders."
    caveat = "Operational prioritization hypothesis grounded in multi-agency indicators; verify local capacity before funding."
    rows: list[dict[str, str]] = []

    # 1. Immediate (0-1 yr) Insurance & Enrollment Outreach
    if "access2_pct" in top_features or _safe_float(county_row, "access2_pct") >= 12.0:
        acc_val = driver_raw.get("access2_pct", _safe_float(county_row, "access2_pct"))
        rows.append(
            {
                "horizon": "0–1 yr Immediate",
                "priority": "Critical" if regime == "Accelerating Crisis" else "High",
                "action_title": "Launch Marketplace / Medicaid Navigator & Sliding-Fee Outreach",
                "domain": "Financial Access",
                "trigger_driver": f"Uninsured adults {acc_val:.1f}% (+{driver_contrib.get('access2_pct', 0.0):.1f} pts vs benchmark)",
                "evidence": f"Regime: {regime} (EB slope {slope:+.2f} pts/yr).",
                "readiness_guardrail": "Deploy bilingual CHWs at pharmacies, WIC offices, and rural employers rather than online-only signups.",
                "target_lever": "access2_pct (-2 to -4 pp counterfactual)",
                "caveat": caveat,
            }
        )

    # 2. Immediate (0-1 yr) Mobility / Preventable Hospitalization Diversion
    if "lacktrpt_pct" in top_features or (np.isfinite(prev_hosp) and prev_hosp > 3000.0):
        trpt = driver_raw.get("lacktrpt_pct", _safe_float(county_row, "lacktrpt_pct"))
        hosp_txt = f"Preventable hospital stays {prev_hosp:,.0f}/100k Medicare enrollees." if np.isfinite(prev_hosp) else "High avoidable acute utilization risk."
        rows.append(
            {
                "horizon": "0–1 yr Immediate",
                "priority": "Critical" if (np.isfinite(prev_hosp) and prev_hosp > 3500.0) else "High",
                "action_title": "Deploy Non-Emergency Medical Transport (NEMT) & Post-Discharge Clinics",
                "domain": "Mobility & Acute Diversion",
                "trigger_driver": f"Transport barriers {trpt:.1f}% (+{driver_contrib.get('lacktrpt_pct', 0.0):.1f} pts)" if np.isfinite(trpt) else "Avoidable utilization pressure",
                "evidence": f"{hosp_txt} {rural_note}",
                "readiness_guardrail": tele_guardrail,
                "target_lever": "lacktrpt_pct (-1.5 to -3 pp counterfactual)",
                "caveat": caveat,
            }
        )

    # 3. Immediate (0-1 yr) Food / HRSN Closed-Loop Referral if flagged
    if "foodinsecu_pct" in top_features:
        fi = driver_raw.get("foodinsecu_pct", _safe_float(county_row, "foodinsecu_pct"))
        rows.append(
            {
                "horizon": "0–1 yr Immediate",
                "priority": "High",
                "action_title": "Integrate Clinic-to-SNAP / Produce-Rx Closed-Loop SDOH Referrals",
                "domain": "Social Needs (HRSN)",
                "trigger_driver": f"Food insecurity {fi:.1f}% (+{driver_contrib.get('foodinsecu_pct', 0.0):.1f} pts)",
                "evidence": "Food insecurity co-occurs strongly with missed chronic-care checkups and diabetes burden.",
                "readiness_guardrail": "Pair EHR screening with funded food-bank delivery capacity to avoid unfunded screening fatigue.",
                "target_lever": "foodinsecu_pct (-2 to -3 pp counterfactual)",
                "caveat": caveat,
            }
        )

    # 4. Near-Term (1-2 yr) Behavioral & Dental Integration (HRSA Tri-Discipline)
    if (np.isfinite(mh_hpsa) and mh_hpsa >= 12.0) or (np.isfinite(dh_hpsa) and dh_hpsa >= 12.0):
        mh_txt = f"MH HPSA {mh_hpsa:.0f}" if np.isfinite(mh_hpsa) else "No MH HPSA"
        dh_txt = f"Dental HPSA {dh_hpsa:.0f}" if np.isfinite(dh_hpsa) else "No DH HPSA"
        rows.append(
            {
                "horizon": "1–2 yr Near-Term",
                "priority": "High",
                "action_title": "Co-Locate Behavioral Health & Oral Health Teams inside Primary Care",
                "domain": "Tri-Discipline Workforce",
                "trigger_driver": f"HRSA multi-discipline shortage ({mh_txt} · {dh_txt})",
                "evidence": "Integrated primary-behavioral-dental clinics share overhead and capture NHSC loan-repayment eligibility.",
                "readiness_guardrail": tele_guardrail if broadband_low else "Enable hub-and-spoke tele-psychiatry + warm handoffs.",
                "target_lever": "Compound Shortage Index & Behavioral Retention",
                "caveat": caveat,
            }
        )

    # 5. Near-Term (1-2 yr) Mobile Clinics / Tele-Hubs tailored to Rurality & Broadband
    rows.append(
        {
            "horizon": "1–2 yr Near-Term",
            "priority": "High" if (np.isfinite(rural) and rural >= 45.0) or slope > 0.35 else "Targeted",
            "action_title": "Stand Up Mobile Primary-Care Units & Community Telehealth Hubs",
            "domain": "Delivery Infrastructure",
            "trigger_driver": f"5-yr EB trajectory slope {slope:+.2f} pts/yr ({regime})",
            "evidence": f"{rural_note} Bridges travel-distance decay highlighted by 2SFCA spatial access audits.",
            "readiness_guardrail": tele_guardrail,
            "target_lever": "hpsa_scale (-15% to -30% effective shortage)",
            "caveat": caveat,
        }
    )

    # 6. Structural (5-10 yr) FQHC Expansion, NHSC Pipeline & MUA/P Capital
    pc_txt = f"PC HPSA {pc_hpsa:.0f}" if np.isfinite(pc_hpsa) else "PC HPSA monitoring"
    mua_txt = f"MUA Designated (IMU {mua_imu:.1f})" if mua_flag == 1 and np.isfinite(mua_imu) else "Evaluate MUA/P eligibility"
    pcp_txt = f"PCP supply {pcp_rate:.1f}/100k." if np.isfinite(pcp_rate) else "Workforce pipeline monitoring."
    rows.append(
        {
            "horizon": "5–10 yr Structural",
            "priority": "Critical" if (mua_flag == 1 or (np.isfinite(pc_hpsa) and pc_hpsa >= 16.0)) else "Targeted",
            "action_title": "Anchor FQHC New-Access-Point Capital & Rural Residency / NHSC Pipeline",
            "domain": "Long-Term Workforce & Capital",
            "trigger_driver": f"{pc_txt} · {mua_txt}",
            "evidence": f"{pcp_txt} Damped 10-year projections stabilize only when permanent clinic capacity expands.",
            "readiness_guardrail": "Coordinate across adjacent county hospital service areas to prevent cross-border supply cannibalization.",
            "target_lever": "Sustained Primary Care Supply & 10-yr Trajectory Bend",
            "caveat": caveat,
        }
    )

    # Guarantee immediate tier always has at least one clear monitoring/preventive action.
    if not any(r["horizon"] == "0–1 yr Immediate" for r in rows):
        rows.insert(
            0,
            {
                "horizon": "0–1 yr Immediate",
                "priority": "Targeted",
                "action_title": "Target Preventive Checkups & Chronic-Care Outreach to High-Risk Tracts",
                "domain": "Preventive Continuity",
                "trigger_driver": f"County currently in {regime} (EB slope {slope:+.2f} pts/yr)",
                "evidence": "County sits near or below composite benchmark; proactive retention prevents upward drift.",
                "readiness_guardrail": tele_guardrail,
                "target_lever": "Preventive checkup continuity & early chronic screening",
                "caveat": caveat,
            },
        )

    return pd.DataFrame(rows)
