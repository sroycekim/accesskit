"""Healthcare-access and care-gap metrics.

Implements transparent, documented measures used in public-health
practice: provider-to-population ratios, travel-time burden,
shortage-area scoring, and care-gap rates by subgroup.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def provider_ratios(areas: pd.DataFrame, providers: pd.DataFrame | None = None) -> pd.DataFrame:
    """Providers per 10,000 population by area (and accepting-new share)."""
    out = areas[["area_id", "population"]].copy()
    if providers is not None and len(providers):
        counts = providers.groupby("area_id").agg(
            n_providers=("provider_id", "count"),
            share_accepting_new=("accepting_new_patients", "mean"),
        )
        out = out.join(counts, on="area_id")
    else:
        out["n_providers"] = areas.get("n_providers", 0)
        out["share_accepting_new"] = np.nan
    out["n_providers"] = out["n_providers"].fillna(0)
    pop = pd.to_numeric(out["population"], errors="coerce")
    valid_pop = pop > 0
    rate_raw = pd.Series(
        np.where(valid_pop, out["n_providers"] / pop * 10_000, np.nan),
        index=out.index, dtype=float,
    )
    out["providers_per_10k"] = rate_raw.round(2)
    out["population_per_provider"] = np.where(
        valid_pop & (out["n_providers"] > 0),
        (pop / out["n_providers"]).round(0),
        np.where(valid_pop, np.inf, np.nan),
    )
    return out


def travel_burden(residents: pd.DataFrame, thresholds=(30, 45, 60)) -> dict:
    """Distribution of travel time to nearest provider."""
    t = residents["travel_minutes"]
    out = {"median_minutes": float(t.median()), "mean_minutes": float(t.mean()),
           "p90_minutes": float(t.quantile(0.90))}
    for th in thresholds:
        out[f"share_over_{th}min"] = float((t > th).mean())
    return out


def shortage_score(areas: pd.DataFrame, residents: pd.DataFrame | None = None) -> pd.DataFrame:
    """Transparent 0-100 shortage score per area (higher = worse access).

    Equal-weighted components, each scaled 0-1: low provider supply
    (vs. 10 per 10k benchmark), rurality, deprivation, and — when
    resident data are given — share travelling over 30 minutes.
    Weights are explicit so communities can adapt them.
    """
    df = areas.copy()
    if "providers_per_10k" not in df:
        pop = pd.to_numeric(df["population"], errors="coerce")
        rate_raw = np.where(pop > 0, df["n_providers"] / pop * 10_000, np.nan)
        df["providers_per_10k"] = pd.Series(rate_raw, index=df.index, dtype=float)
    supply_gap = np.clip(1 - df["providers_per_10k"] / 10.0, 0, 1)
    parts = {"supply_gap": supply_gap,
             "rurality": df["rurality_score"],
             "deprivation": df["deprivation_score"]}
    if residents is not None:
        far = residents.assign(far=residents["travel_minutes"] > 30) \
            .groupby("area_id")["far"].mean()
        parts["travel_burden"] = df["area_id"].map(far)
    score = pd.DataFrame(parts)
    raw_score = score.mean(axis=1) * 100.0
    df["shortage_score_raw"] = raw_score
    df["shortage_score"] = raw_score.round(1)
    df["shortage_band"] = pd.cut(
        df["shortage_score"], [-1, 25, 45, 65, 101],
        labels=["adequate", "watch", "shortage", "severe shortage"])
    return df.sort_values(
        by=["shortage_score_raw", "area_id"],
        ascending=[False, True],
        na_position="last",
        kind="mergesort",
    ).reset_index(drop=True)


def care_gap_rates(residents: pd.DataFrame, by: str,
                   outcome: str = "preventive_care_uptake") -> pd.DataFrame:
    """Preventive-care uptake and care-gap (1 - uptake) rate by subgroup."""
    table = residents.groupby(by).agg(
        n=(outcome, "size"), uptake_rate=(outcome, "mean"),
        median_travel_minutes=("travel_minutes", "median"),
    )
    table["care_gap_rate"] = 1 - table["uptake_rate"]
    overall = residents[outcome].mean()
    table["gap_vs_overall_pp"] = ((table["uptake_rate"] - overall) * 100).round(1)
    return table.round(3)


def build_feature_matrix(community: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.Series]:
    """Resident features; label = missed preventive care (care gap)."""
    residents, areas = community["residents"], community["areas"]
    df = residents.merge(
        areas[["area_id", "rurality_score", "deprivation_score", "providers_per_10k"]],
        on="area_id", how="left")
    X = pd.DataFrame(index=df["resident_id"])
    X["age"] = df["age"].to_numpy()
    X["sex_female"] = (df["sex"] == "F").astype(int).to_numpy()
    X["chronic_condition_count"] = df["chronic_condition_count"].to_numpy()
    X["travel_minutes"] = df["travel_minutes"].to_numpy()
    X["transport_access"] = df["transport_access"].astype(int).to_numpy()
    X["language_concordant"] = df["language_concordant"].astype(int).to_numpy()
    X["insurance_public"] = (df["insurance"] == "public").astype(int).to_numpy()
    X["insurance_uninsured"] = (df["insurance"] == "uninsured").astype(int).to_numpy()
    X["rurality_score"] = df["rurality_score"].to_numpy()
    X["deprivation_score"] = df["deprivation_score"].to_numpy()
    X["providers_per_10k"] = df["providers_per_10k"].to_numpy()
    y = (1 - df["preventive_care_uptake"]).rename("missed_preventive_care")
    y.index = X.index
    return X.astype(float), y.astype(int)
