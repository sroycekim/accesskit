"""Spatial accessibility (2SFCA, E2SFCA) and administrative border-effect analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd

_EARTH_RADIUS_KM = 6371.0088
_VALID_DECAY = {"step", "gaussian", "zones"}


def haversine_distance_km(lat: pd.Series | np.ndarray,
                          lon: pd.Series | np.ndarray) -> np.ndarray:
    """Compute pairwise geodesic (straight-line) distance matrix in kilometers.

    Note: Geodesic centroid distance is an approximation and does not reflect
    road network travel time or physical barriers. Supply a precomputed road
    travel-time matrix to :func:`two_step_fca` when available.
    """
    lat_r = np.radians(np.asarray(lat, dtype=float))
    lon_r = np.radians(np.asarray(lon, dtype=float))
    dlat = lat_r[:, None] - lat_r[None, :]
    dlon = lon_r[:, None] - lon_r[None, :]
    a = (np.sin(dlat / 2.0) ** 2
         + np.cos(lat_r[:, None]) * np.cos(lat_r[None, :]) * (np.sin(dlon / 2.0) ** 2))
    c = 2.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))
    return _EARTH_RADIUS_KM * c


def _decay_weight_matrix(
    distance_matrix: np.ndarray,
    catchment_threshold: float,
    decay: str,
    decay_weights: list[tuple[float, float]] | None,
    gaussian_sigma: float,
) -> np.ndarray:
    if decay not in _VALID_DECAY:
        raise ValueError(f"unknown decay: {decay!r}")
    d = np.asarray(distance_matrix, dtype=float)
    w = np.zeros_like(d, dtype=float)
    in_catch = np.isfinite(d) & (d <= catchment_threshold)
    if decay == "step":
        w[in_catch] = 1.0
        return w
    if decay == "gaussian":
        if gaussian_sigma <= 0:
            raise ValueError("gaussian_sigma must be > 0")
        # Truncated Gaussian impedance within catchment
        w[in_catch] = np.exp(-0.5 * (d[in_catch] / gaussian_sigma) ** 2)
        return w
    # zones: list of (upper_bound, weight), sorted ascending
    zones = sorted(decay_weights or [
        (catchment_threshold / 3.0, 1.0),
        (2.0 * catchment_threshold / 3.0, 0.68),
        (catchment_threshold, 0.22),
    ])
    prev = -1.0
    for upper, wt in zones:
        mask = np.isfinite(d) & (d > prev) & (d <= upper) & (d <= catchment_threshold)
        w[mask] = float(wt)
        prev = upper
    return w


def two_step_fca(
    demand: pd.Series | np.ndarray,
    supply: pd.Series | np.ndarray,
    distance_matrix: np.ndarray,
    *,
    catchment_threshold: float = 60.0,
    decay: str = "step",
    decay_weights: list[tuple[float, float]] | None = None,
    gaussian_sigma: float = 30.0,
) -> pd.DataFrame:
    """Compute 2SFCA (Luo & Wang 2003) or E2SFCA (Luo & Qi 2009) access scores.

    ``distance_matrix`` may be geodesic distances (km) or road travel times (min),
    matching the unit of ``catchment_threshold``.
    Returns a DataFrame with ``provider_ratio_step1`` (per facility/area) and
    ``access_score`` (per population unit, higher = better spatial access).
    """
    dem = np.maximum(np.nan_to_num(np.asarray(demand, dtype=float), nan=0.0), 0.0)
    sup = np.maximum(np.nan_to_num(np.asarray(supply, dtype=float), nan=0.0), 0.0)
    w = _decay_weight_matrix(
        distance_matrix, catchment_threshold, decay, decay_weights, gaussian_sigma
    )
    # Step 1: weighted demand served by each supply location j
    weighted_demand_j = dem @ w
    r_j = np.where(weighted_demand_j > 0, sup / weighted_demand_j, 0.0)
    # Step 2: sum weighted provider-to-population ratios reachable from population i
    a_i = w @ r_j
    return pd.DataFrame({
        "demand": dem,
        "supply": sup,
        "provider_ratio_step1": r_j,
        "access_score": a_i,
    })


def compare_border_effect(
    df: pd.DataFrame,
    state: str,
    *,
    demand_col: str,
    supply_col: str,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    state_col: str = "state",
    id_col: str = "county_fips",
    catchment_km: float = 60.0,
    decay: str = "gaussian",
    gaussian_sigma: float = 30.0,
) -> pd.DataFrame:
    """Compare within-state-only vs. cross-border spatial accessibility for ``state``."""
    work = df.dropna(subset=[lat_col, lon_col]).copy().reset_index(drop=True)
    d_all = haversine_distance_km(work[lat_col].to_numpy(), work[lon_col].to_numpy())
    res_all = two_step_fca(
        work[demand_col].to_numpy(),
        work[supply_col].to_numpy(),
        d_all,
        catchment_threshold=catchment_km,
        decay=decay,
        gaussian_sigma=gaussian_sigma,
    )

    st_mask = (work[state_col] == state.upper()).to_numpy()
    st_df = work.loc[st_mask].copy().reset_index(drop=True)
    d_st = haversine_distance_km(st_df[lat_col].to_numpy(), st_df[lon_col].to_numpy())
    res_st = two_step_fca(
        st_df[demand_col].to_numpy(),
        st_df[supply_col].to_numpy(),
        d_st,
        catchment_threshold=catchment_km,
        decay=decay,
        gaussian_sigma=gaussian_sigma,
    )

    out = pd.DataFrame({
        id_col: st_df[id_col].values,
        state_col: st_df[state_col].values,
        "access_within_state": res_st["access_score"].values,
        "access_cross_border": res_all.loc[st_mask, "access_score"].values,
    })
    out["border_diff"] = out["access_cross_border"] - out["access_within_state"]
    out["border_pct_change"] = np.where(
        out["access_within_state"] > 0,
        out["border_diff"] / out["access_within_state"] * 100.0,
        np.nan,
    )
    return out
