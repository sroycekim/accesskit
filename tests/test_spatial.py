"""Tests for 2SFCA / E2SFCA spatial accessibility and border-effect module."""

from __future__ import annotations

import numpy as np
import pandas as pd


def test_haversine_and_2sfca_conservation_and_decay():
    from accesskit_health.spatial import haversine_distance_km, two_step_fca

    # 1 degree latitude at longitude 0 is ~111.19 km
    dmat = haversine_distance_km(np.array([0.0, 1.0]), np.array([0.0, 0.0]))
    assert np.isclose(dmat[0, 0], 0.0)
    assert np.isclose(dmat[0, 1], 111.195, atol=0.5)

    # 3 areas: demand [100, 200, 300], supply [1, 2, 0], catchment covers all
    demand = np.array([100.0, 200.0, 300.0])
    supply = np.array([1.0, 2.0, 0.0])
    dist = np.array([
        [0.0, 10.0, 20.0],
        [10.0, 0.0, 15.0],
        [20.0, 15.0, 0.0],
    ])
    res_step = two_step_fca(demand, supply, dist, catchment_threshold=30.0, decay="step")
    # Conservation property of 2SFCA: sum(demand_i * A_i) == sum(supply_j)
    assert np.isclose((demand * res_step["access_score"].to_numpy()).sum(), supply.sum())

    # E2SFCA Gaussian decay gives closer area higher access than distant area
    res_gauss = two_step_fca(demand, supply, dist, catchment_threshold=30.0, decay="gaussian", gaussian_sigma=12.0)
    assert res_gauss.loc[1, "access_score"] > res_gauss.loc[2, "access_score"]

    # E2SFCA zones decay
    res_zones = two_step_fca(
        demand, supply, dist, catchment_threshold=30.0, decay="zones",
        decay_weights=[(10.0, 1.0), (20.0, 0.5), (30.0, 0.1)],
    )
    assert (res_zones["access_score"] > 0).all()


def test_compare_border_effect_detects_cross_state_provider_gain():
    from accesskit_health.spatial import compare_border_effect

    # State A border county (0,0) is 15km from State B supply center (0, 0.135)
    df = pd.DataFrame([
        {"county_fips": "01001", "state": "AL", "latitude": 32.0, "longitude": -85.0, "pop": 1000.0, "pcp": 0.0},
        {"county_fips": "01003", "state": "AL", "latitude": 32.0, "longitude": -87.0, "pop": 1000.0, "pcp": 2.0},
        {"county_fips": "13001", "state": "GA", "latitude": 32.0, "longitude": -84.85, "pop": 500.0, "pcp": 5.0},
    ])
    res = compare_border_effect(df, "AL", demand_col="pop", supply_col="pcp", catchment_km=60.0)
    border_row = res.set_index("county_fips").loc["01001"]
    interior_row = res.set_index("county_fips").loc["01003"]
    assert border_row["access_cross_border"] > border_row["access_within_state"]
    assert np.isclose(interior_row["access_cross_border"], interior_row["access_within_state"])
