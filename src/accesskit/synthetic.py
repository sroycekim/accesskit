"""Synthetic community population and provider data generation.

All data are simulated from documented statistical assumptions.
No real patient, provider, or employer data are used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CommunityConfig:
    """Configuration for :func:`generate_community`.

    Attributes:
        n_residents: Number of synthetic residents.
        n_areas: Number of small areas (neighborhoods/tracts).
        seed: Random seed for reproducibility.
    """

    n_residents: int = 8_000
    n_areas: int = 40
    seed: int = 42


def generate_community(config: CommunityConfig | None = None) -> dict[str, pd.DataFrame]:
    """Generate a synthetic community: residents, areas, providers.

    Areas vary in rurality, deprivation, and provider supply.
    Residents have demographics and access barriers (travel time to
    nearest primary-care provider, transport access, insurance type,
    language concordance). Preventive-care uptake (e.g. an annual
    screening/vaccination visit) is simulated from those factors,
    producing realistic access gradients and care gaps.

    Returns:
        Dict with ``residents``, ``areas``, and ``providers`` frames.
    """
    cfg = config or CommunityConfig()
    rng = np.random.default_rng(cfg.seed)
    n, a = cfg.n_residents, cfg.n_areas

    rurality = rng.beta(2, 2.5, a)               # 0 urban .. 1 rural
    deprivation = np.clip(0.35 * rurality + rng.beta(2, 3, a), 0, 1)
    population = rng.integers(2_000, 12_000, a)
    # Provider supply per 10k falls with rurality/deprivation.
    supply_rate = np.clip(rng.normal(7.5, 1.8, a) - 4.5 * rurality - 2.0 * deprivation, 0.3, 14)
    n_providers = np.maximum(np.round(supply_rate * population / 10_000), 0).astype(int)

    areas = pd.DataFrame({
        "area_id": np.arange(1, a + 1),
        "population": population,
        "rurality_score": rurality.round(3),
        "deprivation_score": deprivation.round(3),
        "n_providers": n_providers,
    })
    areas["providers_per_10k"] = (areas["n_providers"] / areas["population"] * 10_000).round(2)

    providers = pd.DataFrame({
        "provider_id": np.arange(1, n_providers.sum() + 1),
        "area_id": np.repeat(areas["area_id"], n_providers),
        "accepting_new_patients": rng.random(n_providers.sum()) < 0.72,
        "evening_hours": rng.random(n_providers.sum()) < 0.35,
    })

    area_idx = rng.choice(a, size=n, p=population / population.sum())
    age = np.clip(rng.normal(46, 19, n), 0, 98).round().astype(int)
    sex = rng.choice(["F", "M"], size=n)
    insurance = rng.choice(["private", "public", "uninsured"], size=n, p=[0.52, 0.36, 0.12])
    chronic = np.clip(rng.poisson(0.9 + 0.012 * np.maximum(age - 40, 0)), 0, 6)
    transport_access = rng.random(n) < (0.92 - 0.35 * rurality[area_idx]
                                        - 0.25 * deprivation[area_idx])
    language_concordant = rng.random(n) < 0.86
    # Travel minutes: base by rurality/supply + individual noise.
    base_travel = 8 + 38 * rurality[area_idx] + 26 / (supply_rate[area_idx] + 0.6)
    travel_minutes = np.clip(rng.lognormal(np.log(base_travel), 0.45), 2, 150).round(1)

    logit = (
        0.9
        + 0.014 * (age - 46)
        + 0.22 * chronic
        - 0.028 * travel_minutes
        + 0.75 * transport_access
        + 0.55 * language_concordant
        - 1.05 * (insurance == "uninsured")
        - 0.30 * (insurance == "public")
        - 0.85 * deprivation[area_idx]
        + rng.normal(0, 0.5, n)
    )
    p_uptake = 1 / (1 + np.exp(-logit))
    preventive_care = (rng.random(n) < p_uptake).astype(int)

    residents = pd.DataFrame({
        "resident_id": np.arange(1, n + 1),
        "area_id": area_idx + 1,
        "age": age,
        "sex": sex,
        "insurance": insurance,
        "chronic_condition_count": chronic,
        "transport_access": transport_access,
        "language_concordant": language_concordant,
        "travel_minutes": travel_minutes,
        "preventive_care_uptake": preventive_care,
    })
    return {"residents": residents, "areas": areas, "providers": providers}
