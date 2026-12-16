"""Load your own data: documented CSV schema.

``residents.csv`` — one row per resident:
    resident_id*, area_id*, age, sex (F/M), insurance
    (private/public/uninsured), chronic_condition_count,
    transport_access (true/false), language_concordant,
    travel_minutes*, preventive_care_uptake* (0/1)
    (* = required; other columns get neutral defaults)

``areas.csv`` — one row per small area:
    area_id*, population*, rurality_score (0-1),
    deprivation_score (0-1), n_providers

``providers.csv`` (optional) — provider_id*, area_id*,
    accepting_new_patients, evening_hours

No data leave your machine; accesskit runs entirely locally.
"""

from __future__ import annotations

import pandas as pd

_RESIDENT_DEFAULTS = {"age": 45, "sex": "F", "insurance": "private",
                      "chronic_condition_count": 0, "transport_access": True,
                      "language_concordant": True}
_AREA_DEFAULTS = {"rurality_score": 0.3, "deprivation_score": 0.3, "n_providers": 0}


def load_community_csv(residents_csv: str, areas_csv: str,
                       providers_csv: str | None = None) -> dict[str, pd.DataFrame]:
    """Load and validate a community dataset from CSV files."""
    residents = pd.read_csv(residents_csv)
    areas = pd.read_csv(areas_csv)
    for name, df, required in [
        ("residents.csv", residents,
         {"resident_id", "area_id", "travel_minutes", "preventive_care_uptake"}),
        ("areas.csv", areas, {"area_id", "population"}),
    ]:
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{name} is missing required columns: {sorted(missing)}")
    if not set(residents["preventive_care_uptake"].unique()) <= {0, 1}:
        raise ValueError("preventive_care_uptake must be 0/1")

    for col, default in _RESIDENT_DEFAULTS.items():
        residents[col] = default if col not in residents else residents[col]
    for col, default in _AREA_DEFAULTS.items():
        areas[col] = default if col not in areas else areas[col]
    if "providers_per_10k" not in areas:
        areas["providers_per_10k"] = (
            areas["n_providers"] / areas["population"] * 10_000).round(2)

    providers = pd.DataFrame(columns=["provider_id", "area_id",
                                      "accepting_new_patients", "evening_hours"])
    if providers_csv:
        providers = pd.read_csv(providers_csv)
        missing = {"provider_id", "area_id"} - set(providers.columns)
        if missing:
            raise ValueError(f"providers.csv is missing columns: {sorted(missing)}")
        providers["accepting_new_patients"] = providers.get("accepting_new_patients", True)
        providers["evening_hours"] = providers.get("evening_hours", False)
    return {"residents": residents, "areas": areas, "providers": providers}
