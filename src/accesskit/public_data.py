"""Loaders for real, public U.S. healthcare-access data — no prep needed.

Three sources, all public:

- **CDC PLACES** (county-level modeled health measures) via the
  Socrata API at data.cdc.gov. No API key required. Live-verified.
- **HRSA Health Professional Shortage Areas (HPSA)** primary-care
  designations via the public data.hrsa.gov CSV download. No key
  required; the file is ~50 MB, so it is downloaded once and cached.
  Live-verified.
- **U.S. Census ACS 5-year** estimates via api.census.gov. The Census
  API now requires a free API key (verified 2026-12: keyless requests
  return a "Missing Key" page). Set ``CENSUS_API_KEY`` or pass
  ``api_key=``; get a free key at https://api.census.gov/data/key_signup.html.
  A bundled sample of real CDC PLACES data for California counties is
  provided as an offline fallback (``load_sample_counties``).

Only the Python standard library is used for HTTP, so no extra
dependencies. Nothing is uploaded anywhere; downloads are cached
locally under ``~/.cache/accesskit`` by default.
"""

from __future__ import annotations

import io
import json
import os
import urllib.parse
import urllib.request
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

PLACES_DATASET = "swc5-untb"  # PLACES County Data, 2025 release
PLACES_URL = f"https://data.cdc.gov/resource/{PLACES_DATASET}.json"
HRSA_HPSA_PC_URL = ("https://data.hrsa.gov/DataDownload/DD_Files/"
                    "BCD_HPSA_FCT_DET_PC.csv")
ACS_BASE = "https://api.census.gov/data"

# Access-relevant PLACES measures fetched by default.
DEFAULT_PLACES_MEASURES = [
    "ACCESS2",      # no health insurance, adults 18-64 (%)
    "CHECKUP",      # annual checkup (%)
    "LACKTRPT",     # transportation barriers (%)
    "FOODINSECU",   # food insecurity (%)
    "HOUSINSECU",   # housing insecurity (%)
    "GHLTH",        # fair/poor general health (%)
    "DIABETES",     # diabetes (%)
    "DISABILITY",   # any disability (%)
]

STATE_FIPS = {
    "AL": "01", "AK": "02", "AZ": "04", "AR": "05", "CA": "06",
    "CO": "08", "CT": "09", "DE": "10", "DC": "11", "FL": "12",
    "GA": "13", "HI": "15", "ID": "16", "IL": "17", "IN": "18",
    "IA": "19", "KS": "20", "KY": "21", "LA": "22", "ME": "23",
    "MD": "24", "MA": "25", "MI": "26", "MN": "27", "MS": "28",
    "MO": "29", "MT": "30", "NE": "31", "NV": "32", "NH": "33",
    "NJ": "34", "NM": "35", "NY": "36", "NC": "37", "ND": "38",
    "OH": "39", "OK": "40", "OR": "41", "PA": "42", "RI": "44",
    "SC": "45", "SD": "46", "TN": "47", "TX": "48", "UT": "49",
    "VT": "50", "VA": "51", "WA": "53", "WV": "54", "WI": "55",
    "WY": "56", "PR": "72",
}

_USER_AGENT = "accesskit (open-source healthcare-access analytics)"


def default_cache_dir() -> Path:
    """Resolve cache directory from ACCESSKIT_CACHE, XDG_CACHE_HOME, or ~/.cache."""
    if env := os.environ.get("ACCESSKIT_CACHE"):
        return Path(env)
    if xdg := os.environ.get("XDG_CACHE_HOME"):
        return Path(xdg) / "accesskit"
    return Path.home() / ".cache" / "accesskit"


def _get_json(url: str, timeout: int = 60):
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_places(state: str = "all", measures: list[str] | None = None,
                 year: str | None = None,
                 cache_dir: str | Path | None = None,
                 refresh: bool = False) -> pd.DataFrame:
    """CDC PLACES county measures, one row per county.

    ``state`` is a state abbreviation or ``"all"`` for every U.S.
    county in CDC PLACES (2,957 counties in the
    2025 release; modeled measures are not available for every
    county-equivalent). No API key needed. The national table is cached
    as CSV under ``~/.cache/accesskit`` after the first download;
    pass ``refresh=True`` to re-download. Returns columns:
    county_fips, county, state, population, population_18plus,
    latitude, longitude, and one ``<measureid>_pct`` column per
    measure (crude prevalence %).
    """
    state = state.upper()
    if state != "ALL" and state not in STATE_FIPS:
        raise ValueError(f"unknown state abbreviation: {state!r}")
    measures = measures or DEFAULT_PLACES_MEASURES
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    cached = cache / "places_national.csv"
    if state == "ALL" and measures == DEFAULT_PLACES_MEASURES \
            and not year and cached.exists() and not refresh:
        return pd.read_csv(cached, dtype={"county_fips": str})
    params = {
        "$limit": "50000",
        "datavaluetypeid": "CrdPrv",
        "$where": "measureid in(%s)" % ",".join(f"'{m}'" for m in measures),
        "$select": ("locationid,locationname,stateabbr,totalpopulation,"
                    "totalpop18plus,measureid,data_value,geolocation,year"),
    }
    if state != "ALL":
        params["stateabbr"] = state
    if year:
        params["year"] = str(year)
    url = PLACES_URL + "?" + urllib.parse.urlencode(params)
    rows = _get_json(url, timeout=180)
    if not rows:
        raise RuntimeError(f"CDC PLACES returned no rows for state {state}")
    df = pd.DataFrame(rows)
    # PLACES includes a national-total row (stateabbr="US"); drop it.
    df = df[df["stateabbr"] != "US"]
    df["data_value"] = pd.to_numeric(df["data_value"], errors="coerce")
    wide = df.pivot_table(index="locationid", columns="measureid",
                          values="data_value", aggfunc="first")
    wide.columns = [f"{c.lower()}_pct" for c in wide.columns]
    meta = df.drop_duplicates("locationid").set_index("locationid")
    out = pd.DataFrame(index=wide.index)
    out["county_fips"] = wide.index
    out["county"] = meta["locationname"]
    out["state"] = meta["stateabbr"]
    out["population"] = pd.to_numeric(meta["totalpopulation"], errors="coerce")
    out["population_18plus"] = pd.to_numeric(meta["totalpop18plus"],
                                             errors="coerce")
    coords = meta["geolocation"].apply(
        lambda g: g.get("coordinates", [np.nan, np.nan])
        if isinstance(g, dict) else [np.nan, np.nan])
    out["longitude"] = coords.apply(lambda c: c[0])
    out["latitude"] = coords.apply(lambda c: c[1])
    out = out.join(wide).reset_index(drop=True)
    out = out.sort_values(["state", "county"]).reset_index(drop=True)
    if state == "ALL" and measures == DEFAULT_PLACES_MEASURES and not year:
        cache.mkdir(parents=True, exist_ok=True)
        out.to_csv(cached, index=False)
    return out


def fetch_hrsa_hpsa(state: str = "all",
                    cache_dir: str | Path | None = None,
                    refresh: bool = False) -> pd.DataFrame:
    """HRSA primary-care HPSA designations aggregated by county.

    ``state`` is a state abbreviation or ``"all"`` for the whole U.S.
    Downloads the public HRSA CSV once (~50 MB) and caches it; later
    calls reuse the cache. Returns one row per county with HPSA
    designations: county_fips, county, n_hpsa_designations,
    max_hpsa_score, mean_hpsa_score, hpsa_designation_population.
    Counties with no designation are absent (join and fill 0).
    """
    state = state.upper()
    if state != "ALL" and state not in STATE_FIPS:
        raise ValueError(f"unknown state abbreviation: {state!r}")
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    cached = cache / "BCD_HPSA_FCT_DET_PC.csv"
    if refresh or not cached.exists():
        req = urllib.request.Request(HRSA_HPSA_PC_URL,
                                     headers={"User-Agent": _USER_AGENT})
        tmp = cached.with_suffix(".part")
        with urllib.request.urlopen(req, timeout=300) as resp, \
                open(tmp, "wb") as fh:
            while chunk := resp.read(1 << 20):
                fh.write(chunk)
        tmp.replace(cached)
    usecols = ["Primary State Abbreviation", "HPSA Status", "HPSA Score",
               "HPSA Designation Population", "Common County Name",
               "State and County Federal Information Processing "
               "Standard Code"]
    df = pd.read_csv(cached, usecols=usecols, dtype=str, low_memory=False)
    df = df[df["HPSA Status"] == "Designated"].copy()
    if state != "ALL":
        df = df[df["Primary State Abbreviation"] == state]
    if df.empty:
        return pd.DataFrame(columns=["county_fips", "county",
                                     "n_hpsa_designations", "max_hpsa_score",
                                     "mean_hpsa_score",
                                     "hpsa_designation_population"])
    df["county_fips"] = df[usecols[-1]].str.zfill(5)
    df["score"] = pd.to_numeric(df["HPSA Score"], errors="coerce")
    df["desig_pop"] = pd.to_numeric(df["HPSA Designation Population"],
                                    errors="coerce")
    out = df.groupby("county_fips").agg(
        county=("Common County Name", "first"),
        n_hpsa_designations=("score", "size"),
        max_hpsa_score=("score", "max"),
        mean_hpsa_score=("score", "mean"),
        hpsa_designation_population=("desig_pop", "sum"),
    ).reset_index()
    out["county"] = out["county"].str.replace(r", [A-Z]{2}$", "", regex=True)
    return out


# ACS 5-year variables: total population, per-capita income,
# poverty count and universe, no-vehicle households and universe.
ACS_VARIABLES = {
    "B01003_001E": "population_acs",
    "B19301_001E": "per_capita_income",
    "B17001_002E": "_poverty_count",
    "B17001_001E": "_poverty_universe",
    "B25044_003E": "_no_vehicle_owner",
    "B25044_010E": "_no_vehicle_renter",
    "B25044_001E": "_vehicle_universe",
}


def fetch_acs(state: str, year: int = 2023,
              api_key: str | None = None) -> pd.DataFrame:
    """Census ACS 5-year county indicators (population, income,
    poverty rate, no-vehicle household share).

    The Census API requires a free API key: pass ``api_key=`` or set
    the ``CENSUS_API_KEY`` environment variable. Free signup:
    https://api.census.gov/data/key_signup.html
    """
    state = state.upper()
    if state not in STATE_FIPS:
        raise ValueError(f"unknown state abbreviation: {state!r}")
    key = api_key or os.environ.get("CENSUS_API_KEY")
    if not key:
        raise RuntimeError(
            "The Census ACS API requires a free API key. Get one at "
            "https://api.census.gov/data/key_signup.html and set the "
            "CENSUS_API_KEY environment variable (or pass api_key=). "
            "CDC PLACES and HRSA loaders need no key.")
    params = {
        "get": "NAME," + ",".join(ACS_VARIABLES),
        "for": "county:*",
        "in": f"state:{STATE_FIPS[state]}",
        "key": key,
    }
    url = f"{ACS_BASE}/{year}/acs/acs5?" + urllib.parse.urlencode(params)
    rows = _get_json(url)
    header, data = rows[0], rows[1:]
    df = pd.DataFrame(data, columns=header)
    out = pd.DataFrame()
    out["county_fips"] = df["state"] + df["county"]
    out["county"] = df["NAME"].str.replace(r" County,.*$", "", regex=True)
    for var, name in ACS_VARIABLES.items():
        out[name] = pd.to_numeric(df[var], errors="coerce")
    out["poverty_rate_pct"] = (out["_poverty_count"]
                               / out["_poverty_universe"] * 100).round(1)
    out["no_vehicle_household_pct"] = (
        (out["_no_vehicle_owner"] + out["_no_vehicle_renter"])
        / out["_vehicle_universe"] * 100).round(1)
    return out.drop(columns=[c for c in out if c.startswith("_")])


def load_sample_counties() -> pd.DataFrame:
    """Bundled offline sample: real CDC PLACES data, California counties.

    Public data (CDC PLACES 2025 release), included so the county
    pipeline can be explored with no network and no API key.
    """
    ref = resources.files("accesskit").joinpath(
        "data", "sample_places_ca.csv")
    with resources.as_file(ref) as path:
        return pd.read_csv(path, dtype={"county_fips": str})


def county_access_table(state: str = "all",
                        cache_dir: str | Path | None = None,
                        include_hrsa: bool = True,
                        refresh: bool = False) -> pd.DataFrame:
    """Real county access table: CDC PLACES joined with HRSA HPSA.

    ``state`` is a state abbreviation, or ``"all"`` for every U.S.
    county in CDC PLACES (2,957 counties in the
    2025 release; modeled measures are not available for every
    county-equivalent). Adds a transparent ``access_burden_score``
    (0-100, higher = worse): equal-weighted percentile ranks of
    uninsured share, transportation barriers, food insecurity,
    fair/poor health, and (when HRSA is included) HPSA designations
    per 100k population. Percentiles are computed within the
    requested geography — within-state for a state, nationally for
    ``"all"``. It is a ranking aid, not an official designation.
    See docs/methods.md. Adds ``national_rank`` (1 = highest burden)
    for the national table and ``state_rank`` within each state.
    """
    places = fetch_places(state, cache_dir=cache_dir, refresh=refresh)
    df = places.copy()
    components = []
    for col in ("access2_pct", "lacktrpt_pct", "foodinsecu_pct", "ghlth_pct"):
        if col in df:
            components.append(df[col].rank(pct=True))
    if include_hrsa:
        hpsa = fetch_hrsa_hpsa(state, cache_dir=cache_dir, refresh=refresh)
        df = df.merge(hpsa.drop(columns=["county"], errors="ignore"),
                      on="county_fips", how="left")
        for col in ("n_hpsa_designations", "max_hpsa_score",
                    "mean_hpsa_score", "hpsa_designation_population"):
            df[col] = df[col].fillna(0)
        df["hpsa_per_100k"] = (df["n_hpsa_designations"]
                               / df["population"] * 100_000).round(2)
        components.append(df["hpsa_per_100k"].rank(pct=True))
    df["access_burden_score"] = (
        pd.concat(components, axis=1).mean(axis=1) * 100).round(1)
    df = df.sort_values("access_burden_score",
                        ascending=False).reset_index(drop=True)
    df["national_rank"] = range(1, len(df) + 1)
    df["state_rank"] = (df.groupby("state")["access_burden_score"]
                        .rank(ascending=False, method="first").astype(int))
    return df


def national_access_table(cache_dir: str | Path | None = None,
                          include_hrsa: bool = True,
                          refresh: bool = False) -> pd.DataFrame:
    """Every U.S. county ranked by access burden (CDC PLACES + HRSA).

    Thin wrapper over ``county_access_table("all")``; percentiles and
    ranks are national. Downloads are cached under
    ``~/.cache/accesskit`` after the first run.
    """
    return county_access_table("all", cache_dir=cache_dir,
                               include_hrsa=include_hrsa, refresh=refresh)


def state_summary(counties: pd.DataFrame) -> pd.DataFrame:
    """Per-state rollup of a county access table.

    Population-weighted mean burden score and measure rates, county
    counts, and the share of counties in the national top decile of
    burden. Sorted worst-first.
    """
    df = counties.copy()
    df["_pop"] = df["population"].fillna(0)
    top_decile = df["access_burden_score"].quantile(0.9)

    def _wmean(g: pd.DataFrame, col: str) -> float:
        w = g["_pop"]
        return float((g[col] * w).sum() / w.sum()) if w.sum() else np.nan

    rows = []
    for state, g in df.groupby("state"):
        rows.append({
            "state": state,
            "n_counties": len(g),
            "population": int(g["_pop"].sum()),
            "burden_pop_weighted": round(_wmean(g, "access_burden_score"), 1),
            "burden_median_county": round(
                float(g["access_burden_score"].median()), 1),
            "uninsured_pct_pop_weighted": round(_wmean(g, "access2_pct"), 1),
            "transport_barrier_pct_pop_weighted": round(
                _wmean(g, "lacktrpt_pct"), 1),
            "checkup_pct_pop_weighted": round(_wmean(g, "checkup_pct"), 1),
            "counties_in_national_top_decile": int(
                (g["access_burden_score"] >= top_decile).sum()),
            "share_counties_top_decile": round(
                float((g["access_burden_score"] >= top_decile).mean()), 3),
            "hpsa_designations": int(g.get("n_hpsa_designations",
                                           pd.Series(0, index=g.index)).sum()),
            "highest_burden_county": g.loc[
                g["access_burden_score"].idxmax(), "county"],
        })
    return (pd.DataFrame(rows)
            .sort_values("burden_pop_weighted", ascending=False)
            .reset_index(drop=True))
