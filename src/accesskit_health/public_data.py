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
import re
import ssl
import urllib.parse
import urllib.request
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

PLACES_DATASET = "swc5-untb"  # PLACES County Data, 2025 release
PLACES_2024_DATASET = "fu4u-a9bh"  # PLACES County Data, 2024 release
PLACES_GIS_RELEASES: tuple[tuple[int, int, str, bool], ...] = (
    (2020, 2018, "mssc-ksj7", False),
    (2021, 2019, "kmvs-jkvx", True),
    (2022, 2020, "xyst-f73f", True),
    (2023, 2021, "7cmc-7y5g", True),
)
PLACES_URL = f"https://data.cdc.gov/resource/{PLACES_DATASET}.json"
HRSA_HPSA_PC_URL = ("https://data.hrsa.gov/DataDownload/DD_Files/"
                    "BCD_HPSA_FCT_DET_PC.csv")
HRSA_HPSA_MH_URL = ("https://data.hrsa.gov/DataDownload/DD_Files/"
                    "BCD_HPSA_FCT_DET_MH.csv")
HRSA_HPSA_DH_URL = ("https://data.hrsa.gov/DataDownload/DD_Files/"
                    "BCD_HPSA_FCT_DET_DH.csv")
HRSA_MUA_URL = "https://data.hrsa.gov/DataDownload/DD_Files/MUA_DET.csv"
CHRR_2025_URL = ("https://www.countyhealthrankings.org/sites/default/files/"
                 "media/document/analytic_data2025.csv")
CHRR_2024_URL = ("https://www.countyhealthrankings.org/sites/default/files/"
                 "media/document/analytic_data2024.csv")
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
_PLACES_PAGE_SIZE = 50_000


def default_cache_dir() -> Path:
    """Resolve cache directory from ACCESSKIT_CACHE, XDG_CACHE_HOME, or ~/.cache."""
    if env := os.environ.get("ACCESSKIT_CACHE"):
        return Path(env)
    if xdg := os.environ.get("XDG_CACHE_HOME"):
        return Path(xdg) / "accesskit"
    return Path.home() / ".cache" / "accesskit"


def _ssl_context() -> ssl.SSLContext | None:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return None


def _urlopen(req: urllib.request.Request, timeout: int):
    ctx = _ssl_context()
    if ctx is not None:
        try:
            return urllib.request.urlopen(req, timeout=timeout, context=ctx)
        except TypeError:
            pass
    return urllib.request.urlopen(req, timeout=timeout)


def _download_file(url: str, dest: Path, timeout: int = 300) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with _urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    tmp.replace(dest)
    return dest


def _get_json(url: str, timeout: int = 60):
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with _urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_places(state: str = "all", measures: list[str] | None = None,
                 year: str | None = None,
                 cache_dir: str | Path | None = None,
                 refresh: bool = False,
                 *,
                 include_ci: bool = False,
                 dataset: str = PLACES_DATASET) -> pd.DataFrame:
    """CDC PLACES county measures, one row per county.

    ``state`` is a state abbreviation or ``"all"`` for every U.S.
    county in CDC PLACES (2,956 counties in the
    2025 release; modeled measures are not available for every
    county-equivalent). No API key needed. The national table is cached
    as CSV under ``~/.cache/accesskit`` after the first download;
    pass ``refresh=True`` to re-download. Returns columns:
    county_fips, county, state, population, population_18plus,
    latitude, longitude, and one ``<measureid>_pct`` column per
    measure (crude prevalence %). When ``include_ci=True``, also
    pivots ``<measureid>_ci_low`` and ``<measureid>_ci_high`` plus
    ``measure_year_min`` / ``measure_year_max``.
    """
    state = state.upper()
    if state != "ALL" and state not in STATE_FIPS:
        raise ValueError(f"unknown state abbreviation: {state!r}")
    measures = measures or DEFAULT_PLACES_MEASURES
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    cache_name = "places_national_ci.csv" if include_ci else "places_national.csv"
    cached = cache / cache_name
    if state == "ALL" and measures == DEFAULT_PLACES_MEASURES \
            and not year and dataset == PLACES_DATASET \
            and cached.exists() and not refresh:
        return pd.read_csv(cached, dtype={"county_fips": str})
    select_cols = ("locationid,locationname,stateabbr,totalpopulation,"
                   "totalpop18plus,measureid,data_value,geolocation,year")
    if include_ci:
        select_cols += ",low_confidence_limit,high_confidence_limit"
    base_url = f"https://data.cdc.gov/resource/{dataset}.json"
    rows: list[dict] = []
    offset = 0
    while True:
        params = {
            "$limit": str(_PLACES_PAGE_SIZE),
            "$offset": str(offset),
            "$order": "locationid,measureid",
            "datavaluetypeid": "CrdPrv",
            "$where": "measureid in(%s)" % ",".join(f"'{m}'" for m in measures),
            "$select": select_cols,
        }
        if state != "ALL":
            params["stateabbr"] = state
        if year:
            params["year"] = str(year)
        url = base_url + "?" + urllib.parse.urlencode(params)
        chunk = _get_json(url, timeout=180)
        if not chunk:
            break
        rows.extend(chunk)
        if len(chunk) < _PLACES_PAGE_SIZE:
            break
        offset += _PLACES_PAGE_SIZE
    if not rows:
        raise RuntimeError(f"CDC PLACES returned no rows for state {state}")
    df = pd.DataFrame(rows)
    # PLACES includes a national-total row (stateabbr="US"); drop it.
    df = df[df["stateabbr"] != "US"]
    df["data_value"] = pd.to_numeric(df["data_value"], errors="coerce")
    wide = df.pivot_table(index="locationid", columns="measureid",
                          values="data_value", aggfunc="first")
    wide.columns = [f"{c.lower()}_pct" for c in wide.columns]
    if include_ci:
        for raw_col, suffix in (("low_confidence_limit", "ci_low"),
                                ("high_confidence_limit", "ci_high")):
            if raw_col in df.columns:
                df[raw_col] = pd.to_numeric(df[raw_col], errors="coerce")
                ci_wide = df.pivot_table(index="locationid", columns="measureid",
                                         values=raw_col, aggfunc="first")
                ci_wide.columns = [f"{c.lower()}_{suffix}" for c in ci_wide.columns]
                wide = wide.join(ci_wide)
    meta = df.drop_duplicates("locationid").set_index("locationid")
    out = pd.DataFrame(index=wide.index)
    out["county_fips"] = wide.index
    out["county"] = meta["locationname"]
    out["state"] = meta["stateabbr"]
    out["population"] = pd.to_numeric(meta["totalpopulation"], errors="coerce")
    out["population_18plus"] = pd.to_numeric(meta["totalpop18plus"],
                                             errors="coerce")
    if include_ci and "year" in df.columns:
        yrs = pd.to_numeric(df["year"], errors="coerce")
        yr_grp = yrs.groupby(df["locationid"])
        out["measure_year_min"] = yr_grp.min()
        out["measure_year_max"] = yr_grp.max()
    coords = meta["geolocation"].apply(
        lambda g: g.get("coordinates", [np.nan, np.nan])
        if isinstance(g, dict) else [np.nan, np.nan])
    out["longitude"] = coords.apply(lambda c: c[0])
    out["latitude"] = coords.apply(lambda c: c[1])
    out = out.join(wide).reset_index(drop=True)
    out = out.sort_values(["state", "county"]).reset_index(drop=True)
    if state == "ALL" and measures == DEFAULT_PLACES_MEASURES \
            and not year and dataset == PLACES_DATASET:
        cache.mkdir(parents=True, exist_ok=True)
        out.to_csv(cached, index=False)
    return out


def fetch_hrsa_hpsa(state: str = "all",
                    cache_dir: str | Path | None = None,
                    refresh: bool = False,
                    *,
                    detailed: bool = False) -> pd.DataFrame:
    """HRSA primary-care HPSA designations aggregated by county.

    ``state`` is a state abbreviation or ``"all"`` for the whole U.S.
    Downloads the public HRSA CSV once (~50 MB) and caches it; later
    calls reuse the cache. Returns one row per county with HPSA
    designations: county_fips, county, n_hpsa_designations,
    max_hpsa_score, mean_hpsa_score, hpsa_designation_population.
    When ``detailed=True``, also computes ``n_unique_hpsa_ids``,
    ``n_geographic_hpsa``, ``n_population_hpsa``, ``n_facility_hpsa``,
    ``total_hpsa_shortage_fte``, and ``total_underserved_population``.
    Counties with no designation are absent (join and fill 0).
    """
    state = state.upper()
    if state != "ALL" and state not in STATE_FIPS:
        raise ValueError(f"unknown state abbreviation: {state!r}")
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    cached = cache / "BCD_HPSA_FCT_DET_PC.csv"
    if refresh or not cached.exists():
        _download_file(HRSA_HPSA_PC_URL, cached, timeout=300)
    fips_col = ("State and County Federal Information Processing "
                "Standard Code")
    usecols = ["Primary State Abbreviation", "HPSA Status", "HPSA Score",
               "HPSA Designation Population", "Common County Name", fips_col]
    if detailed:
        usecols = usecols + [
            "HPSA ID", "Designation Type", "HPSA Shortage",
            "HPSA Estimated Underserved Population",
        ]
    df = pd.read_csv(cached, usecols=usecols, dtype=str, low_memory=False)
    df = df[df["HPSA Status"] == "Designated"].copy()
    if state != "ALL":
        df = df[df["Primary State Abbreviation"] == state]
    base_cols = ["county_fips", "county", "n_hpsa_designations",
                 "max_hpsa_score", "mean_hpsa_score",
                 "hpsa_designation_population"]
    det_cols = ["n_unique_hpsa_ids", "n_geographic_hpsa",
                "n_population_hpsa", "n_facility_hpsa",
                "total_hpsa_shortage_fte", "total_underserved_population"]
    if df.empty:
        return pd.DataFrame(columns=base_cols + (det_cols if detailed else []))
    df["county_fips"] = df[fips_col].str.zfill(5)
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
    if detailed:
        df["shortage_fte"] = pd.to_numeric(df["HPSA Shortage"], errors="coerce")
        df["underserved_pop"] = pd.to_numeric(
            df["HPSA Estimated Underserved Population"], errors="coerce")
        uniq = df.drop_duplicates(subset=["county_fips", "HPSA ID"]).copy()
        dtype_l = uniq["Designation Type"].fillna("").str.lower()
        uniq["is_geo"] = dtype_l.str.contains("geographic", na=False).astype(int)
        uniq["is_pop"] = dtype_l.str.contains("population", na=False).astype(int)
        uniq["is_fac"] = (~dtype_l.str.contains("geographic|population", na=False)
                          & dtype_l.ne("")).astype(int)
        det = uniq.groupby("county_fips").agg(
            n_unique_hpsa_ids=("HPSA ID", "nunique"),
            n_geographic_hpsa=("is_geo", "sum"),
            n_population_hpsa=("is_pop", "sum"),
            n_facility_hpsa=("is_fac", "sum"),
            total_hpsa_shortage_fte=("shortage_fte", "sum"),
            total_underserved_population=("underserved_pop", "sum"),
        ).reset_index()
        out = out.merge(det, on="county_fips", how="left")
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
    ref = resources.files("accesskit_health").joinpath(
        "data", "sample_places_ca.csv")
    with resources.as_file(ref) as path:
        return pd.read_csv(path, dtype={"county_fips": str})


def _parse_ci_pair(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    lo: list[float] = []
    hi: list[float] = []
    pat = re.compile(r"([-+]?\d*\.?\d+)\s*[,;]\s*([-+]?\d*\.?\d+)")
    for val in series:
        m = pat.search("" if pd.isna(val) else str(val))
        if m:
            lo.append(float(m.group(1)))
            hi.append(float(m.group(2)))
        else:
            lo.append(np.nan)
            hi.append(np.nan)
    return pd.Series(lo, dtype=float), pd.Series(hi, dtype=float)


def fetch_places_panel(
    cache_dir: str | Path | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Download and cache the 6-wave longitudinal CDC PLACES county panel (2020-2025).

    Combines historical GIS county releases (2020-2023 releases / BRFSS 2018-2021)
    with full Socrata 95%-CI releases (2024 and 2025 / BRFSS 2022-2023) without
    requiring an API key. Results are cached under ``places_longitudinal_2020_2025.csv``.
    """
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    cached = cache / "places_longitudinal_2020_2025.csv"
    if cached.exists() and not refresh:
        return pd.read_csv(cached, dtype={"county_fips": str}, low_memory=False)

    waves: list[pd.DataFrame] = []
    for release_yr, brfss_yr, ds_id, has_ghlth in PLACES_GIS_RELEASES:
        sel = [
            "countyfips", "stateabbr", "countyname", "totalpopulation",
            "access2_crudeprev", "access2_crude95ci",
            "checkup_crudeprev", "diabetes_crudeprev",
        ]
        if has_ghlth:
            sel.append("ghlth_crudeprev")
        url = (
            f"https://data.cdc.gov/resource/{ds_id}.csv?"
            + urllib.parse.urlencode({"$limit": "5000", "$select": ",".join(sel)})
        )
        raw_path = cache / f"places_{release_yr}_gis.csv"
        if refresh or not raw_path.exists():
            _download_file(url, raw_path, timeout=120)
        df = pd.read_csv(raw_path, dtype={"countyfips": str}, low_memory=False)
        df["county_fips"] = (
            df["countyfips"].astype(str)
            .str.replace(r"\.0$", "", regex=True).str.strip().str.zfill(5)
        )
        df = df[
            df["county_fips"].str.match(r"^\d{5}$")
            & ~df["county_fips"].str.endswith("000")
        ].copy()
        if "access2_crude95ci" in df.columns:
            ci_lo, ci_hi = _parse_ci_pair(df["access2_crude95ci"])
        else:
            ci_lo = pd.Series(np.nan, index=df.index, dtype=float)
            ci_hi = pd.Series(np.nan, index=df.index, dtype=float)
        waves.append(pd.DataFrame({
            "county_fips": df["county_fips"].to_numpy(),
            "state": df["stateabbr"].astype(str).str.strip().to_numpy(),
            "county": df["countyname"].astype(str).str.strip().to_numpy(),
            "release_year": release_yr,
            "brfss_year": brfss_yr,
            "population": pd.to_numeric(df["totalpopulation"], errors="coerce").to_numpy(),
            "access2_pct": pd.to_numeric(df["access2_crudeprev"], errors="coerce").to_numpy(),
            "access2_ci_low": ci_lo.to_numpy(),
            "access2_ci_high": ci_hi.to_numpy(),
            "checkup_pct": pd.to_numeric(df["checkup_crudeprev"], errors="coerce").to_numpy() if "checkup_crudeprev" in df.columns else np.nan,
            "diabetes_pct": pd.to_numeric(df["diabetes_crudeprev"], errors="coerce").to_numpy() if "diabetes_crudeprev" in df.columns else np.nan,
            "ghlth_pct": pd.to_numeric(df["ghlth_crudeprev"], errors="coerce").to_numpy() if "ghlth_crudeprev" in df.columns else np.nan,
            "lacktrpt_pct": np.nan,
            "foodinsecu_pct": np.nan,
            "housinsecu_pct": np.nan,
            "disability_pct": np.nan,
        }))

    for release_yr, brfss_yr, ds_id in (
        (2024, 2022, PLACES_2024_DATASET),
        (2025, 2023, PLACES_DATASET),
    ):
        raw_24_path = cache / f"places_{release_yr}_national_ci.csv"
        if ds_id == PLACES_2024_DATASET and raw_24_path.exists() and not refresh:
            df = pd.read_csv(raw_24_path, dtype={"county_fips": str}, low_memory=False)
        else:
            df = fetch_places("all", include_ci=True, cache_dir=cache, refresh=refresh, dataset=ds_id)
            if ds_id == PLACES_2024_DATASET:
                df.to_csv(raw_24_path, index=False)
        df = df.copy()
        df["county_fips"] = (
            df["county_fips"].astype(str)
            .str.replace(r"\.0$", "", regex=True).str.strip().str.zfill(5)
        )
        df = df[
            df["county_fips"].str.match(r"^\d{5}$")
            & ~df["county_fips"].str.endswith("000")
        ].copy()
        waves.append(pd.DataFrame({
            "county_fips": df["county_fips"].to_numpy(),
            "state": df["state"].astype(str).str.strip().to_numpy(),
            "county": df["county"].astype(str).str.strip().to_numpy(),
            "release_year": release_yr,
            "brfss_year": brfss_yr,
            "population": pd.to_numeric(df["population"], errors="coerce").to_numpy(),
            "access2_pct": pd.to_numeric(df["access2_pct"], errors="coerce").to_numpy(),
            "access2_ci_low": pd.to_numeric(df.get("access2_ci_low", np.nan), errors="coerce").to_numpy(),
            "access2_ci_high": pd.to_numeric(df.get("access2_ci_high", np.nan), errors="coerce").to_numpy(),
            "checkup_pct": pd.to_numeric(df.get("checkup_pct", np.nan), errors="coerce").to_numpy(),
            "diabetes_pct": pd.to_numeric(df.get("diabetes_pct", np.nan), errors="coerce").to_numpy(),
            "ghlth_pct": pd.to_numeric(df.get("ghlth_pct", np.nan), errors="coerce").to_numpy(),
            "lacktrpt_pct": pd.to_numeric(df.get("lacktrpt_pct", np.nan), errors="coerce").to_numpy(),
            "foodinsecu_pct": pd.to_numeric(df.get("foodinsecu_pct", np.nan), errors="coerce").to_numpy(),
            "housinsecu_pct": pd.to_numeric(df.get("housinsecu_pct", np.nan), errors="coerce").to_numpy(),
            "disability_pct": pd.to_numeric(df.get("disability_pct", np.nan), errors="coerce").to_numpy(),
        }))

    panel = (
        pd.concat(waves, ignore_index=True)
        .sort_values(["county_fips", "brfss_year"])
        .reset_index(drop=True)
    )
    panel.to_csv(cached, index=False)
    return panel


def _agg_hrsa_discipline(path: Path, prefix: str) -> pd.DataFrame:
    fips_col = "State and County Federal Information Processing Standard Code"
    df = pd.read_csv(
        path,
        usecols=["HPSA Status", "HPSA Score", fips_col],
        dtype=str,
        low_memory=False,
    )
    df = df[df["HPSA Status"] == "Designated"].copy()
    df["county_fips"] = (
        df[fips_col].astype(str)
        .str.replace(r"\.0$", "", regex=True).str.strip().str.zfill(5)
    )
    df = df[
        df["county_fips"].str.match(r"^\d{5}$")
        & ~df["county_fips"].str.endswith("000")
    ].copy()
    df["score"] = pd.to_numeric(df["HPSA Score"], errors="coerce")
    return df.groupby("county_fips").agg(
        **{
            f"{prefix}_hpsa_max": ("score", "max"),
            f"{prefix}_hpsa_count": ("score", "size"),
        }
    ).reset_index()


def fetch_hrsa_multidiscipline(
    cache_dir: str | Path | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Download and aggregate HRSA PC, Mental Health, Dental HPSAs and MUA/P by county."""
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    cached = cache / "hrsa_multidiscipline_county.csv"
    if cached.exists() and not refresh:
        return pd.read_csv(cached, dtype={"county_fips": str}, low_memory=False)

    sources = {
        "pc": (cache / "BCD_HPSA_FCT_DET_PC.csv", HRSA_HPSA_PC_URL),
        "mh": (cache / "BCD_HPSA_FCT_DET_MH.csv", HRSA_HPSA_MH_URL),
        "dh": (cache / "BCD_HPSA_FCT_DET_DH.csv", HRSA_HPSA_DH_URL),
        "mua": (cache / "MUA_DET.csv", HRSA_MUA_URL),
    }
    for path, url in sources.values():
        if refresh or not path.exists():
            _download_file(url, path, timeout=300)

    pc = _agg_hrsa_discipline(sources["pc"][0], "pc")
    mh = _agg_hrsa_discipline(sources["mh"][0], "mh")
    dh = _agg_hrsa_discipline(sources["dh"][0], "dh")

    mua_fips_col = "State and County Federal Information Processing Standard Code"
    mua_raw = pd.read_csv(
        sources["mua"][0],
        usecols=["MUA/P Status Description", "IMU Score", mua_fips_col],
        dtype=str,
        low_memory=False,
    )
    mua_raw = mua_raw[mua_raw["MUA/P Status Description"] == "Designated"].copy()
    mua_raw["county_fips"] = (
        mua_raw[mua_fips_col].astype(str)
        .str.replace(r"\.0$", "", regex=True).str.strip().str.zfill(5)
    )
    mua_raw = mua_raw[
        mua_raw["county_fips"].str.match(r"^\d{5}$")
        & ~mua_raw["county_fips"].str.endswith("000")
    ].copy()
    mua_raw["imu"] = pd.to_numeric(mua_raw["IMU Score"], errors="coerce")
    mua = mua_raw.groupby("county_fips").agg(
        mua_min_imu=("imu", "min"),
        mua_count=("imu", "size"),
    ).reset_index()
    mua["mua_designated"] = 1

    multi = (
        pc.merge(mh, on="county_fips", how="outer")
        .merge(dh, on="county_fips", how="outer")
        .merge(mua, on="county_fips", how="outer")
    )
    for col in ("pc_hpsa_count", "mh_hpsa_count", "dh_hpsa_count", "mua_count", "mua_designated"):
        multi[col] = multi[col].fillna(0).astype(int)

    multi["compound_shortage_disciplines"] = (
        (multi["pc_hpsa_count"] > 0).astype(int)
        + (multi["mh_hpsa_count"] > 0).astype(int)
        + (multi["dh_hpsa_count"] > 0).astype(int)
        + (multi["mua_designated"] > 0).astype(int)
    )
    comp_df = pd.DataFrame({
        "pc": (multi["pc_hpsa_max"] / 25.0 * 100.0).clip(0, 100),
        "mh": (multi["mh_hpsa_max"] / 25.0 * 100.0).clip(0, 100),
        "dh": (multi["dh_hpsa_max"] / 26.0 * 100.0).clip(0, 100),
        "mua": np.where(
            multi["mua_designated"] > 0,
            ((62.0 - multi["mua_min_imu"].fillna(62.0)) / 62.0 * 100.0).clip(0, 100),
            np.nan,
        ),
    })
    multi["compound_shortage_index"] = comp_df.mean(axis=1, skipna=True).clip(0, 100).round(2)
    multi.to_csv(cached, index=False)
    return multi


def fetch_chrr(
    cache_dir: str | Path | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Download and cache County Health Rankings & Roadmaps 2024-2025 enriched table."""
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    cached = cache / "chrr_enriched_2024_2025.csv"
    if cached.exists() and not refresh:
        return pd.read_csv(cached, dtype={"county_fips": str}, low_memory=False)

    p25 = cache / "chrr_analytic_data2025.csv"
    p24 = cache / "chrr_analytic_data2024.csv"
    if refresh or not p25.exists():
        _download_file(CHRR_2025_URL, p25, timeout=180)
    if refresh or not p24.exists():
        _download_file(CHRR_2024_URL, p24, timeout=180)

    rename_map = {
        "v001_rawvalue": "premature_death",
        "v004_rawvalue": "pcp_rate",
        "v005_rawvalue": "preventable_hosp",
        "v023_rawvalue": "unemployment_pct",
        "v024_rawvalue": "child_poverty_pct",
        "v050_rawvalue": "mammography_pct",
        "v051_rawvalue": "chrr_population",
        "v058_rawvalue": "rural_pct",
        "v060_rawvalue": "chrr_diabetes_pct",
        "v062_rawvalue": "mh_provider_rate",
        "v063_rawvalue": "median_income",
        "v067_rawvalue": "drive_alone_pct",
        "v085_rawvalue": "sahie_uninsured_pct",
        "v088_rawvalue": "dentist_rate",
        "v131_rawvalue": "other_pcp_rate",
        "v133_rawvalue": "food_env_index",
        "v136_rawvalue": "severe_housing_pct",
        "v147_rawvalue": "life_expectancy",
        "v155_rawvalue": "flu_vax_pct",
        "v166_rawvalue": "broadband_pct",
    }
    cols25 = ["fipscode"] + list(rename_map.keys())
    c25 = pd.read_csv(p25, skiprows=[0], usecols=lambda c: c in cols25, dtype={"fipscode": str}, low_memory=False)
    c25["county_fips"] = c25["fipscode"].astype(str).str.strip().str.zfill(5)
    c25 = c25[~c25["county_fips"].str.endswith("000") & c25["county_fips"].str.match(r"^\d{5}$")].drop_duplicates("county_fips").copy()
    for k in rename_map:
        c25[k] = pd.to_numeric(c25[k], errors="coerce") if k in c25.columns else np.nan
    c25 = c25.rename(columns=rename_map)

    cols24 = ["fipscode", "v001_rawvalue", "v005_rawvalue", "v085_rawvalue", "v166_rawvalue"]
    c24 = pd.read_csv(p24, skiprows=[0], usecols=lambda c: c in cols24, dtype={"fipscode": str}, low_memory=False)
    c24["county_fips"] = c24["fipscode"].astype(str).str.strip().str.zfill(5)
    c24 = c24[~c24["county_fips"].str.endswith("000") & c24["county_fips"].str.match(r"^\d{5}$")].drop_duplicates("county_fips").copy()
    for k in cols24[1:]:
        c24[k] = pd.to_numeric(c24[k], errors="coerce") if k in c24.columns else np.nan
    c24 = c24.rename(columns={
        "v001_rawvalue": "premature_death_2024",
        "v005_rawvalue": "preventable_hosp_2024",
        "v085_rawvalue": "sahie_uninsured_pct_2024",
        "v166_rawvalue": "broadband_pct_2024",
    })

    chrr = c25[["county_fips"] + list(rename_map.values())].merge(
        c24[["county_fips", "premature_death_2024", "preventable_hosp_2024", "sahie_uninsured_pct_2024", "broadband_pct_2024"]],
        on="county_fips",
        how="left",
    )
    for prop_col in (
        "unemployment_pct", "child_poverty_pct", "mammography_pct", "rural_pct",
        "chrr_diabetes_pct", "drive_alone_pct", "sahie_uninsured_pct",
        "severe_housing_pct", "flu_vax_pct", "broadband_pct",
        "sahie_uninsured_pct_2024", "broadband_pct_2024",
    ):
        med = chrr[prop_col].dropna().median()
        if pd.notna(med) and med <= 1.0:
            chrr[prop_col] = chrr[prop_col] * 100.0

    for rate_col in ("pcp_rate", "mh_provider_rate", "dentist_rate", "other_pcp_rate"):
        med = chrr[rate_col].dropna().median()
        if pd.notna(med) and med < 0.1:
            chrr[f"{rate_col}_per100k"] = (chrr[rate_col] * 100_000.0).round(2)
        else:
            chrr[f"{rate_col}_per100k"] = chrr[rate_col].round(2)

    chrr["delta_preventable_hosp"] = chrr["preventable_hosp"] - chrr["preventable_hosp_2024"]
    chrr["delta_uninsured"] = chrr["sahie_uninsured_pct"] - chrr["sahie_uninsured_pct_2024"]
    chrr["delta_premature_death"] = chrr["premature_death"] - chrr["premature_death_2024"]
    chrr["delta_broadband"] = chrr["broadband_pct"] - chrr["broadband_pct_2024"]
    chrr.to_csv(cached, index=False)
    return chrr


def fetch_all_public_data(
    cache_dir: str | Path | None = None,
    refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Download and cache all five keyless U.S. federal datasets in one call.

    Returns a dictionary containing ``places`` (2025 CI), ``hrsa`` (detailed PC HPSA),
    ``places_panel`` (2020-2025 longitudinal), ``hrsa_multi`` (PC+MH+DH+MUA),
    and ``chrr`` (2024-2025 enriched County Health Rankings).
    """
    return {
        "places": fetch_places("all", include_ci=True, cache_dir=cache_dir, refresh=refresh),
        "hrsa": fetch_hrsa_hpsa("all", cache_dir=cache_dir, refresh=refresh, detailed=True),
        "places_panel": fetch_places_panel(cache_dir=cache_dir, refresh=refresh),
        "hrsa_multi": fetch_hrsa_multidiscipline(cache_dir=cache_dir, refresh=refresh),
        "chrr": fetch_chrr(cache_dir=cache_dir, refresh=refresh),
    }


_VALID_SCORING_MODES = {"strict", "legacy"}
_VALID_TIE_POLICIES = {"fips", "min", "average", "dense", "legacy_first"}
_VALID_MISSING_POLICIES = {"available_mean", "require_all", "min_components"}
_VALID_DUPLICATE_POLICIES = {"error", "legacy_keep"}
_VALID_HRSA_MISSING_POLICIES = {"preserve_na", "legacy_zero"}
_VALID_BOUNDARY_POLICIES = {"include_ties", "exclude_ties", "canonical_fips"}


def _normalize_fips(series: pd.Series) -> pd.Series:
    """Normalize county FIPS to 5-character zero-padded strings, preserving NA."""
    out = series.copy()
    mask = out.notna()
    out.loc[mask] = out.loc[mask].astype(str).str.strip().str.zfill(5)
    return out


def _compute_rank(scores: pd.Series, tie_policy: str) -> pd.Series:
    """Compute 1-based descending ranks on unrounded scores using ``tie_policy``."""
    valid = scores.notna()
    if tie_policy == "fips":
        out = pd.Series(pd.NA, index=scores.index, dtype="Int64")
        if valid.any():
            out.loc[valid] = np.arange(1, int(valid.sum()) + 1, dtype=np.int64)
        return out
    if tie_policy == "average":
        return scores.round(12).rank(
            ascending=False, method="average", na_option="keep")
    method = "first" if tie_policy == "legacy_first" else tie_policy
    return scores.round(12).rank(
        ascending=False, method=method, na_option="keep").astype("Int64")


def select_top_k(df: pd.DataFrame, k: int, *,
                 score_col: str = "access_burden_score_raw",
                 id_col: str = "county_fips",
                 boundary_policy: str = "include_ties",
                 higher_is_worse: bool = True) -> pd.DataFrame:
    """Select top-``k`` rows with an explicit boundary tie policy.

    ``boundary_policy`` controls ties at the cutoff rank ``k``:
    - ``"include_ties"``: include all rows tied at the k-th boundary score.
    - ``"exclude_ties"``: exclude tied rows at the boundary when including them
      would exceed ``k``.
    - ``"canonical_fips"``: break ties deterministically by ``id_col`` so
      exactly ``min(k, n_valid)`` rows are returned.
    """
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k!r}")
    if boundary_policy not in _VALID_BOUNDARY_POLICIES:
        raise ValueError(f"unknown boundary_policy: {boundary_policy!r}")
    if score_col not in df.columns:
        raise KeyError(f"missing score column: {score_col!r}")

    valid = df[df[score_col].notna()].copy()
    if k == 0 or valid.empty:
        return valid.iloc[0:0].copy()

    sort_cols = [score_col] + ([id_col] if id_col in valid.columns else [])
    asc = [not higher_is_worse] + ([True] if id_col in valid.columns else [])
    valid = valid.sort_values(
        by=sort_cols, ascending=asc, kind="mergesort").reset_index(drop=True)

    if boundary_policy == "canonical_fips" or k >= len(valid):
        return valid.iloc[:k].copy()

    scores = valid[score_col].astype(float)
    cutoff = float(scores.iloc[k - 1])
    next_val = float(scores.iloc[k])
    has_boundary_tie = abs(cutoff - next_val) <= 1e-12

    if boundary_policy == "include_ties":
        mask = (scores >= cutoff - 1e-12) if higher_is_worse else (scores <= cutoff + 1e-12)
        return valid.loc[mask].copy()

    # exclude_ties
    if not has_boundary_tie:
        return valid.iloc[:k].copy()
    mask = (scores > cutoff + 1e-12) if higher_is_worse else (scores < cutoff - 1e-12)
    return valid.loc[mask].copy()


def county_access_table(state: str = "all",
                        cache_dir: str | Path | None = None,
                        include_hrsa: bool = True,
                        refresh: bool = False,
                        *,
                        scoring_mode: str = "strict",
                        tie_policy: str | None = None,
                        missing_policy: str = "available_mean",
                        min_components: int = 1,
                        duplicate_fips: str | None = None,
                        hrsa_missing_policy: str | None = None) -> pd.DataFrame:
    """Real county access table: CDC PLACES joined with HRSA HPSA.

    ``state`` is a state abbreviation, or ``"all"`` for every U.S.
    county in CDC PLACES (2,956 counties in the
    2025 release; modeled measures are not available for every
    county-equivalent). Adds a transparent ``access_burden_score``
    (0-100, higher = worse): equal-weighted percentile ranks of
    uninsured share, transportation barriers, food insecurity,
    fair/poor health, and (when HRSA is included) HPSA designations
    per 100k population. Percentiles are computed within the
    requested geography — within-state for a state, nationally for
    ``"all"``. It is a ranking aid, not an official designation.
    See docs/methods.md.

    In default ``scoring_mode="strict"``, ranks are deterministic
    (sorted by unrounded ``access_burden_score_raw`` and ``county_fips``),
    invalid/zero populations yield ``NaN`` rather than ``inf`` for
    ``hpsa_per_100k``, duplicate ``county_fips`` raise ``ValueError``,
    unmatched HRSA counties preserve ``NaN`` for ``max_hpsa_score`` and
    ``mean_hpsa_score`` (distinguished via ``hrsa_matched``), and
    ``national_rank`` is populated only when ``state="all"``. Pass
    ``scoring_mode="legacy"`` to reproduce v0.3.0 behavior.
    """
    if scoring_mode not in _VALID_SCORING_MODES:
        raise ValueError(f"unknown scoring_mode: {scoring_mode!r}")
    if missing_policy not in _VALID_MISSING_POLICIES:
        raise ValueError(f"unknown missing_policy: {missing_policy!r}")
    if min_components < 1:
        raise ValueError(f"min_components must be >= 1, got {min_components!r}")

    if scoring_mode == "legacy":
        tie_policy = tie_policy or "legacy_first"
        duplicate_fips = duplicate_fips or "legacy_keep"
        hrsa_missing_policy = hrsa_missing_policy or "legacy_zero"
    else:
        tie_policy = tie_policy or "fips"
        duplicate_fips = duplicate_fips or "error"
        hrsa_missing_policy = hrsa_missing_policy or "preserve_na"

    if tie_policy not in _VALID_TIE_POLICIES:
        raise ValueError(f"unknown tie_policy: {tie_policy!r}")
    if duplicate_fips not in _VALID_DUPLICATE_POLICIES:
        raise ValueError(f"unknown duplicate_fips: {duplicate_fips!r}")
    if hrsa_missing_policy not in _VALID_HRSA_MISSING_POLICIES:
        raise ValueError(f"unknown hrsa_missing_policy: {hrsa_missing_policy!r}")

    places = fetch_places(state, cache_dir=cache_dir, refresh=refresh)
    df = places.copy()
    if "county_fips" in df.columns:
        df["county_fips"] = _normalize_fips(df["county_fips"])
        if duplicate_fips == "error" and df["county_fips"].duplicated().any():
            dups = df.loc[df["county_fips"].duplicated(keep=False),
                          "county_fips"].dropna().unique()[:5].tolist()
            raise ValueError(
                f"duplicate county_fips in PLACES table: {dups}")

    components = []
    for col in ("access2_pct", "lacktrpt_pct", "foodinsecu_pct", "ghlth_pct"):
        if col in df:
            components.append(df[col].rank(pct=True))

    if include_hrsa:
        hpsa = fetch_hrsa_hpsa(state, cache_dir=cache_dir, refresh=refresh).copy()
        if "county_fips" in hpsa.columns:
            hpsa["county_fips"] = _normalize_fips(hpsa["county_fips"])
            if duplicate_fips == "error" and hpsa["county_fips"].duplicated().any():
                dups = hpsa.loc[hpsa["county_fips"].duplicated(keep=False),
                                "county_fips"].dropna().unique()[:5].tolist()
                raise ValueError(
                    f"duplicate county_fips in HRSA table: {dups}")
        matched_fips = set(hpsa["county_fips"].dropna())
        if scoring_mode != "legacy":
            df["hrsa_matched"] = df["county_fips"].isin(matched_fips)
        df = df.merge(hpsa.drop(columns=["county"], errors="ignore"),
                      on="county_fips", how="left")
        if hrsa_missing_policy == "legacy_zero":
            for col in ("n_hpsa_designations", "max_hpsa_score",
                        "mean_hpsa_score", "hpsa_designation_population"):
                df[col] = df[col].fillna(0)
        else:
            df["n_hpsa_designations"] = (
                pd.to_numeric(df["n_hpsa_designations"], errors="coerce")
                .fillna(0).astype(int))
            unmatched = ~df["county_fips"].isin(matched_fips)
            df.loc[unmatched, "hpsa_designation_population"] = (
                df.loc[unmatched, "hpsa_designation_population"].fillna(0.0))

        pop = pd.to_numeric(df["population"], errors="coerce")
        if scoring_mode == "legacy":
            df["hpsa_per_100k"] = (
                df["n_hpsa_designations"] / pop * 100_000).round(2)
            components.append(df["hpsa_per_100k"].rank(pct=True))
        else:
            valid_pop = pop > 0
            hpsa_rate_raw = pd.Series(
                np.where(valid_pop,
                         df["n_hpsa_designations"] / pop * 100_000,
                         np.nan),
                index=df.index,
                dtype=float,
            )
            df["hpsa_per_100k"] = hpsa_rate_raw.round(2)
            components.append(hpsa_rate_raw.rank(pct=True))

    if not components:
        raise ValueError("no access burden component columns present")

    comp_df = pd.concat(components, axis=1)
    n_avail = comp_df.notna().sum(axis=1).astype(int)
    n_total = comp_df.shape[1]
    raw_score = comp_df.mean(axis=1) * 100.0
    if missing_policy == "require_all":
        raw_score = raw_score.where(n_avail == n_total, np.nan)
    else:
        raw_score = raw_score.where(n_avail >= min_components, np.nan)

    df["access_burden_score"] = raw_score.round(1)

    if scoring_mode == "legacy" and tie_policy == "legacy_first":
        df = df.sort_values("access_burden_score",
                            ascending=False).reset_index(drop=True)
        df["national_rank"] = range(1, len(df) + 1)
        df["state_rank"] = (df.groupby("state")["access_burden_score"]
                            .rank(ascending=False, method="first").astype(int))
        return df

    df["n_components_available"] = n_avail
    df["n_components_total"] = int(n_total)
    df["access_burden_score_raw"] = raw_score
    df["score_scope"] = (
        "national" if state.upper() == "ALL" else f"state:{state.upper()}")

    sort_cols = ["access_burden_score_raw"] + (
        ["county_fips"] if "county_fips" in df.columns else [])
    asc = [False] + ([True] if "county_fips" in df.columns else [])
    df = df.sort_values(
        by=sort_cols, ascending=asc, na_position="last",
        kind="mergesort").reset_index(drop=True)

    df["scope_rank"] = _compute_rank(
        df["access_burden_score_raw"], tie_policy)
    if state.upper() == "ALL":
        df["national_rank"] = df["scope_rank"]
    else:
        df["national_rank"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df["state_rank"] = df.groupby("state", sort=False)[
        "access_burden_score_raw"].transform(
        lambda s: _compute_rank(s, tie_policy))
    return df


def national_access_table(cache_dir: str | Path | None = None,
                          include_hrsa: bool = True,
                          refresh: bool = False,
                          **kwargs) -> pd.DataFrame:
    """Every U.S. county ranked by access burden (CDC PLACES + HRSA).

    Thin wrapper over ``county_access_table("all")``; percentiles and
    ranks are national. Downloads are cached under
    ``~/.cache/accesskit`` after the first run. Additional keyword
    arguments are forwarded to :func:`county_access_table`.
    """
    return county_access_table("all", cache_dir=cache_dir,
                               include_hrsa=include_hrsa, refresh=refresh,
                               **kwargs)


def state_summary(counties: pd.DataFrame, *,
                  legacy: bool = False) -> pd.DataFrame:
    """Per-state rollup of a county access table.

    Population-weighted mean burden score and measure rates, county
    counts, and the share of counties in the national top decile of
    burden. Sorted worst-first.
    """
    df = counties.copy()
    if legacy:
        df["_pop"] = df["population"].fillna(0)
        top_decile = df["access_burden_score"].quantile(0.9)

        def _wmean_legacy(g: pd.DataFrame, col: str) -> float:
            w = g["_pop"]
            return float((g[col] * w).sum() / w.sum()) if w.sum() else np.nan

        rows = []
        for state, g in df.groupby("state"):
            rows.append({
                "state": state,
                "n_counties": len(g),
                "population": int(g["_pop"].sum()),
                "burden_pop_weighted": round(_wmean_legacy(g, "access_burden_score"), 1),
                "burden_median_county": round(
                    float(g["access_burden_score"].median()), 1),
                "uninsured_pct_pop_weighted": round(_wmean_legacy(g, "access2_pct"), 1),
                "transport_barrier_pct_pop_weighted": round(
                    _wmean_legacy(g, "lacktrpt_pct"), 1),
                "checkup_pct_pop_weighted": round(_wmean_legacy(g, "checkup_pct"), 1),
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

    df["_pop"] = (pd.to_numeric(df["population"], errors="coerce")
                  .fillna(0.0).clip(lower=0.0))
    valid_scores = df["access_burden_score"].dropna()
    top_decile = float(valid_scores.quantile(0.9)) if len(valid_scores) else np.nan

    def _wmean(g: pd.DataFrame, col: str) -> float:
        if col not in g.columns:
            return np.nan
        vals = pd.to_numeric(g[col], errors="coerce")
        valid = vals.notna() & (g["_pop"] > 0)
        if not valid.any():
            return np.nan
        w = g.loc[valid, "_pop"]
        return float((vals.loc[valid] * w).sum() / w.sum())

    def _round_opt(val: float, digits: int) -> float:
        return round(float(val), digits) if pd.notna(val) else np.nan

    score_col = ("access_burden_score_raw"
                 if "access_burden_score_raw" in df.columns
                 else "access_burden_score")

    rows = []
    for state, g in df.groupby("state"):
        g_valid = g[g[score_col].notna()]
        if len(g_valid):
            sort_cols = [score_col] + (
                ["county_fips"] if "county_fips" in g_valid.columns
                else ["county"])
            asc = [False, True]
            top_row = g_valid.sort_values(
                by=sort_cols, ascending=asc, kind="mergesort").iloc[0]
            highest_county = top_row["county"]
        else:
            highest_county = np.nan

        med_score = (float(g["access_burden_score"].median())
                     if g["access_burden_score"].notna().any() else np.nan)
        if pd.notna(top_decile):
            top_dec_mask = g["access_burden_score"] >= top_decile
            n_top_dec = int(top_dec_mask.sum())
            share_top_dec = round(float(top_dec_mask.mean()), 3)
        else:
            n_top_dec = 0
            share_top_dec = np.nan

        hpsa_series = (
            pd.to_numeric(g["n_hpsa_designations"], errors="coerce").fillna(0)
            if "n_hpsa_designations" in g.columns
            else pd.Series(0, index=g.index))

        rows.append({
            "state": state,
            "n_counties": len(g),
            "population": int(g["_pop"].sum()),
            "burden_pop_weighted": _round_opt(
                _wmean(g, "access_burden_score"), 1),
            "burden_median_county": _round_opt(med_score, 1),
            "uninsured_pct_pop_weighted": _round_opt(
                _wmean(g, "access2_pct"), 1),
            "transport_barrier_pct_pop_weighted": _round_opt(
                _wmean(g, "lacktrpt_pct"), 1),
            "checkup_pct_pop_weighted": _round_opt(
                _wmean(g, "checkup_pct"), 1),
            "counties_in_national_top_decile": n_top_dec,
            "share_counties_top_decile": share_top_dec,
            "hpsa_designations": int(hpsa_series.sum()),
            "highest_burden_county": highest_county,
        })
    return (pd.DataFrame(rows)
            .sort_values("burden_pop_weighted", ascending=False,
                         na_position="last")
            .reset_index(drop=True))
