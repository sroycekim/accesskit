"""Standalone Starlette + Uvicorn backend API for the AccessKit web platform.

Run locally:
    accesskit-health web
    # or: python -m accesskit_health.server --host 127.0.0.1 --port 8509
"""

from __future__ import annotations

import argparse
import math
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import starlette.responses as responses
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

import accesskit_health.public_data as _pdmod
from .allocation import allocate_resources
from .fairness import subgroup_metrics
from .forecast import (
    _compute_wave_proxy_scores,
    backtest_trajectories,
    explain_county_drivers,
    explain_predictive_model,
    project_county_trajectories,
    recommend_county_actions,
)
from .io import load_community_csv
from .metrics import (
    build_feature_matrix,
    care_gap_rates,
    provider_ratios,
    shortage_score,
    travel_burden,
)
from .models import calibration_slope_intercept, calibration_table, train_baseline
from .public_data import (
    county_access_table,
    default_cache_dir,
    fetch_chrr,
    fetch_hrsa_hpsa,
    fetch_hrsa_multidiscipline,
    fetch_places,
    fetch_places_panel,
    load_sample_counties,
    select_top_k,
    state_summary,
)
from .spatial import compare_border_effect, haversine_distance_km, two_step_fca
from .synthetic import CommunityConfig, generate_community
from .uncertainty import (
    empirical_bayes_shrink,
    estimate_se_from_ci,
    monte_carlo_rank_stability,
    top_k_stability_metrics,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
_GEOJSON_URL = (
    "https://raw.githubusercontent.com/plotly/datasets/master/"
    "geojson-counties-fips.json"
)


def _get_version() -> str:
    from . import __version__

    return str(__version__)


def _norm_fips(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.strip()
        .str.zfill(5)
    )


def _clean(obj: Any) -> Any:
    """Recursively sanitize NumPy/Pandas scalars and NaN/Inf into JSON-safe types."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_clean(v) for v in obj.tolist()]
    if isinstance(obj, pd.Series):
        return [_clean(v) for v in obj.tolist()]
    if isinstance(obj, pd.DataFrame):
        return [_clean(rec) for rec in obj.to_dict(orient="records")]
    if pd.isna(obj):
        return None
    return obj


def _json_resp(payload: Any, status_code: int = 200) -> responses.JSONResponse:
    return responses.JSONResponse(_clean(payload), status_code=status_code)


def _safe_float(val: Any, default: float | None = None) -> float | None:
    try:
        v = float(val)
        return default if (math.isnan(v) or math.isinf(v)) else v
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    f = _safe_float(val)
    return default if f is None else int(f)


class DataStore:
    """Thread-safe in-memory federal dataset loader and analytical result cache."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._cache_dir = cache_dir
        self._bundle: dict[str, Any] | None = None
        self._scored_cache: dict[tuple[Any, ...], pd.DataFrame] = {}
        self._forecast_cache: dict[tuple[Any, ...], dict[str, pd.DataFrame]] = {}
        self._backtest_cache: dict[float, dict[str, Any]] = {}
        self._spatial_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._xai_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

    def cache_dir(self) -> Path:
        return self._cache_dir if self._cache_dir is not None else default_cache_dir()

    def load_bundle(self, refresh: bool = False) -> dict[str, Any]:
        with self._lock:
            if self._bundle is not None and not refresh:
                return self._bundle
            cache = self.cache_dir()
            source_note = "CDC PLACES 2025 (BRFSS 2023) + HRSA Primary Care HPSA"
            is_offline = False
            try:
                places = fetch_places("all", include_ci=True, cache_dir=cache, refresh=refresh)
                hrsa = fetch_hrsa_hpsa("all", cache_dir=cache, detailed=True, refresh=refresh)
            except Exception as exc:  # pragma: no cover - offline fallback
                places = load_sample_counties().copy()
                hrsa = pd.DataFrame(
                    columns=[
                        "county_fips",
                        "county",
                        "n_hpsa_designations",
                        "max_hpsa_score",
                        "mean_hpsa_score",
                        "hpsa_designation_population",
                        "n_unique_hpsa_ids",
                        "n_geographic_hpsa",
                        "n_population_hpsa",
                        "n_facility_hpsa",
                        "total_hpsa_shortage_fte",
                        "total_underserved_population",
                    ]
                )
                source_note = f"Offline bundled CA sample ({type(exc).__name__})"
                is_offline = True

            places = places.copy()
            places["county_fips"] = _norm_fips(places["county_fips"])
            if len(hrsa):
                hrsa = hrsa.copy()
                hrsa["county_fips"] = _norm_fips(hrsa["county_fips"])

            places_panel = None
            try:
                places_panel = fetch_places_panel(cache_dir=cache, refresh=refresh)
                places_panel["county_fips"] = _norm_fips(places_panel["county_fips"])
            except Exception:  # pragma: no cover - network-offline safeguard
                places_panel = None

            hrsa_multi = None
            try:
                hrsa_multi = fetch_hrsa_multidiscipline(cache_dir=cache, refresh=refresh)
                hrsa_multi["county_fips"] = _norm_fips(hrsa_multi["county_fips"])
            except Exception:  # pragma: no cover - network-offline safeguard
                hrsa_multi = None

            chrr_df = None
            try:
                chrr_df = fetch_chrr(cache_dir=cache, refresh=refresh)
                chrr_df["county_fips"] = _norm_fips(chrr_df["county_fips"])
            except Exception:  # pragma: no cover - network-offline safeguard
                chrr_df = None

            self._bundle = {
                "places": places,
                "hrsa": hrsa,
                "places_panel": places_panel,
                "hrsa_multi": hrsa_multi,
                "chrr": chrr_df,
                "source_note": source_note,
                "is_offline": is_offline,
            }
            if refresh:
                self._scored_cache.clear()
                self._forecast_cache.clear()
                self._backtest_cache.clear()
                self._spatial_cache.clear()
                self._xai_cache.clear()
            return self._bundle

    def score_counties(
        self,
        state_scope: str = "ALL",
        include_hrsa: bool = True,
        scoring_mode: str = "strict",
        tie_policy: str = "fips",
        missing_policy: str = "available_mean",
    ) -> pd.DataFrame:
        key = (state_scope.upper(), bool(include_hrsa), scoring_mode, tie_policy, missing_policy)
        with self._lock:
            if key in self._scored_cache:
                return self._scored_cache[key]

        bundle = self.load_bundle()
        places_all: pd.DataFrame = bundle["places"]
        hrsa_all: pd.DataFrame = bundle["hrsa"]

        with self._lock:
            if key in self._scored_cache:
                return self._scored_cache[key]
            orig_places, orig_hrsa = _pdmod.fetch_places, _pdmod.fetch_hrsa_hpsa
            try:
                if state_scope.upper() == "ALL":
                    p_sub, h_sub = places_all.copy(), hrsa_all.copy()
                else:
                    p_sub = places_all[places_all["state"] == state_scope.upper()].copy()
                    valid_fips = set(p_sub["county_fips"])
                    h_sub = hrsa_all[hrsa_all["county_fips"].isin(valid_fips)].copy()
                _pdmod.fetch_places = lambda *a, **k: p_sub.copy()
                _pdmod.fetch_hrsa_hpsa = lambda *a, **k: h_sub.copy()
                df = county_access_table(
                    state_scope,
                    include_hrsa=include_hrsa,
                    scoring_mode=scoring_mode,
                    tie_policy=tie_policy if scoring_mode == "strict" else "legacy_first",
                    missing_policy=missing_policy,
                    min_components=1,
                )
            finally:
                _pdmod.fetch_places, _pdmod.fetch_hrsa_hpsa = orig_places, orig_hrsa

            df["county_fips"] = _norm_fips(df["county_fips"])
            pop = pd.to_numeric(df["population"], errors="coerce")
            if "n_hpsa_designations" in df.columns:
                df["hpsa_per_100k_raw"] = np.where(pop > 0, df["n_hpsa_designations"] / pop * 100_000, np.nan)
            df["missing_hrsn"] = (
                df.get("foodinsecu_pct", pd.Series(np.nan, index=df.index)).isna()
                | df.get("lacktrpt_pct", pd.Series(np.nan, index=df.index)).isna()
            )
            self._scored_cache[key] = df
            return df

    def enrich(self, df: pd.DataFrame) -> pd.DataFrame:
        bundle = self.load_bundle()
        out = df.copy()
        chrr_df: pd.DataFrame | None = bundle["chrr"]
        hrsa_multi: pd.DataFrame | None = bundle["hrsa_multi"]
        if chrr_df is not None:
            cols = [c for c in chrr_df.columns if c == "county_fips" or c not in out.columns]
            out = out.merge(chrr_df[cols], on="county_fips", how="left")
        if hrsa_multi is not None:
            cols = [c for c in hrsa_multi.columns if c == "county_fips" or c not in out.columns]
            out = out.merge(hrsa_multi[cols], on="county_fips", how="left")
        if "broadband_pct" in out.columns:
            out["broadband_deficit_pct"] = (
                100.0 - pd.to_numeric(out["broadband_pct"], errors="coerce")
            ).clip(0.0, 100.0)
        return out

    def forecast_scope(
        self,
        state_scope: str,
        damping: float,
        d_unins: float,
        d_trpt: float,
        d_food: float,
        hpsa_red: float,
    ) -> dict[str, pd.DataFrame]:
        key = (state_scope.upper(), round(damping, 3), round(d_unins, 2), round(d_trpt, 2), round(d_food, 2), round(hpsa_red, 2))
        with self._lock:
            if key in self._forecast_cache:
                return self._forecast_cache[key]
        strict_df = self.score_counties(state_scope, True, "strict")
        panel = self.load_bundle()["places_panel"]
        panel_scope = None
        if panel is not None:
            valid = set(strict_df["county_fips"])
            sub = panel[panel["county_fips"].isin(valid)]
            if len(sub) >= 15:
                panel_scope = sub
        policy_deltas = {
            "access2_pct": d_unins,
            "lacktrpt_pct": d_trpt,
            "foodinsecu_pct": d_food,
            "hpsa_scale": max(0.0, 1.0 - hpsa_red / 100.0),
        }
        res = project_county_trajectories(
            strict_df,
            history_panel=panel_scope,
            horizons=(1, 2, 5, 10),
            score_col="access_burden_score_raw",
            damping=damping,
            policy_deltas=policy_deltas,
            base_year=2025,
        )
        with self._lock:
            self._forecast_cache[key] = res
        return res

    def backtest(self, damping: float) -> dict[str, Any] | None:
        key = round(damping, 3)
        with self._lock:
            if key in self._backtest_cache:
                return self._backtest_cache[key]
        panel = self.load_bundle()["places_panel"]
        if panel is None:
            return None
        bt = backtest_trajectories(panel, holdout_years=1, damping=damping)
        summary = {k: bt[k] for k in ("mae", "rmse", "naive_persistence_mae", "coverage_80", "coverage_95", "n_counties", "train_years", "test_year")}
        with self._lock:
            self._backtest_cache[key] = summary
        return summary

    def spatial_scope(self, catchment_km: float, decay: str, gaussian_sigma: float, border_state: str) -> dict[str, Any]:
        key = (round(catchment_km, 1), decay, round(gaussian_sigma, 1), border_state.upper())
        with self._lock:
            if key in self._spatial_cache:
                return self._spatial_cache[key]
        nat = self.score_counties("ALL", True, "strict")
        chrr_df = self.load_bundle()["chrr"]
        work = nat.dropna(subset=["latitude", "longitude", "population"]).copy()
        conus = work[work["latitude"].between(23.0, 50.5) & work["longitude"].between(-126.0, -65.0)].copy().reset_index(drop=True)

        supply_source = "Illustrative proxy (cache CHR&R 2025 for AMA/AHRF PCPs)"
        pcp_col = "pcp_rate" if (chrr_df is not None and "pcp_rate" in chrr_df.columns) else "v004_rawvalue"
        pop_col = "chrr_population" if (chrr_df is not None and "chrr_population" in chrr_df.columns) else "v051_rawvalue"
        if chrr_df is not None and pcp_col in chrr_df.columns:
            keep = [c for c in ("county_fips", pcp_col, pop_col) if c in chrr_df.columns]
            conus = conus.merge(chrr_df[keep], on="county_fips", how="left")
            dem = pd.to_numeric(conus[pop_col], errors="coerce").fillna(conus["population"]) if pop_col in conus.columns else conus["population"]
            pcp_rate = pd.to_numeric(conus[pcp_col], errors="coerce").fillna(0.0)
            if pcp_rate.median() > 0.1:
                pcp_rate = pcp_rate / 100_000.0
            conus["demand_pop"] = np.maximum(dem, 0.0)
            conus["supply_pcp"] = np.maximum(pcp_rate * conus["demand_pop"], 0.0)
            supply_source = "CHR&R 2025 (AMA/AHRF Primary Care Physicians)"
        else:
            conus["demand_pop"] = np.maximum(pd.to_numeric(conus["population"], errors="coerce"), 0.0)
            conus["supply_pcp"] = conus["demand_pop"] * 0.0005

        dmat = haversine_distance_km(conus["latitude"].to_numpy(), conus["longitude"].to_numpy())
        fca = two_step_fca(
            conus["demand_pop"],
            conus["supply_pcp"],
            dmat,
            catchment_threshold=catchment_km,
            decay=decay,
            gaussian_sigma=gaussian_sigma,
        )
        conus["spatial_access_pcp_per_10k"] = fca["access_score"].values * 10_000.0

        be = pd.DataFrame()
        if border_state.upper() in set(conus["state"]):
            be = compare_border_effect(
                conus,
                border_state.upper(),
                demand_col="demand_pop",
                supply_col="supply_pcp",
                catchment_km=catchment_km,
                decay=decay,
                gaussian_sigma=gaussian_sigma,
            )
            be = be.merge(conus[["county_fips", "county", "population"]], on="county_fips", how="left")
            be["access_within_10k"] = be["access_within_state"] * 10_000.0
            be["access_cross_10k"] = be["access_cross_border"] * 10_000.0

        res = {"conus": conus, "border": be, "supply_source": supply_source}
        with self._lock:
            self._spatial_cache[key] = res
        return res


def _summarize_community(
    community: dict[str, pd.DataFrame],
    *,
    is_synthetic: bool,
    model_type: str = "logistic",
    class_weight: str | None = None,
    calibrate: str = "none",
) -> dict[str, Any]:
    residents, areas = community["residents"], community["areas"]
    providers = community.get("providers")
    ratios = provider_ratios(areas, providers if providers is not None and len(providers) else None)
    shortage = shortage_score(areas, residents)
    burden = travel_burden(residents)

    counts, edges = np.histogram(pd.to_numeric(residents["travel_minutes"], errors="coerce").dropna(), bins=24)
    hist_bins = [
        {"x": round(0.5 * (float(edges[i]) + float(edges[i + 1])), 2), "count": int(counts[i])}
        for i in range(len(counts))
    ]

    X, y = build_feature_matrix(community)
    model_out = train_baseline(X, y, model_type=model_type, class_weight=class_weight, calibrate=calibrate)
    met = model_out["metrics"]
    slope_int = calibration_slope_intercept(model_out["y_test"], model_out["y_prob"])
    cal_df = calibration_table(model_out["y_test"], model_out["y_prob"])

    fairness: dict[str, Any] = {}
    care_gaps: dict[str, Any] = {}
    test_res = residents.set_index("resident_id").loc[model_out["X_test"].index]
    for by in ("insurance", "sex"):
        if by in test_res.columns:
            fairness[by] = subgroup_metrics(test_res[by], model_out["y_test"], model_out["y_prob"]).round(3).reset_index().to_dict("records")
        if by in residents.columns:
            care_gaps[by] = care_gap_rates(residents, by).reset_index().to_dict("records")

    area_table = shortage.merge(ratios[["area_id", "share_accepting_new"]], on="area_id", how="left")
    return {
        "kpis": {
            "n_residents": int(len(residents)),
            "source_label": "Synthetic Community" if is_synthetic else "User Uploaded CSV",
            "preventive_uptake": float(residents["preventive_care_uptake"].mean()),
            "median_travel_min": float(burden["median_minutes"]),
            "p90_travel_min": float(burden["p90_minutes"]),
            "severe_shortage_areas": int((shortage["shortage_band"] == "severe shortage").sum()),
            "n_areas": int(len(areas)),
        },
        "travel_histogram": hist_bins,
        "top_shortage_areas": area_table.head(20).to_dict("records"),
        "model_metrics": {**met, "slope": slope_int["slope"], "intercept": slope_int["intercept"]},
        "calibration": cal_df.to_dict("records"),
        "fairness": fairness,
        "care_gaps": care_gaps,
    }


def create_app(cache_dir: Path | None = None) -> Starlette:
    """Build the standalone Starlette ASGI application."""
    store = DataStore(cache_dir=cache_dir)
    STATIC_DIR.mkdir(parents=True, exist_ok=True)

    async def index(_request: Request) -> responses.Response:
        idx = STATIC_DIR / "index.html"
        if not idx.exists():
            return responses.PlainTextResponse("AccessKit frontend assets missing.", status_code=500)
        return responses.FileResponse(idx, headers={"Cache-Control": "no-cache"})

    async def api_plotly_js(_request: Request) -> responses.Response:
        import plotly

        pj = Path(plotly.__file__).resolve().parent / "package_data" / "plotly.min.js"
        if pj.exists():
            return responses.FileResponse(
                pj,
                media_type="application/javascript",
                headers={"Cache-Control": "public, max-age=86400"},
            )
        return responses.RedirectResponse("https://cdn.plot.ly/plotly-2.35.2.min.js", status_code=307)

    async def api_geojson(_request: Request) -> responses.Response:
        cached = store.cache_dir() / "geojson-counties-fips.json"
        if cached.exists():
            return responses.FileResponse(cached, media_type="application/json")
        return responses.RedirectResponse(_GEOJSON_URL, status_code=307)

    async def api_bootstrap(request: Request) -> responses.Response:
        refresh = request.query_params.get("refresh", "0") == "1"
        bundle = store.load_bundle(refresh=refresh)
        places = bundle["places"]
        strict_nat = store.score_counties("ALL", True, "strict")
        states = sorted(places["state"].dropna().unique().tolist())
        all_counties = [
            {
                "fips": str(r["county_fips"]),
                "county": str(r["county"]),
                "state": str(r["state"]),
                "label": f"{r['county']}, {r['state']} ({r['county_fips']})",
                "score": float(r["access_burden_score"]),
                "rank": idx + 1,
            }
            for idx, (_, r) in enumerate(strict_nat.iterrows())
        ]
        n_panel = len(bundle["places_panel"]) if bundle["places_panel"] is not None else 0
        n_hrsa_m = len(bundle["hrsa_multi"]) if bundle["hrsa_multi"] is not None else 0
        n_chrr = len(bundle["chrr"]) if bundle["chrr"] is not None else 0

        ledger = [
            {
                "dataset": "CDC PLACES 2025 Release (BRFSS 2023)",
                "agency": "CDC / RWJF",
                "coverage": f"{len(places):,} counties (48 states + DC; KY & PA absent)",
                "role": "Baseline crude prevalence + 95% CIs, strict ranking & Monte Carlo draws",
            },
            {
                "dataset": "CDC PLACES Longitudinal Panel (2020–2025)",
                "agency": "CDC Socrata",
                "coverage": f"{n_panel:,} county-year rows (BRFSS 2018–2023)" if n_panel else "Not staged",
                "role": "6-wave OLS slope estimation, Empirical Bayes shrinkage, 2023 backtest",
            },
            {
                "dataset": "HRSA Tri-Discipline HPSAs (PC, MH, DH)",
                "agency": "HRSA BHW",
                "coverage": f"{n_hrsa_m:,} designated counties" if n_hrsa_m else f"{len(bundle['hrsa']):,} PC-HPSA counties",
                "role": "Primary Care, Mental Health, Dental shortages & compound shortage index",
            },
            {
                "dataset": "HRSA Medically Underserved Areas (MUA/P)",
                "agency": "HRSA BHW",
                "coverage": "Designated MUA/P service areas (IMU < 62)",
                "role": "Structural FQHC expansion & capital readiness triggers",
            },
            {
                "dataset": "County Health Rankings & Roadmaps (2024–2025)",
                "agency": "UWPHI / RWJF",
                "coverage": f"{n_chrr:,} counties (20 indicators + YoY deltas)" if n_chrr else "Not staged",
                "role": "Preventable Hospital Stays XAI, AMA PCP E2SFCA, broadband & rural guardrails",
            },
        ]
        return _json_resp(
            {
                "version": _get_version(),
                "states": states,
                "all_counties": all_counties,
                "source_note": bundle["source_note"],
                "is_offline": bundle["is_offline"],
                "fusion": {
                    "n_counties": int(len(places)),
                    "n_states": int(places["state"].nunique()),
                    "n_panel_rows": int(n_panel),
                    "n_hrsa_multi": int(n_hrsa_m),
                    "n_chrr": int(n_chrr),
                    "n_missing_hrsn": int(strict_nat["missing_hrsn"].sum()),
                },
                "ledger": ledger,
            }
        )

    async def api_explore(request: Request) -> responses.Response:
        q = request.query_params
        state_scope = q.get("state", "ALL").upper()
        scoring_mode = q.get("mode", "strict")
        if scoring_mode not in ("strict", "legacy"):
            scoring_mode = "strict"
        include_hrsa = q.get("include_hrsa", "1") == "1"
        tie_policy = q.get("tie_policy", "fips")
        missing_policy = q.get("missing_policy", "available_mean")
        budget_k = max(1, int(_safe_float(q.get("budget_k"), 100) or 100))
        boundary = q.get("boundary", "include_ties")

        df = store.score_counties(state_scope, include_hrsa, scoring_mode, tie_policy, missing_policy)
        strict_df = df if scoring_mode == "strict" else store.score_counties(state_scope, include_hrsa, "strict", "fips", missing_policy)
        enriched = store.enrich(df)
        score_col = "access_burden_score_raw" if "access_burden_score_raw" in enriched.columns else "access_burden_score"

        eff_k = min(budget_k, max(len(enriched), 1))
        selected = select_top_k(enriched, eff_k, score_col=score_col, boundary_policy=boundary) if len(enriched) else enriched

        # Audit Diff vs Legacy
        leg_df = store.score_counties(state_scope, include_hrsa, "legacy", "legacy_first", "available_mean")
        sel_s = set(select_top_k(strict_df, min(budget_k, len(strict_df)), score_col="access_burden_score_raw", boundary_policy="include_ties")["county_fips"]) if len(strict_df) else set()
        sel_l = set(leg_df.head(min(budget_k, len(leg_df)))["county_fips"])
        stab = top_k_stability_metrics(sel_s, sel_l) if (sel_s or sel_l) else {"jaccard": 1.0, "overlap": 0}
        comp = strict_df[["county_fips", "state_rank", "max_hpsa_score"]].merge(
            leg_df[["county_fips", "state_rank", "max_hpsa_score"]],
            on="county_fips",
            suffixes=("_strict", "_legacy"),
        )
        n_shifted = int((comp["state_rank_strict"].astype("Int64") != comp["state_rank_legacy"].astype("Int64")).sum())
        n_zero = int((comp["max_hpsa_score_strict"].isna() & (comp["max_hpsa_score_legacy"] == 0)).sum())

        # Compact map payload columns
        map_cols = [
            c
            for c in (
                "county_fips", "county", "state", "population", "access_burden_score", "access_burden_score_raw",
                "compound_shortage_index", "preventable_hosp", "broadband_deficit_pct", "access2_pct",
                "lacktrpt_pct", "foodinsecu_pct", "ghlth_pct", "hpsa_per_100k", "n_unique_hpsa_ids", "missing_hrsn",
            )
            if c in enriched.columns
        ]
        st_sum = state_summary(enriched, legacy=(scoring_mode == "legacy")).dropna(subset=["burden_pop_weighted", "population"]).head(30)
        tri_count = int((enriched["compound_shortage_disciplines"].fillna(0) >= 3).sum()) if "compound_shortage_disciplines" in enriched.columns else 0
        med_hosp = _safe_float(enriched["preventable_hosp"].median()) if "preventable_hosp" in enriched.columns and enriched["preventable_hosp"].notna().any() else None

        ranked_cols = [
            c
            for c in (
                "county_fips", "county", "state", "population", "access_burden_score",
                "state_rank", "national_rank", "access2_pct", "lacktrpt_pct", "foodinsecu_pct",
                "ghlth_pct", "max_hpsa_score", "compound_shortage_index", "preventable_hosp", "broadband_pct",
            )
            if c in enriched.columns
        ]
        county_index = (
            enriched[["county_fips", "county", "state", score_col]]
            .dropna(subset=[score_col])
            .sort_values(score_col, ascending=False)
        )

        return _json_resp(
            {
                "kpis": {
                    "n_counties": int(len(enriched)),
                    "population": int(enriched["population"].fillna(0).sum()),
                    "selected_count": int(len(selected)),
                    "budget_k": int(eff_k),
                    "cutoff_score": _safe_float(selected[score_col].min()) if len(selected) else None,
                    "tri_shortage_counties": tri_count,
                    "median_uninsured": _safe_float(enriched["access2_pct"].median()),
                    "median_prev_hosp": med_hosp,
                    "missing_hrsn": int(enriched["missing_hrsn"].sum()),
                },
                "audit_diff": {
                    "jaccard": float(stab["jaccard"]),
                    "overlap": int(stab["overlap"]),
                    "rank_shifted": n_shifted,
                    "zero_coerced": n_zero,
                },
                "map": {c: enriched[c].tolist() for c in map_cols},
                "treemap": st_sum.to_dict("records"),
                "county_index": [
                    {"fips": r["county_fips"], "label": f"{r['county']}, {r['state']} ({r['county_fips']})", "score": round(float(r[score_col]), 1)}
                    for _, r in county_index.iterrows()
                ],
                "top_selected_fips": selected["county_fips"].head(200).tolist(),
                "ranked_table": enriched[ranked_cols].head(150).to_dict("records"),
            }
        )

    async def api_county(request: Request) -> responses.Response:
        fips = request.path_params["fips"].strip().zfill(5)
        state_scope = request.query_params.get("state", "ALL").upper()
        scoring_mode = request.query_params.get("mode", "strict")
        df = store.score_counties(state_scope, True, scoring_mode)
        enriched = store.enrich(df)
        match = enriched[enriched["county_fips"] == fips]
        if match.empty:
            return _json_resp({"error": f"County {fips} not found in scope {state_scope}"}, status_code=404)
        crow = match.iloc[0]

        radar_specs = [
            ("Uninsured", "access2_pct"),
            ("Transport", "lacktrpt_pct"),
            ("Food Insec", "foodinsecu_pct"),
            ("Poor Health", "ghlth_pct"),
            ("Diabetes", "diabetes_pct"),
            ("PC HPSA", "pc_hpsa_max" if "pc_hpsa_max" in enriched.columns else "max_hpsa_score"),
            ("MH HPSA", "mh_hpsa_max"),
            ("No Broadband", "broadband_deficit_pct"),
        ]
        radar = []
        for lbl, col in radar_specs:
            if col in enriched.columns and enriched[col].notna().sum() >= 5:
                ranks = enriched[col].rank(pct=True, na_option="keep") * 100.0
                c_pct = ranks.loc[crow.name]
                if pd.notna(c_pct):
                    radar.append({"axis": lbl, "county_pct": float(c_pct), "median_pct": float(ranks.median())})

        ci_bars = []
        for lbl, stem in [
            ("Uninsured 18-64", "access2"),
            ("Transport", "lacktrpt"),
            ("Food Insec", "foodinsecu"),
            ("Housing", "housinsecu"),
            ("Poor Health", "ghlth"),
            ("Checkup", "checkup"),
        ]:
            pcol = f"{stem}_pct"
            if pcol in enriched.columns and pd.notna(crow.get(pcol)):
                v = float(crow[pcol])
                ci_bars.append(
                    {
                        "measure": lbl,
                        "value": v,
                        "ci_low": float(crow.get(f"{stem}_ci_low", v)) if pd.notna(crow.get(f"{stem}_ci_low")) else v,
                        "ci_high": float(crow.get(f"{stem}_ci_high", v)) if pd.notna(crow.get(f"{stem}_ci_high")) else v,
                        "scope_median": float(enriched[pcol].median()),
                    }
                )

        return _json_resp(
            {
                "county_fips": fips,
                "county": str(crow["county"]),
                "state": str(crow["state"]),
                "population": _safe_float(crow.get("population")),
                "access_burden_score": _safe_float(crow.get("access_burden_score_raw", crow.get("access_burden_score"))),
                "radar": radar,
                "ci_profile": ci_bars,
                "telemetry": {
                    "pc_hpsa_max": _safe_float(crow.get("pc_hpsa_max", crow.get("max_hpsa_score"))),
                    "mh_hpsa_max": _safe_float(crow.get("mh_hpsa_max")),
                    "dh_hpsa_max": _safe_float(crow.get("dh_hpsa_max")),
                    "mua_designated": _safe_int(crow.get("mua_designated"), 0),
                    "mua_min_imu": _safe_float(crow.get("mua_min_imu")),
                    "n_unique_hpsa_ids": _safe_int(crow.get("n_unique_hpsa_ids"), 0),
                    "broadband_pct": _safe_float(crow.get("broadband_pct")),
                    "rural_pct": _safe_float(crow.get("rural_pct")),
                    "pcp_rate_per100k": _safe_float(crow.get("pcp_rate_per100k")),
                    "preventable_hosp": _safe_float(crow.get("preventable_hosp")),
                    "life_expectancy": _safe_float(crow.get("life_expectancy")),
                },
            }
        )

    async def api_forecast(request: Request) -> responses.Response:
        q = request.query_params
        state_scope = q.get("state", "ALL").upper()
        def _qf(name: str, default: float) -> float:
            v = _safe_float(q.get(name))
            return default if v is None else v

        damping = min(0.98, max(0.50, _qf("damping", 0.82)))
        d_unins = _qf("d_unins", -3.0)
        d_trpt = _qf("d_trpt", -2.0)
        d_food = _qf("d_food", -2.0)
        hpsa_red = _qf("hpsa_red", 25.0)
        outcome = q.get("outcome", "preventable_hosp")

        strict_df = store.score_counties(state_scope, True, "strict")
        enriched = store.enrich(strict_df)
        score_col = "access_burden_score_raw" if "access_burden_score_raw" in enriched.columns else "access_burden_score"

        focus_fips = q.get("fips", "").strip().zfill(5)
        if not focus_fips or focus_fips not in set(enriched["county_fips"]):
            focus_fips = str(enriched.sort_values(score_col, ascending=False).iloc[0]["county_fips"])

        fc_res = store.forecast_scope(state_scope, damping, d_unins, d_trpt, d_food, hpsa_red)
        traj_df = fc_res["trajectories"]
        summ_df = fc_res["summary"]

        c_traj = traj_df[traj_df["county_fips"] == focus_fips].sort_values("horizon")
        c_summ = summ_df[summ_df["county_fips"] == focus_fips].iloc[0]
        c_row = enriched[enriched["county_fips"] == focus_fips].iloc[0]

        history_pts = []
        panel = store.load_bundle()["places_panel"]
        if panel is not None and len(panel):
            hp_scored = _compute_wave_proxy_scores(panel)
            chist = hp_scored[hp_scored["county_fips"] == focus_fips].sort_values("brfss_year").dropna(subset=["_wave_proxy_score"])
            if len(chist):
                # Level-anchor historical 4-indicator proxy to the 2025 5-component score so there is no step cliff at 2025.
                anchor_offset = float(c_summ["current_score"]) - float(chist["_wave_proxy_score"].iloc[-1])
                for _, r in chist.iterrows():
                    raw_p = float(r["_wave_proxy_score"])
                    anchored = float(np.clip(raw_p + anchor_offset, 0.0, 100.0))
                    history_pts.append(
                        {"year": int(r["brfss_year"]) + 2, "brfss_year": int(r["brfss_year"]), "score": anchored, "raw_proxy": raw_p}
                    )

        available_levers = {
            "access2_pct": bool(pd.notna(c_row.get("access2_pct"))),
            "lacktrpt_pct": bool(pd.notna(c_row.get("lacktrpt_pct"))),
            "foodinsecu_pct": bool(pd.notna(c_row.get("foodinsecu_pct"))),
            "hpsa": bool(pd.notna(c_row.get("hpsa_per_100k_raw")) or pd.notna(c_row.get("max_hpsa_score"))),
        }

        drv_res = explain_county_drivers(strict_df, focus_fips, reference="median")
        actions_df = recommend_county_actions(
            c_row, drv_res["drivers"], c_summ, chrr_row=c_row.to_dict(), hrsa_multi_row=c_row.to_dict()
        )

        # Sample up to 1,200 rows for 4-quadrant bubble chart while ensuring focus_fips is present.
        quad_all = summ_df.dropna(subset=["current_score", "delta_5y"]).copy()
        if len(quad_all) > 1200:
            samp = quad_all.sample(1199, random_state=42)
            if focus_fips not in set(samp["county_fips"]):
                samp = pd.concat([samp, quad_all[quad_all["county_fips"] == focus_fips]], ignore_index=True)
        else:
            samp = quad_all

        # Clinical Outcome XAI
        xai_out = None
        outcome_labels = {
            "preventable_hosp": "Preventable Hospital Stays (/100k Medicare)",
            "life_expectancy": "Life Expectancy (Years)",
            "premature_death": "Premature Death (YPLL / 100k)",
        }
        t_col = outcome if outcome in outcome_labels else "preventable_hosp"
        if t_col in enriched.columns and enriched[t_col].notna().sum() >= 50:
            xai_feats = [
                "access2_pct", "lacktrpt_pct", "foodinsecu_pct", "ghlth_pct", "diabetes_pct",
                "pcp_rate_per100k", "other_pcp_rate_per100k", "broadband_pct", "rural_pct",
                "child_poverty_pct", "compound_shortage_index",
            ]
            lbls = {
                "access2_pct": "Uninsured Adults (%)",
                "lacktrpt_pct": "Transport Barriers (%)",
                "foodinsecu_pct": "Food Insecurity (%)",
                "ghlth_pct": "Fair/Poor Health (%)",
                "diabetes_pct": "Diagnosed Diabetes (%)",
                "pcp_rate_per100k": "PCPs per 100k",
                "other_pcp_rate_per100k": "NP/PA Providers per 100k",
                "broadband_pct": "Household Broadband (%)",
                "rural_pct": "Rural Share (%)",
                "child_poverty_pct": "Child Poverty (%)",
                "compound_shortage_index": "HRSA Compound Shortage",
            }
            try:
                raw_xai = explain_predictive_model(
                    enriched, t_col, xai_feats, feature_labels=lbls, county_fips=focus_fips, n_repeats=6, seed=42
                )
                xai_out = {
                    "target_col": t_col,
                    "target_label": outcome_labels[t_col],
                    "metrics": raw_xai["metrics"],
                    "importances": raw_xai["importances"].head(10).to_dict("records"),
                    "local_explanations": raw_xai["local_explanations"].head(8).to_dict("records"),
                    "pdp": raw_xai["pdp_df"].to_dict("records"),
                    "caveat": raw_xai["caveat"],
                }
            except ValueError:
                xai_out = None

        bt = store.backtest(damping)
        brief_md = "\n".join(
            [
                f"# AccessKit County Forecast & Action Brief: {c_row['county']} County, {c_row['state']} ({focus_fips})",
                "",
                f"- **Regime:** {c_summ['regime']} (2025 Score: {c_summ['current_score']:.1f}/100, EB Slope: {c_summ['annual_slope_eb']:+.2f} pts/yr)",
                f"- **Forecast (phi={damping:.2f}):** +1Y `{c_summ['proj_1y']:.1f}` | +2Y `{c_summ['proj_2y']:.1f}` | +5Y `{c_summ['proj_5y']:.1f}` | +10Y `{c_summ['proj_10y']:.1f}` (95% PI width: {c_summ['ci95_width_10y']:.1f})",
                f"- **Policy Counterfactual 10Y:** `{c_summ['counterfactual_10y']:.1f}` ({c_summ['counterfactual_10y'] - c_summ['proj_10y']:+.1f} pts vs baseline)",
                "",
                "## Exact Additive Driver Attribution",
                drv_res["drivers"][["label", "raw_value", "percentile", "contribution"]].to_markdown(index=False),
                "",
                "## Action Playbook",
                actions_df[["horizon", "priority", "action_title", "trigger_driver", "readiness_guardrail"]].to_markdown(index=False),
            ]
        )

        return _json_resp(
            {
                "focus": {
                    "county_fips": focus_fips,
                    "county": str(c_row["county"]),
                    "state": str(c_row["state"]),
                    "regime": str(c_summ["regime"]),
                    "current_score": float(c_summ["current_score"]),
                    "annual_slope_eb": float(c_summ["annual_slope_eb"]),
                    "n_history_waves": int(c_summ["n_history_waves"]),
                    "proj_1y": float(c_summ["proj_1y"]),
                    "proj_2y": float(c_summ["proj_2y"]),
                    "proj_5y": float(c_summ["proj_5y"]),
                    "proj_10y": float(c_summ["proj_10y"]),
                    "ci95_width_10y": float(c_summ["ci95_width_10y"]),
                    "counterfactual_10y": float(c_summ["counterfactual_10y"]),
                    "policy_gain_10y": float(c_summ["counterfactual_10y"] - c_summ["proj_10y"]),
                },
                "history": history_pts,
                "available_levers": available_levers,
                "trajectory": c_traj.to_dict("records"),
                "waterfall": {
                    "base_score": drv_res["base_score"],
                    "county_score": drv_res["county_score"],
                    "sum_check_error": drv_res["sum_check_error"],
                    "drivers": drv_res["drivers"].to_dict("records"),
                },
                "quadrant": samp[["county_fips", "county", "state", "population", "current_score", "delta_5y", "proj_5y", "annual_slope_eb", "regime"]].to_dict("records"),
                "backtest": bt,
                "xai": xai_out,
                "actions": actions_df.to_dict("records"),
                "brief_md": brief_md,
                "forecasts_csv": summ_df.to_csv(index=False),
            }
        )

    async def api_uncertainty(request: Request) -> responses.Response:
        q = request.query_params
        state_scope = q.get("state", "ALL").upper()
        n_sim = max(50, min(500, int(_safe_float(q.get("n_sim"), 100) or 100)))
        corr = q.get("corr", "independent")
        weight = q.get("weight", "equal")
        budget_k = max(5, int(_safe_float(q.get("budget_k"), 100) or 100))

        df = store.score_counties(state_scope, True, "strict").copy()
        val_cols = ["access2_pct", "lacktrpt_pct", "foodinsecu_pct", "ghlth_pct"]
        lo_cols = ["access2_ci_low", "lacktrpt_ci_low", "foodinsecu_ci_low", "ghlth_ci_low"]
        hi_cols = ["access2_ci_high", "lacktrpt_ci_high", "foodinsecu_ci_high", "ghlth_ci_high"]
        if not all(c in df.columns for c in lo_cols + hi_cols):
            for v, lo, hi in zip(val_cols, lo_cols, hi_cols):
                df[lo] = np.clip(df[v] - 1.5, 0.0, 100.0)
                df[hi] = np.clip(df[v] + 1.5, 0.0, 100.0)
        if "hpsa_per_100k_raw" in df.columns:
            val_cols.append("hpsa_per_100k_raw")
            lo_cols.append("hpsa_per_100k_raw")
            hi_cols.append("hpsa_per_100k_raw")

        mc = monte_carlo_rank_stability(
            df, val_cols, ci_low_cols=lo_cols, ci_high_cols=hi_cols,
            n_sim=n_sim, seed=42, weight_mode=weight, corr_mode=corr,
            top_k=(min(budget_k, len(df)),), top_pct=0.10,
        )
        tbl = mc["counties"].merge(
            df[["county_fips", "county", "state", "population", "access_burden_score", "missing_hrsn"]],
            on="county_fips",
            how="left",
        )
        freq_col = [c for c in tbl.columns if c.startswith(("inclusion_prob_k", "scenario_selection_freq_k"))][0]
        top25 = tbl.sort_values("rank_median").head(25).iloc[::-1].copy()

        se = estimate_se_from_ci(df["access2_ci_low"], df["access2_ci_high"])
        eb = empirical_bayes_shrink(df["access2_pct"], se)
        eb_tbl = pd.DataFrame(
            {"county_fips": df["county_fips"], "county": df["county"], "state": df["state"], "raw": df["access2_pct"], "eb_mean": eb["eb_mean"], "se": se}
        ).dropna()
        if len(eb_tbl) > 700:
            eb_tbl = eb_tbl.sample(700, random_state=42)

        drv = tbl["primary_instability_driver"].value_counts().reset_index()
        drv.columns = ["driver", "counties"]
        return _json_resp(
            {
                "summary": {**mc["summary"], "high_conf_core": int((tbl[freq_col] >= 0.80).sum()), "budget_k": min(budget_k, len(df))},
                "freq_col": freq_col,
                "caterpillar": top25[["county_fips", "county", "state", "rank_median", "rank_ci_low", "rank_ci_high", freq_col]].to_dict("records"),
                "drivers": drv.to_dict("records"),
                "eb_scatter": eb_tbl.to_dict("records"),
                "table": tbl.sort_values("rank_median").head(150).to_dict("records"),
            }
        )

    async def api_spatial(request: Request) -> responses.Response:
        q = request.query_params
        catchment = min(150.0, max(30.0, _safe_float(q.get("catchment_km"), 60.0) or 60.0))
        decay = q.get("decay", "gaussian")
        if decay not in ("gaussian", "zones", "step"):
            decay = "gaussian"
        sigma = min(60.0, max(15.0, _safe_float(q.get("sigma"), 30.0) or 30.0))
        border_state = q.get("border_state", "IL").upper()

        res = store.spatial_scope(catchment, decay, sigma, border_state)
        conus: pd.DataFrame = res["conus"]
        be: pd.DataFrame = res["border"]
        abs_pct = be["border_pct_change"].abs().dropna() if len(be) else pd.Series(dtype=float)

        return _json_resp(
            {
                "supply_source": res["supply_source"],
                "conus_states": sorted(conus["state"].dropna().unique().tolist()),
                "kpis": {
                    "border_state": border_state,
                    "n_counties": int(len(be)),
                    "affected_gt1pct": int((abs_pct > 1.0).sum()) if len(abs_pct) else 0,
                    "median_abs_chg": float(abs_pct.median()) if len(abs_pct) else 0.0,
                    "max_abs_chg": float(abs_pct.max()) if len(abs_pct) else 0.0,
                },
                "map": {
                    "county_fips": conus["county_fips"].tolist(),
                    "county": conus["county"].tolist(),
                    "state": conus["state"].tolist(),
                    "spatial_access_pcp_per_10k": conus["spatial_access_pcp_per_10k"].tolist(),
                },
                "border_top15": be.assign(abs_chg=be["border_pct_change"].abs()).nlargest(15, "abs_chg").iloc[::-1].to_dict("records") if len(be) else [],
                "border_table": be.sort_values("border_pct_change", key=lambda s: s.abs(), ascending=False).head(150).to_dict("records") if len(be) else [],
            }
        )

    async def api_allocation(request: Request) -> responses.Response:
        q = request.query_params
        state_scope = q.get("state", "ALL").upper()
        cost_mode = q.get("cost_mode", "pop")
        lam = max(0.0, min(3.0, _safe_float(q.get("lam"), 1.0) or 1.0))
        floor_pct = max(0.0, min(95.0, _safe_float(q.get("floor_pct"), 0.0) or 0.0))

        strict_df = store.score_counties(state_scope, True, "strict")
        work = strict_df.dropna(subset=["access_burden_score_raw", "population"]).copy()
        chrr_df = store.load_bundle()["chrr"]
        has_rural = False
        rur_col = "rural_pct" if (chrr_df is not None and "rural_pct" in chrr_df.columns) else "v058_rawvalue"
        if chrr_df is not None and rur_col in chrr_df.columns:
            work = work.merge(chrr_df[["county_fips", rur_col]], on="county_fips", how="left")
            if work[rur_col].notna().any():
                thresh = 50.0 if float(work[rur_col].max()) > 1.5 else 0.50
                work["equity_group"] = np.where(work[rur_col] >= thresh, "Rural (>=50%)", "Urban (<50%)")
                has_rural = True
        if not has_rural:
            work["equity_group"] = np.where(work["population"] < 25_000, "Small (<25k pop)", "Larger (>=25k pop)")

        se_a = estimate_se_from_ci(work.get("access2_ci_low", np.nan), work.get("access2_ci_high", np.nan)).fillna(0.0)
        se_g = estimate_se_from_ci(work.get("ghlth_ci_low", np.nan), work.get("ghlth_ci_high", np.nan)).fillna(0.0)
        work["uncertainty_proxy"] = (se_a + se_g) * 2.5

        max_b = max(int(min(len(work), 200)), 10)
        budget = min(float(max_b), max(5.0, _safe_float(q.get("budget"), min(60, max_b)) or min(60, max_b)))

        pop = np.maximum(pd.to_numeric(work["population"], errors="coerce").to_numpy(), 100.0)
        if cost_mode == "pop" and pop.max() > pop.min():
            lp = np.log10(pop)
            work["stylized_cost"] = np.round(0.6 + 1.6 * (lp - lp.min()) / (lp.max() - lp.min()), 3)
        else:
            work["stylized_cost"] = 1.0

        target_grp = sorted(work["equity_group"].unique())[0]
        floor = {target_grp: floor_pct / 100.0} if floor_pct > 0 else None
        results, rows = {}, []
        for method in ("greedy_rank", "cost_benefit", "exact_milp", "robust_milp"):
            res = allocate_resources(
                work, budget=budget, need_col="access_burden_score_raw", cost_col="stylized_cost",
                uncertainty_col="uncertainty_proxy", method=method, uncertainty_penalty=lam,
                group_col="equity_group", min_group_budget_share=floor,
            )
            results[method] = res
            sel = res["selected_df"]
            rows.append(
                {
                    "method": method,
                    "status": res["status"],
                    "selected": int(res["n_selected"]),
                    "raw_need_sum": round(float(res["objective_raw"]), 1),
                    "total_cost": round(float(res["total_cost"]), 2),
                    "budget_used_pct": round(float(res["budget_utilization"]) * 100, 1),
                    "violations": int(res["constraint_violations"]),
                    "optimality_gap": _safe_float(res["optimality_gap"]),
                    "group_share_pct": round(float(res["group_budget_shares"].get(target_grp, 0.0)) * 100, 1),
                    "mean_uncertainty": round(float(sel["uncertainty_proxy"].mean()), 2) if len(sel) else None,
                }
            )

        rob_sel = results["robust_milp"]["selected_df"]
        if len(rob_sel):
            rob_tbl_df = rob_sel.sort_values("access_burden_score_raw", ascending=False).head(150)
            selected_table = rob_tbl_df[
                ["county_fips", "county", "state", "access_burden_score_raw", "stylized_cost", "uncertainty_proxy", "equity_group"]
            ].to_dict("records")
        else:
            selected_table = []
        return _json_resp(
            {
                "max_budget": max_b,
                "target_group": target_grp,
                "methods": rows,
                "selected_map": {
                    "county_fips": rob_sel["county_fips"].tolist() if len(rob_sel) else [],
                    "county": rob_sel["county"].tolist() if len(rob_sel) else [],
                    "state": rob_sel["state"].tolist() if len(rob_sel) else [],
                    "access_burden_score_raw": rob_sel["access_burden_score_raw"].tolist() if len(rob_sel) else [],
                },
                "selected_table": selected_table,
                "selected_csv": rob_sel.to_csv(index=False) if len(rob_sel) else "",
            }
        )

    async def api_lab_template(request: Request) -> responses.Response:
        kind = request.path_params["kind"]
        if kind not in ("residents", "areas", "providers"):
            return _json_resp({"error": f"unknown template kind: {kind}"}, status_code=400)
        sample = generate_community(CommunityConfig(n_residents=250, n_areas=10, seed=7))
        csv_text = sample[kind].to_csv(index=False)
        return responses.Response(
            csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{kind}_template.csv"'},
        )

    async def api_lab_synthetic(request: Request) -> responses.Response:
        body = await request.json() if await request.body() else {}
        n_res = max(300, min(20000, int(body.get("n_residents", 4000))))
        seed = int(body.get("seed", 42))
        model_type = str(body.get("model_type", "logistic"))
        cw = "balanced" if body.get("class_weight") == "balanced" else None
        cal = str(body.get("calibrate", "none"))
        community = generate_community(CommunityConfig(n_residents=n_res, seed=seed))
        return _json_resp(_summarize_community(community, is_synthetic=True, model_type=model_type, class_weight=cw, calibrate=cal))

    async def api_lab_upload(request: Request) -> responses.Response:
        form = await request.form()
        res_f = form.get("residents")
        area_f = form.get("areas")
        prov_f = form.get("providers")
        if res_f is None or area_f is None:
            return _json_resp({"error": "Both residents.csv and areas.csv files are required."}, status_code=400)
        model_type = str(form.get("model_type", "logistic"))
        cw = "balanced" if form.get("class_weight") == "balanced" else None
        cal = str(form.get("calibrate", "none"))
        try:
            with tempfile.TemporaryDirectory() as tmp:
                res_p = Path(tmp) / "residents.csv"
                res_p.write_bytes(await res_f.read())  # type: ignore[union-attr]
                area_p = Path(tmp) / "areas.csv"
                area_p.write_bytes(await area_f.read())  # type: ignore[union-attr]
                prov_path: str | None = None
                if prov_f is not None and getattr(prov_f, "filename", ""):
                    pp = Path(tmp) / "providers.csv"
                    pp.write_bytes(await prov_f.read())  # type: ignore[union-attr]
                    prov_path = str(pp)
                community = load_community_csv(str(res_p), str(area_p), prov_path)
            return _json_resp(_summarize_community(community, is_synthetic=False, model_type=model_type, class_weight=cw, calibrate=cal))
        except ValueError as exc:
            return _json_resp({"error": f"CSV validation failed: {exc}"}, status_code=400)

    routes = [
        Route("/", index),
        Route("/api/plotly.js", api_plotly_js),
        Route("/api/geojson", api_geojson),
        Route("/api/bootstrap", api_bootstrap),
        Route("/api/explore", api_explore),
        Route("/api/county/{fips}", api_county),
        Route("/api/forecast", api_forecast),
        Route("/api/uncertainty", api_uncertainty),
        Route("/api/spatial", api_spatial),
        Route("/api/allocation", api_allocation),
        Route("/api/lab/template/{kind}", api_lab_template),
        Route("/api/lab/synthetic", api_lab_synthetic, methods=["POST"]),
        Route("/api/lab/upload", api_lab_upload, methods=["POST"]),
        Mount("/static", app=StaticFiles(directory=str(STATIC_DIR), check_dir=False), name="static"),
    ]
    return Starlette(routes=routes)


def main(argv: list[str] | None = None) -> None:
    import uvicorn
    import webbrowser

    parser = argparse.ArgumentParser(description="Run accesskit-health standalone web observatory.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8509)
    parser.add_argument("--cache-dir", default=None, help="directory for cached federal datasets")
    parser.add_argument("--open", action="store_true", help="open default browser automatically on launch")
    args = parser.parse_args(argv)
    app = create_app(cache_dir=Path(args.cache_dir) if args.cache_dir else None)
    if args.open:
        open_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
        url = f"http://{open_host}:{args.port}/"
        t = threading.Timer(0.9, lambda: webbrowser.open(url))
        t.daemon = True
        t.start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":  # pragma: no cover
    main()
