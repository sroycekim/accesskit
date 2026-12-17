"""accesskit web platform — multi-agency healthcare-access & forecasting workbench.

Run locally:
    pip install "accesskit-health[all]"
    streamlit run app.py

Provides seven interactive workspaces built on the v0.4.0 analytical engine:
1. National & State Explorer (CDC PLACES + HRSA HPSA/MUA + CHR&R, Strict vs. Legacy)
2. Forecasting, Explainability & Action Plan (1/2/5/10Y EB projections + XAI + playbook)
3. Uncertainty & Stability Audit (Empirical Bayes + Monte Carlo rank intervals)
4. Spatial Access & Border Effects (2SFCA / E2SFCA + cross-border distortion)
5. Budget & Equity Allocation (Greedy / Cost-Benefit / Exact & Robust MILP)
6. Custom CSV & Risk Lab (validated local CSV upload + calibrated models)
7. User Guide, Data Ledger & Methods
"""

from __future__ import annotations

import html
import sys
import tempfile
import threading
from pathlib import Path

try:
    import streamlit as st
except ImportError:  # pragma: no cover - friendly guard
    sys.exit(
        "Streamlit is not installed. Install the full extras first:\n"
        '    pip install "accesskit-health[all]"\n'
        "then run:  streamlit run app.py"
    )

import numpy as np
import pandas as pd

# Allow running from a source checkout (e.g., Streamlit Cloud) without editable install.
_src = Path(__file__).resolve().parent / "src"
if _src.is_dir() and str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

import accesskit.public_data as _pdmod  # noqa: E402
from accesskit import (  # noqa: E402
    CommunityConfig,
    __version__,
    allocate_resources,
    backtest_trajectories,
    build_feature_matrix,
    calibration_table,
    care_gap_rates,
    compare_border_effect,
    county_access_table,
    empirical_bayes_shrink,
    estimate_se_from_ci,
    explain_county_drivers,
    explain_predictive_model,
    fetch_hrsa_hpsa,
    fetch_places,
    generate_community,
    haversine_distance_km,
    load_community_csv,
    load_sample_counties,
    monte_carlo_rank_stability,
    project_county_trajectories,
    provider_ratios,
    recommend_county_actions,
    select_top_k,
    shortage_score,
    state_summary,
    subgroup_metrics,
    top_k_stability_metrics,
    train_baseline,
    travel_burden,
    two_step_fca,
)
from accesskit.models import calibration_slope_intercept  # noqa: E402
from accesskit.public_data import default_cache_dir  # noqa: E402

_LOADER_LOCK = threading.Lock()
_GEOJSON_URL = (
    "https://raw.githubusercontent.com/plotly/datasets/master/"
    "geojson-counties-fips.json"
)
_AURORA_SCALE = [
    [0.0, "#0b1e44"],
    [0.22, "#0e7490"],
    [0.45, "#14b8a6"],
    [0.68, "#eab308"],
    [0.85, "#f97316"],
    [1.0, "#f43f5e"],
]
_EMERALD_SCALE = [
    [0.0, "#2e1065"],
    [0.28, "#6366f1"],
    [0.58, "#06b6d4"],
    [1.0, "#10b981"],
]
_DARK_BG = "#04070f"
_PANEL_BG = "#0b1222"
_BORDER = "rgba(148, 163, 184, 0.16)"
_INK = "#f8fafc"
_MUTED = "#94a3b8"

_REGIME_COLORS = {
    "Accelerating Crisis": "#f43f5e",
    "Chronic High Burden": "#f97316",
    "Emerging Watchlist": "#a855f7",
    "Stabilizing / Lower Burden": "#10b981",
}


def _inject_theme() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&family=Space+Grotesk:wght@500;600;700&display=swap');
        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: {_DARK_BG};
            color: {_INK};
        }}
        .stApp {{
            background:
                radial-gradient(60% 45% at 12% 0%, rgba(56, 189, 248, 0.11) 0%, rgba(56, 189, 248, 0.0) 70%),
                radial-gradient(50% 40% at 88% 4%, rgba(168, 85, 247, 0.09) 0%, rgba(168, 85, 247, 0.0) 70%),
                radial-gradient(45% 35% at 50% 100%, rgba(16, 185, 129, 0.06) 0%, rgba(16, 185, 129, 0.0) 70%),
                {_DARK_BG};
        }}
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #070c18 0%, #050811 100%);
            border-right: 1px solid {_BORDER};
        }}
        .ak-hero {{
            position: relative;
            background: linear-gradient(135deg, rgba(11, 18, 34, 0.88), rgba(15, 25, 48, 0.78));
            backdrop-filter: blur(16px);
            border: 1px solid rgba(56, 189, 248, 0.22);
            border-top: 2px solid #38bdf8;
            border-radius: 16px;
            padding: 1.3rem 1.55rem;
            margin-bottom: 1.05rem;
            box-shadow: 0 18px 40px -18px rgba(0, 0, 0, 0.75);
        }}
        .ak-hero-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
        }}
        .ak-brand-wrap {{
            display: flex;
            align-items: center;
            gap: 0.75rem;
            flex-wrap: wrap;
        }}
        .ak-brand {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.9rem;
            font-weight: 700;
            letter-spacing: -0.03em;
            background: linear-gradient(90deg, #f8fafc 0%, #38bdf8 55%, #a855f7 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
        }}
        .ak-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            font-weight: 600;
            color: #38bdf8;
            background: rgba(56, 189, 248, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 999px;
            padding: 0.22rem 0.75rem;
        }}
        .ak-live-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
            color: #34d399;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.35);
            border-radius: 999px;
            padding: 0.22rem 0.75rem;
        }}
        .ak-pulse {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #10b981;
            box-shadow: 0 0 8px #10b981;
            animation: akPulse 2s infinite;
        }}
        @keyframes akPulse {{
            0%, 100% {{ opacity: 1; transform: scale(1); }}
            50% {{ opacity: 0.45; transform: scale(1.25); }}
        }}
        .ak-sub {{
            color: #cbd5e1;
            font-size: 0.94rem;
            line-height: 1.45;
            margin: 0.45rem 0 0.85rem 0;
        }}
        .ak-strip {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }}
        .ak-pill {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.73rem;
            color: #e2e8f0;
            background: rgba(15, 23, 42, 0.82);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 8px;
            padding: 0.25rem 0.62rem;
        }}
        .ak-pill-accent {{
            color: #bae6fd;
            background: rgba(14, 116, 144, 0.22);
            border-color: rgba(56, 189, 248, 0.35);
        }}
        .ak-pill-warn {{
            color: #fed7aa;
            background: rgba(249, 115, 22, 0.14);
            border-color: rgba(249, 115, 22, 0.38);
        }}
        .ak-card {{
            background: linear-gradient(180deg, rgba(15, 23, 42, 0.85), rgba(11, 18, 34, 0.92));
            backdrop-filter: blur(12px);
            border: 1px solid {_BORDER};
            border-top: 2px solid #38bdf8;
            border-radius: 13px;
            padding: 0.85rem 1.05rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 10px 24px -16px rgba(0, 0, 0, 0.75);
        }}
        .ak-card-emerald {{ border-top-color: #10b981; }}
        .ak-card-amber {{ border-top-color: #f59e0b; }}
        .ak-card-crimson {{ border-top-color: #f43f5e; }}
        .ak-card-violet {{ border-top-color: #a855f7; }}
        .ak-card-title {{
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {_MUTED};
            margin-bottom: 0.28rem;
        }}
        .ak-card-val {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: clamp(1.08rem, 1.35vw, 1.38rem);
            font-weight: 700;
            color: {_INK};
            line-height: 1.2;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .ak-card-sub {{
            font-size: 0.76rem;
            color: {_MUTED};
            margin-top: 0.25rem;
        }}
        .ak-banner {{
            background: linear-gradient(90deg, rgba(14, 116, 144, 0.16), rgba(15, 23, 42, 0.75));
            border: 1px solid rgba(56, 189, 248, 0.22);
            border-left: 3px solid #38bdf8;
            border-radius: 10px;
            padding: 0.72rem 1rem;
            margin-bottom: 0.9rem;
            font-size: 0.88rem;
            color: #e2e8f0;
        }}
        .ak-warn-banner {{
            background: linear-gradient(90deg, rgba(249, 115, 22, 0.16), rgba(15, 23, 42, 0.75));
            border: 1px solid rgba(249, 115, 22, 0.24);
            border-left: 3px solid #f97316;
            border-radius: 10px;
            padding: 0.72rem 1rem;
            margin-bottom: 0.9rem;
            font-size: 0.88rem;
            color: #ffedd5;
        }}
        .ak-action-card {{
            background: rgba(11, 18, 34, 0.86);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-left: 4px solid #38bdf8;
            border-radius: 12px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.7rem;
        }}
        .ak-action-imm {{ border-left-color: #f43f5e; }}
        .ak-action-near {{ border-left-color: #38bdf8; }}
        .ak-action-long {{ border-left-color: #10b981; }}
        .ak-action-hdr {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.6rem;
            flex-wrap: wrap;
            margin-bottom: 0.35rem;
        }}
        .ak-action-title {{
            font-family: 'Space Grotesk', sans-serif;
            font-weight: 600;
            font-size: 1.0rem;
            color: #f8fafc;
        }}
        .ak-action-tag {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.70rem;
            padding: 0.15rem 0.5rem;
            border-radius: 999px;
            background: rgba(56, 189, 248, 0.14);
            border: 1px solid rgba(56, 189, 248, 0.35);
            color: #bae6fd;
        }}
        .ak-action-meta {{
            font-size: 0.83rem;
            color: #cbd5e1;
            line-height: 1.45;
        }}
        .ak-guardrail {{
            margin-top: 0.45rem;
            font-size: 0.80rem;
            color: #fde68a;
            background: rgba(245, 158, 11, 0.10);
            border: 1px solid rgba(245, 158, 11, 0.25);
            border-radius: 7px;
            padding: 0.38rem 0.62rem;
        }}
        div[data-testid="stTabs"] button[role="tab"] {{
            font-family: 'Space Grotesk', 'Inter', sans-serif;
            font-weight: 600;
            font-size: 0.85rem;
            padding: 0.55rem 0.9rem;
            border-radius: 8px 8px 0 0;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _kpi_card(col, title: str, value: str, subtitle: str, accent: str = "cyan") -> None:
    cls = {
        "cyan": "ak-card",
        "emerald": "ak-card ak-card-emerald",
        "amber": "ak-card ak-card-amber",
        "crimson": "ak-card ak-card-crimson",
        "violet": "ak-card ak-card-violet",
    }.get(accent, "ak-card")
    col.markdown(
        f"""
        <div class="{cls}">
            <div class="ak-card-title">{html.escape(title)}</div>
            <div class="ak-card-val">{html.escape(value)}</div>
            <div class="ak-card-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _plotly_luminous_layout(
    fig,
    *,
    height: int = 440,
    title: str | None = None,
    margin: dict[str, int] | None = None,
    legend_bottom: bool = False,
):
    layout_kwargs: dict[str, object] = dict(
        template="plotly_dark",
        paper_bgcolor=_PANEL_BG,
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        font=dict(family="Inter, sans-serif", color=_INK, size=12),
        height=height,
        margin=margin or dict(l=28, r=24, t=58 if title else 28, b=54 if legend_bottom else 28),
        title=dict(text=title, x=0.02, y=0.96, font=dict(family="Space Grotesk, sans-serif", size=14, color=_INK)) if title else None,
        hoverlabel=dict(bgcolor="#070c18", bordercolor="#38bdf8", font=dict(family="Inter, sans-serif", color=_INK, size=12)),
    )
    if legend_bottom:
        layout_kwargs["legend"] = dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.10)", zerolinecolor="rgba(148, 163, 184, 0.22)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.10)", zerolinecolor="rgba(148, 163, 184, 0.22)")
    return fig


def _norm_fips_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace(r"\.0$", "", regex=True).str.strip().str.zfill(5)


@st.cache_data(show_spinner="Loading fused federal datasets (CDC PLACES + HRSA HPSA/MUA + CHR&R)...")
def _load_public_bundle(refresh_flag: int = 0) -> dict[str, object]:
    """Load national CDC PLACES, 6-wave panel, HRSA multi-discipline HPSAs, and CHR&R."""
    refresh = refresh_flag > 0
    source_note = "CDC PLACES 2025 (BRFSS 2023) + HRSA Primary Care HPSA"
    is_offline_fallback = False
    try:
        places = fetch_places("all", include_ci=True, refresh=refresh)
        hrsa = fetch_hrsa_hpsa("all", detailed=True, refresh=refresh)
    except Exception as exc:  # pragma: no cover - network-offline safeguard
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
        is_offline_fallback = True

    places = places.copy()
    places["county_fips"] = _norm_fips_series(places["county_fips"])
    if len(hrsa):
        hrsa = hrsa.copy()
        hrsa["county_fips"] = _norm_fips_series(hrsa["county_fips"])

    cache = default_cache_dir()

    # Optional 6-wave longitudinal CDC PLACES panel (2018-2023 BRFSS waves).
    panel_path = cache / "places_longitudinal_2020_2025.csv"
    places_panel = None
    if panel_path.exists():
        places_panel = pd.read_csv(panel_path, dtype={"county_fips": str}, low_memory=False)
        places_panel["county_fips"] = _norm_fips_series(places_panel["county_fips"])

    # Optional HRSA multi-discipline (PC + MH + DH + MUA/P) lookup.
    hrsa_multi_path = cache / "hrsa_multidiscipline_county.csv"
    hrsa_multi = None
    if hrsa_multi_path.exists():
        hrsa_multi = pd.read_csv(hrsa_multi_path, dtype={"county_fips": str}, low_memory=False)
        hrsa_multi["county_fips"] = _norm_fips_series(hrsa_multi["county_fips"])

    # Optional CHR&R enriched 2024-2025 matrix (falling back to raw analytic CSV).
    chrr_df = None
    chrr_enriched = cache / "chrr_enriched_2024_2025.csv"
    chrr_raw_path = cache / "chrr_analytic_data2025.csv"
    if chrr_enriched.exists():
        chrr_df = pd.read_csv(chrr_enriched, dtype={"county_fips": str}, low_memory=False)
        chrr_df["county_fips"] = _norm_fips_series(chrr_df["county_fips"])
    elif chrr_raw_path.exists():
        cols_keep = [
            "fipscode",
            "v001_rawvalue",
            "v004_rawvalue",
            "v005_rawvalue",
            "v085_rawvalue",
            "v058_rawvalue",
            "v051_rawvalue",
            "v166_rawvalue",
            "v147_rawvalue",
        ]
        chrr_raw = pd.read_csv(
            chrr_raw_path,
            skiprows=[0],
            usecols=cols_keep,
            dtype={"fipscode": str},
            low_memory=False,
        ).copy()
        chrr_raw["county_fips"] = _norm_fips_series(chrr_raw["fipscode"])
        chrr_raw = chrr_raw[~chrr_raw["county_fips"].str.endswith("000")].drop_duplicates("county_fips")
        for c in cols_keep[1:]:
            chrr_raw[c] = pd.to_numeric(chrr_raw[c], errors="coerce")
        chrr_raw = chrr_raw.rename(
            columns={
                "v001_rawvalue": "premature_death",
                "v004_rawvalue": "pcp_rate",
                "v005_rawvalue": "preventable_hosp",
                "v085_rawvalue": "sahie_uninsured_pct",
                "v058_rawvalue": "rural_pct",
                "v051_rawvalue": "chrr_population",
                "v166_rawvalue": "broadband_pct",
                "v147_rawvalue": "life_expectancy",
            }
        )
        for pcol in ("rural_pct", "sahie_uninsured_pct", "broadband_pct"):
            if chrr_raw[pcol].dropna().median() <= 1.0:
                chrr_raw[pcol] = chrr_raw[pcol] * 100.0
        chrr_raw["pcp_rate_per100k"] = (chrr_raw["pcp_rate"] * 100_000.0).round(2)
        chrr_df = chrr_raw.drop(columns=["fipscode"])

    return {
        "places": places,
        "hrsa": hrsa,
        "places_panel": places_panel,
        "hrsa_multi": hrsa_multi,
        "chrr": chrr_df,
        "source_note": source_note,
        "is_offline_fallback": is_offline_fallback,
    }


@st.cache_data(show_spinner=False)
def _score_counties_cached(
    _places_all: pd.DataFrame,
    _hrsa_all: pd.DataFrame,
    state_scope: str,
    include_hrsa: bool,
    scoring_mode: str,
    tie_policy: str,
    missing_policy: str,
    min_components: int,
) -> pd.DataFrame:
    """Invoke accesskit.county_access_table safely from in-memory cached tables."""
    with _LOADER_LOCK:
        orig_places, orig_hrsa = _pdmod.fetch_places, _pdmod.fetch_hrsa_hpsa
        try:
            if state_scope == "ALL":
                p_sub = _places_all.copy()
                h_sub = _hrsa_all.copy()
            else:
                p_sub = _places_all[_places_all["state"] == state_scope].copy()
                valid_fips = set(p_sub["county_fips"])
                h_sub = _hrsa_all[_hrsa_all["county_fips"].isin(valid_fips)].copy()

            _pdmod.fetch_places = lambda *a, **k: p_sub.copy()
            _pdmod.fetch_hrsa_hpsa = lambda *a, **k: h_sub.copy()
            df = county_access_table(
                state_scope,
                include_hrsa=include_hrsa,
                scoring_mode=scoring_mode,
                tie_policy=tie_policy if scoring_mode == "strict" else "legacy_first",
                missing_policy=missing_policy,
                min_components=min_components,
            )
        finally:
            _pdmod.fetch_places, _pdmod.fetch_hrsa_hpsa = orig_places, orig_hrsa

    df["county_fips"] = _norm_fips_series(df["county_fips"])
    pop = pd.to_numeric(df["population"], errors="coerce")
    if "n_hpsa_designations" in df.columns:
        df["hpsa_per_100k_raw"] = np.where(pop > 0, df["n_hpsa_designations"] / pop * 100_000, np.nan)
    df["missing_hrsn"] = (
        df.get("foodinsecu_pct", pd.Series(np.nan, index=df.index)).isna()
        | df.get("lacktrpt_pct", pd.Series(np.nan, index=df.index)).isna()
    )
    return df


@st.cache_data(show_spinner="Running Monte Carlo uncertainty simulation...")
def _run_uncertainty_cached(
    _strict_df: pd.DataFrame,
    scope_key: str,
    include_hrsa: bool,
    n_sim: int,
    corr_mode: str,
    weight_mode: str,
    top_k_budget: int,
    seed: int = 42,
) -> dict[str, object]:
    """Run Empirical Bayes shrinkage and Monte Carlo stability analysis."""
    df = _strict_df.copy()
    val_cols = ["access2_pct", "lacktrpt_pct", "foodinsecu_pct", "ghlth_pct"]
    lo_cols = ["access2_ci_low", "lacktrpt_ci_low", "foodinsecu_ci_low", "ghlth_ci_low"]
    hi_cols = ["access2_ci_high", "lacktrpt_ci_high", "foodinsecu_ci_high", "ghlth_ci_high"]

    have_ci = all(c in df.columns for c in lo_cols + hi_cols)
    if not have_ci:
        for v, lo, hi in zip(val_cols, lo_cols, hi_cols):
            df[lo] = np.clip(df[v] - 1.5, 0.0, 100.0)
            df[hi] = np.clip(df[v] + 1.5, 0.0, 100.0)

    if include_hrsa and "hpsa_per_100k_raw" in df.columns:
        val_cols.append("hpsa_per_100k_raw")
        lo_cols.append("hpsa_per_100k_raw")
        hi_cols.append("hpsa_per_100k_raw")

    eb_frames = {}
    for col in ("access2_pct", "lacktrpt_pct", "foodinsecu_pct", "ghlth_pct"):
        if col in df.columns:
            stem = col.replace("_pct", "")
            se = estimate_se_from_ci(df[f"{stem}_ci_low"], df[f"{stem}_ci_high"])
            eb = empirical_bayes_shrink(df[col], se)
            eb_frames[col] = pd.DataFrame(
                {
                    "county_fips": df["county_fips"].values,
                    "county": df["county"].values,
                    "state": df["state"].values,
                    "population": df["population"].values,
                    "raw": df[col].values,
                    "se": se.values,
                    "eb_mean": eb["eb_mean"].values,
                    "shrinkage_weight": eb["shrinkage_weight"].values,
                }
            )

    mc = monte_carlo_rank_stability(
        df,
        val_cols,
        ci_low_cols=lo_cols,
        ci_high_cols=hi_cols,
        n_sim=n_sim,
        seed=seed,
        weight_mode=weight_mode,
        corr_mode=corr_mode,
        top_k=(min(top_k_budget, len(df)),),
        top_pct=0.10,
    )
    tbl = mc["counties"].merge(
        df[["county_fips", "county", "state", "population", "access_burden_score", "access_burden_score_raw", "missing_hrsn"]],
        on="county_fips",
        how="left",
    )
    return {"mc": mc, "table": tbl, "eb": eb_frames, "scope_key": scope_key}


@st.cache_data(show_spinner="Computing 1-, 2-, 5-, and 10-year damped trajectories...")
def _run_forecast_cached(
    _strict_df: pd.DataFrame,
    _panel_df: pd.DataFrame | None,
    scope_key: str,
    damping: float,
    policy_items: tuple[tuple[str, float], ...],
) -> dict[str, pd.DataFrame]:
    policy_deltas = dict(policy_items) if policy_items else None
    return project_county_trajectories(
        _strict_df,
        history_panel=_panel_df,
        horizons=(1, 2, 5, 10),
        score_col="access_burden_score_raw",
        damping=damping,
        policy_deltas=policy_deltas,
        base_year=2025,
    )


@st.cache_data(show_spinner="Running historical hold-out backtest (2018–2022 -> 2023)...")
def _run_backtest_cached(_panel_df: pd.DataFrame, damping: float) -> dict[str, object]:
    return backtest_trajectories(_panel_df, holdout_years=1, damping=damping)


@st.cache_data(show_spinner="Training explainable gradient-boosted outcome model...")
def _run_outcome_xai_cached(
    _merged_df: pd.DataFrame,
    target_col: str,
    feature_cols: tuple[str, ...],
    county_fips: str,
    feature_label_items: tuple[tuple[str, str], ...],
    scope_key: str,
) -> dict[str, object]:
    return explain_predictive_model(
        _merged_df,
        target_col=target_col,
        feature_cols=list(feature_cols),
        feature_labels=dict(feature_label_items),
        county_fips=county_fips,
        n_repeats=6,
        seed=42,
    )


@st.cache_data(show_spinner="Computing E2SFCA spatial accessibility & border effects...")
def _run_spatial_cached(
    _national_strict_df: pd.DataFrame,
    _chrr_df: pd.DataFrame | None,
    catchment_km: float,
    decay: str,
    gaussian_sigma: float,
    border_state: str,
) -> dict[str, object]:
    """Compute 2SFCA/E2SFCA on CONUS county centroids and state-border truncation."""
    work = _national_strict_df.dropna(subset=["latitude", "longitude", "population"]).copy()
    conus = work[work["latitude"].between(23.0, 50.5) & work["longitude"].between(-126.0, -65.0)].copy().reset_index(drop=True)

    supply_source = "Illustrative proxy (cache CHR&R 2025 for AMA/AHRF PCPs)"
    pcp_col = "pcp_rate" if (_chrr_df is not None and "pcp_rate" in _chrr_df.columns) else "v004_rawvalue"
    pop_col = "chrr_population" if (_chrr_df is not None and "chrr_population" in _chrr_df.columns) else "v051_rawvalue"

    if _chrr_df is not None and pcp_col in _chrr_df.columns:
        keep = [c for c in ("county_fips", pcp_col, pop_col, "rural_pct", "v058_rawvalue") if c in _chrr_df.columns]
        conus = conus.merge(_chrr_df[keep], on="county_fips", how="left")
        dem = pd.to_numeric(conus[pop_col], errors="coerce").fillna(conus["population"]) if pop_col in conus.columns else conus["population"]
        pcp_rate = pd.to_numeric(conus[pcp_col], errors="coerce").fillna(0.0)
        if pcp_rate.median() > 0.1:
            pcp_rate = pcp_rate / 100_000.0
        conus["demand_pop"] = np.maximum(dem, 0.0)
        conus["supply_pcp"] = np.maximum(pcp_rate * conus["demand_pop"], 0.0)
        supply_source = "CHR&R 2025 (AMA/AHRF Primary Care Physicians per county)"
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
    if border_state in set(conus["state"]):
        be = compare_border_effect(
            conus,
            border_state,
            demand_col="demand_pop",
            supply_col="supply_pcp",
            catchment_km=catchment_km,
            decay=decay,
            gaussian_sigma=gaussian_sigma,
        )
        be = be.merge(conus[["county_fips", "county", "population"]], on="county_fips", how="left")
        be["access_within_10k"] = be["access_within_state"] * 10_000.0
        be["access_cross_10k"] = be["access_cross_border"] * 10_000.0
    return {"conus": conus, "border": be, "supply_source": supply_source}


def _plot_choropleth_fig(
    df: pd.DataFrame,
    color_col: str,
    color_label: str,
    title: str,
    single_state: str | None = None,
    reverse_scale: bool = False,
    range_override: tuple[float, float] | None = None,
):
    import plotly.express as px

    plot_df = df.copy()
    plot_df["county_fips"] = _norm_fips_series(plot_df["county_fips"])
    plot_df["hover_label"] = plot_df["county"].astype(str) + " County, " + plot_df["state"].astype(str)
    hover_cols: dict[str, str | bool] = {"county_fips": True}
    for col, fmt in [
        (color_col, ":.2f"),
        ("access_burden_score", ":.1f"),
        ("compound_shortage_index", ":.1f"),
        ("preventable_hosp", ":,.0f"),
        ("broadband_pct", ":.1f"),
        ("access2_pct", ":.1f"),
        ("lacktrpt_pct", ":.1f"),
        ("n_unique_hpsa_ids", ":.0f"),
    ]:
        if col in plot_df.columns:
            hover_cols[col] = fmt

    scale = list(reversed(_AURORA_SCALE)) if reverse_scale else _AURORA_SCALE
    vals = pd.to_numeric(plot_df[color_col], errors="coerce").dropna()
    rng = range_override
    if rng is None:
        if color_col.startswith("access_burden_score") or color_col == "compound_shortage_index":
            rng = (0, 100)
        elif len(vals) > 5:
            qlo, qhi = float(vals.quantile(0.02)), float(vals.quantile(0.98))
            if qlo < qhi:
                rng = (qlo, qhi)

    fig = px.choropleth(
        plot_df,
        locations="county_fips",
        geojson=_GEOJSON_URL,
        color=color_col,
        scope="usa",
        hover_name="hover_label",
        hover_data=hover_cols,
        color_continuous_scale=scale,
        range_color=rng,
        labels={color_col: color_label},
        title=title,
    )
    if single_state and single_state != "ALL":
        fig.update_geos(
            fitbounds="locations",
            visible=False,
            bgcolor=_PANEL_BG,
            landcolor="#0b1326",
        )
    else:
        fig.update_geos(
            bgcolor=_PANEL_BG,
            landcolor="#0b1326",
            lakecolor=_DARK_BG,
            subunitcolor="rgba(148, 163, 184, 0.25)",
        )
    fig.update_traces(marker_line_width=0.25, marker_line_color="rgba(15, 23, 42, 0.85)")
    return _plotly_luminous_layout(fig, height=520)


def _merge_enriched_context(
    df: pd.DataFrame,
    chrr_df: pd.DataFrame | None,
    hrsa_multi: pd.DataFrame | None,
) -> pd.DataFrame:
    out = df.copy()
    if chrr_df is not None:
        chrr_cols = [c for c in chrr_df.columns if c == "county_fips" or c not in out.columns]
        out = out.merge(chrr_df[chrr_cols], on="county_fips", how="left")
    if hrsa_multi is not None:
        hm_cols = [c for c in hrsa_multi.columns if c == "county_fips" or c not in out.columns]
        out = out.merge(hrsa_multi[hm_cols], on="county_fips", how="left")
    if "broadband_pct" in out.columns:
        out["broadband_deficit_pct"] = (100.0 - pd.to_numeric(out["broadband_pct"], errors="coerce")).clip(0.0, 100.0)
    return out


# ---------------------------------------------------------------------------
# Tab 1: National & State Explorer
# ---------------------------------------------------------------------------
def _render_tab_explorer(
    df: pd.DataFrame,
    strict_df: pd.DataFrame,
    places_all: pd.DataFrame,
    hrsa_all: pd.DataFrame,
    chrr_df: pd.DataFrame | None,
    hrsa_multi: pd.DataFrame | None,
    state_scope: str,
    include_hrsa: bool,
    scoring_mode: str,
    missing_policy: str,
    min_components: int,
    budget_k: int,
    boundary_policy: str,
) -> None:
    import plotly.express as px
    import plotly.graph_objects as go

    enriched = _merge_enriched_context(df, chrr_df, hrsa_multi)
    score_col = "access_burden_score_raw" if "access_burden_score_raw" in enriched.columns else "access_burden_score"
    selected = select_top_k(enriched, budget_k, score_col=score_col, boundary_policy=boundary_policy)

    total_pop = float(enriched["population"].fillna(0).sum())
    pop_str = f"{total_pop / 1e6:.1f}M" if total_pop >= 1_000_000 else f"{int(total_pop):,}"
    c1, c2, c3, c4, c5 = st.columns(5)
    _kpi_card(c1, "Counties Analyzed", f"{len(enriched):,}", f"Scope: {'National (48+DC)' if state_scope == 'ALL' else state_scope}", "cyan")
    _kpi_card(c2, "Population Covered", pop_str, f"{int(total_pop):,} residents (PLACES)", "violet")
    cutoff_txt = f"Cutoff {float(selected[score_col].min()):.1f}/100" if len(selected) else "None"
    _kpi_card(c3, f"Selected Top-{len(selected):,}", f"Target K={budget_k}", f"{cutoff_txt} ({boundary_policy})", "amber")
    if "compound_shortage_disciplines" in enriched.columns:
        tri_cnt = int((enriched["compound_shortage_disciplines"].fillna(0) >= 3).sum())
        _kpi_card(c4, "Tri-Discipline HPSAs", f"{tri_cnt:,}", "Counties w/ >=3 of PC/MH/DH/MUA", "crimson")
    else:
        _kpi_card(c4, "Median Uninsured", f"{enriched['access2_pct'].median():.1f}%", "Adults 18–64 crude rate", "crimson")
    if "preventable_hosp" in enriched.columns and enriched["preventable_hosp"].notna().any():
        _kpi_card(c5, "Median Prev. Hosp.", f"{enriched['preventable_hosp'].median():,.0f}", "CHR&R stays / 100k Medicare", "emerald")
    else:
        _kpi_card(c5, "Missing Optional HRSN", f"{int(enriched['missing_hrsn'].sum()):,}", f"{enriched['missing_hrsn'].mean():.1%} lack food/transport", "emerald")

    layer_options: dict[str, tuple[str, str, bool]] = {
        "Composite Access Burden Score (0–100)": ("access_burden_score", "Access Burden", False),
    }
    if "compound_shortage_index" in enriched.columns:
        layer_options["HRSA Tri-Discipline Shortage Index (PC+MH+DH+MUA)"] = ("compound_shortage_index", "Shortage Index", False)
    if "preventable_hosp" in enriched.columns and enriched["preventable_hosp"].notna().any():
        layer_options["CHR&R Medicare Preventable Hospital Stays (/100k)"] = ("preventable_hosp", "Prev Hosp / 100k", False)
    if "broadband_deficit_pct" in enriched.columns and enriched["broadband_deficit_pct"].notna().any():
        layer_options["CHR&R Household Broadband Deficit (%)"] = ("broadband_deficit_pct", "No Broadband %", False)
    layer_options["Uninsured Adults 18–64 (%)"] = ("access2_pct", "Uninsured (%)", False)
    layer_options["Transportation Barriers (%)"] = ("lacktrpt_pct", "Transport Barrier (%)", False)
    layer_options["Food Insecurity (%)"] = ("foodinsecu_pct", "Food Insecurity (%)", False)
    layer_options["Fair / Poor Health (%)"] = ("ghlth_pct", "Fair/Poor Health (%)", False)
    if include_hrsa and "hpsa_per_100k" in enriched.columns:
        layer_options["Primary Care HPSA Designations per 100k"] = ("hpsa_per_100k", "HPSA / 100k", False)

    lcol1, lcol2 = st.columns([2, 3])
    layer_name = lcol1.selectbox("Geographic Map Layer", list(layer_options.keys()), key="exp_map_layer")
    col_key, col_lbl, rev = layer_options[layer_name]
    lcol2.markdown(
        f"<div class='ak-banner' style='margin-top:0.25rem'>"
        f"<strong>Multi-Agency Lens ({scoring_mode}):</strong> Switch layers above to contrast CDC PLACES survey burden "
        f"against HRSA tri-discipline shortages and CHR&R hospital utilization / broadband gaps."
        f"</div>",
        unsafe_allow_html=True,
    )

    map_col, tree_col = st.columns([3, 2])
    with map_col:
        st.plotly_chart(
            _plot_choropleth_fig(
                enriched,
                col_key,
                col_lbl,
                f"{layer_name} — {'United States' if state_scope == 'ALL' else state_scope}",
                single_state=None if state_scope == "ALL" else state_scope,
                reverse_scale=rev,
            ),
            use_container_width=True,
        )
    with tree_col:
        if state_scope == "ALL":
            st_sum = state_summary(enriched, legacy=(scoring_mode == "legacy")).dropna(subset=["burden_pop_weighted", "population"]).head(30).copy()
            st_sum["tile_text"] = st_sum["burden_pop_weighted"].map(lambda v: f"Score {v:.1f}")
            fig_tree = px.treemap(
                st_sum,
                path=["state"],
                values="population",
                color="burden_pop_weighted",
                color_continuous_scale=_AURORA_SCALE,
                range_color=(20, 85),
                custom_data=["tile_text", "n_counties", "highest_burden_county"],
                title="State Burden & Population (Top 30 States)",
            )
            fig_tree.update_traces(
                texttemplate="<b>%{label}</b><br>%{customdata[0]}",
                hovertemplate="<b>%{label}</b><br>Pop: %{value:,}<br>%{customdata[0]}<br>Counties: %{customdata[1]}<br>Peak: %{customdata[2]}<extra></extra>",
                marker=dict(line=dict(color="#04070f", width=1.5)),
            )
            fig_tree.update_coloraxes(colorbar_title="Burden")
            st.plotly_chart(_plotly_luminous_layout(fig_tree, height=520, margin=dict(l=12, r=12, t=54, b=12)), use_container_width=True)
        else:
            fig_hist = go.Figure()
            fig_hist.add_trace(
                go.Histogram(x=enriched[score_col].dropna(), nbinsx=20, marker_color="#38bdf8", opacity=0.85, name="Counties")
            )
            if len(selected):
                cutoff = float(selected[score_col].min())
                fig_hist.add_vline(x=cutoff, line_dash="dash", line_color="#f43f5e", annotation_text=f"Top-{len(selected)} cutoff ({cutoff:.1f})")
            fig_hist.update_xaxes(title_text="Access Burden Score")
            fig_hist.update_yaxes(title_text="Counties")
            st.plotly_chart(
                _plotly_luminous_layout(fig_hist, height=520, title=f"{state_scope} Burden Distribution & Cutoff"),
                use_container_width=True,
            )

    # County 360° Intelligence Studio (Polar Radar + 95% CI Profile + HRSA Multi-Discipline)
    st.markdown("### County 360° Multi-Agency Fingerprint")
    opts_df = enriched[["county_fips", "county", "state", score_col]].copy()
    opts_df["display"] = opts_df["county"].astype(str) + ", " + opts_df["state"].astype(str) + " (" + opts_df["county_fips"] + ")"
    default_fips = opts_df.sort_values(score_col, ascending=False).iloc[0]["county_fips"] if len(opts_df) else "06001"
    disp_list = opts_df["display"].tolist()
    def_idx = next((i for i, d in enumerate(disp_list) if f"({default_fips})" in d), 0)
    choice = st.selectbox("Inspect County 360° Profile", disp_list, index=def_idx, key="exp_drill_county")
    sel_fips = choice.split("(")[-1].rstrip(")")
    crow = enriched[enriched["county_fips"] == sel_fips].iloc[0]

    r_left, r_right = st.columns([1, 1])
    with r_left:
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
        r_labels, r_county, r_med = [], [], []
        for lbl, col in radar_specs:
            if col in enriched.columns and enriched[col].notna().sum() >= 5:
                ranks = enriched[col].rank(pct=True, na_option="keep") * 100.0
                val = ranks.loc[crow.name]
                if pd.notna(val):
                    r_labels.append(lbl)
                    r_county.append(float(val))
                    r_med.append(float(ranks.median()))
        if len(r_labels) >= 3:
            r_labels_closed = r_labels + [r_labels[0]]
            r_county_closed = r_county + [r_county[0]]
            r_med_closed = r_med + [r_med[0]]
            fig_rad = go.Figure()
            fig_rad.add_trace(
                go.Scatterpolar(
                    r=r_med_closed,
                    theta=r_labels_closed,
                    fill="toself",
                    fillcolor="rgba(20, 184, 166, 0.12)",
                    line=dict(color="#14b8a6", width=2, dash="dot"),
                    name="Scope Median (50th pct)",
                )
            )
            fig_rad.add_trace(
                go.Scatterpolar(
                    r=r_county_closed,
                    theta=r_labels_closed,
                    fill="toself",
                    fillcolor="rgba(244, 63, 94, 0.25)",
                    line=dict(color="#f43f5e", width=2.8),
                    name=f"{crow['county']}, {crow['state']}",
                )
            )
            fig_rad.update_layout(
                polar=dict(
                    bgcolor="rgba(15, 23, 42, 0.65)",
                    radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(148,163,184,0.18)", tickfont=dict(size=10)),
                    angularaxis=dict(gridcolor="rgba(148,163,184,0.18)", tickfont=dict(size=11)),
                )
            )
            st.plotly_chart(
                _plotly_luminous_layout(
                    fig_rad,
                    height=420,
                    title="8-Axis Percentile Burden (0–100)",
                    margin=dict(l=72, r=72, t=60, b=64),
                    legend_bottom=True,
                ),
                use_container_width=True,
            )

    with r_right:
        measures = [
            ("Uninsured 18-64", "access2"),
            ("Transport", "lacktrpt"),
            ("Food Insec", "foodinsecu"),
            ("Housing", "housinsecu"),
            ("Poor Health", "ghlth"),
            ("Checkup", "checkup"),
        ]
        m_names, c_vals, c_err_hi, c_err_lo, med_vals = [], [], [], [], []
        for label, stem in measures:
            pcol = f"{stem}_pct"
            if pcol in enriched.columns and pd.notna(crow.get(pcol)):
                m_names.append(label)
                val = float(crow[pcol])
                c_vals.append(val)
                hi = float(crow.get(f"{stem}_ci_high", val))
                lo = float(crow.get(f"{stem}_ci_low", val))
                c_err_hi.append(max(hi - val, 0.0))
                c_err_lo.append(max(val - lo, 0.0))
                med_vals.append(float(enriched[pcol].median()))

        fig_prof = go.Figure()
        fig_prof.add_trace(
            go.Bar(
                name=f"{crow['county']}, {crow['state']}",
                x=m_names,
                y=c_vals,
                error_y=dict(type="data", symmetric=False, array=c_err_hi, arrayminus=c_err_lo, color="#f97316"),
                marker_color="#38bdf8",
            )
        )
        fig_prof.add_trace(go.Bar(name="Scope Median", x=m_names, y=med_vals, marker_color="#475569"))
        fig_prof.update_layout(barmode="group", yaxis_title="Crude Prevalence (%)")
        st.plotly_chart(
            _plotly_luminous_layout(
                fig_prof,
                height=420,
                title="CDC PLACES 95% CI vs. Scope Median",
                margin=dict(l=48, r=24, t=60, b=64),
                legend_bottom=True,
            ),
            use_container_width=True,
        )

    # Compact Multi-Agency Ribbon for selected county
    h1, h2, h3, h4, h5 = st.columns(5)
    pc_val = crow.get("pc_hpsa_max", crow.get("max_hpsa_score", np.nan))
    mh_val = crow.get("mh_hpsa_max", np.nan)
    dh_val = crow.get("dh_hpsa_max", np.nan)
    mua_val = crow.get("mua_min_imu", np.nan)
    bb_val = crow.get("broadband_pct", np.nan)
    _kpi_card(h1, "PC HPSA Max", f"{pc_val:.0f}/25" if pd.notna(pc_val) else "None", f"Unique IDs: {int(crow.get('n_unique_hpsa_ids', 0) or 0)}", "cyan")
    _kpi_card(h2, "MH HPSA Max", f"{mh_val:.0f}/25" if pd.notna(mh_val) else "None", f"MH Areas: {int(crow.get('mh_hpsa_count', 0) or 0)}", "violet")
    _kpi_card(h3, "Dental HPSA Max", f"{dh_val:.0f}/26" if pd.notna(dh_val) else "None", f"Dental Areas: {int(crow.get('dh_hpsa_count', 0) or 0)}", "amber")
    _kpi_card(h4, "HRSA MUA/P", "Yes (MUA)" if crow.get("mua_designated") == 1 else "No MUA", f"Min IMU: {mua_val:.1f}" if pd.notna(mua_val) else "No active MUA IMU", "crimson")
    _kpi_card(h5, "Broadband & Rural", f"{bb_val:.1f}%" if pd.notna(bb_val) else "N/A", f"Rural: {crow['rural_pct']:.1f}%" if pd.notna(crow.get("rural_pct")) else "CHR&R context", "emerald")

    with st.expander("Audit Diff: Strict v0.4.0 vs. Legacy v0.3.0 Behavior", expanded=False):
        leg_df = _score_counties_cached(
            places_all, hrsa_all, state_scope, include_hrsa,
            "legacy", "legacy_first", "available_mean", 1,
        )
        sel_strict = set(select_top_k(strict_df, min(budget_k, len(strict_df)), score_col="access_burden_score_raw", boundary_policy="include_ties")["county_fips"])
        sel_legacy = set(leg_df.head(min(budget_k, len(leg_df)))["county_fips"])
        stab = top_k_stability_metrics(sel_strict, sel_legacy)

        comp = strict_df[["county_fips", "county", "state", "state_rank", "access_burden_score", "access_burden_score_raw", "hrsa_matched", "max_hpsa_score"]].merge(
            leg_df[["county_fips", "state_rank", "access_burden_score", "max_hpsa_score"]],
            on="county_fips",
            suffixes=("_strict", "_legacy"),
        )
        comp["rank_shift"] = comp["state_rank_strict"].astype("Int64") - comp["state_rank_legacy"].astype("Int64")
        n_shifted = int((comp["rank_shift"] != 0).sum())
        n_zero_coerced = int((comp["max_hpsa_score_strict"].isna() & (comp["max_hpsa_score_legacy"] == 0)).sum())
        d1, d2, d3 = st.columns(3)
        _kpi_card(d1, f"Top-{budget_k} Jaccard", f"{stab['jaccard']:.3f}", f"{stab['overlap']} shared counties", "cyan")
        _kpi_card(d2, "Rank-Shifted Counties", f"{n_shifted:,}", "Due to unrounded tie-breaking", "amber")
        _kpi_card(d3, "HRSA Zero-Coerced", f"{n_zero_coerced:,}", "Missing scores coerced to 0 in legacy", "crimson")
        st.dataframe(comp.sort_values("rank_shift", key=lambda s: s.abs(), ascending=False).head(30), use_container_width=True)

    st.markdown("### Priority Selection & Full Ranked Table")
    dl1, dl2, dl3 = st.columns(3)
    dl1.download_button(f"Download Top-{len(selected)} Priority CSV", selected.to_csv(index=False).encode(), f"accesskit_top{len(selected)}_{state_scope.lower()}.csv", "text/csv")
    dl2.download_button("Download Full Ranked Table (CSV)", enriched.to_csv(index=False).encode(), f"accesskit_ranked_{state_scope.lower()}.csv", "text/csv")
    st_summary_tbl = state_summary(df, legacy=(scoring_mode == "legacy"))
    dl3.download_button("Download State Summary (CSV)", st_summary_tbl.to_csv(index=False).encode(), f"accesskit_state_summary_{state_scope.lower()}.csv", "text/csv")
    st.dataframe(enriched.head(500), use_container_width=True)


# ---------------------------------------------------------------------------
# Tab 2: Forecasting, Explainability & Action Plan
# ---------------------------------------------------------------------------
def _render_tab_forecasting(
    strict_df: pd.DataFrame,
    places_panel: pd.DataFrame | None,
    chrr_df: pd.DataFrame | None,
    hrsa_multi: pd.DataFrame | None,
    state_scope: str,
) -> None:
    import plotly.express as px
    import plotly.graph_objects as go

    st.markdown(
        "<div class='ak-banner'>"
        "<strong>1 / 2 / 5 / 10-Year Damped Empirical-Bayes Forecasting & Action Workbench:</strong> "
        "Projects future access-burden trajectories with widening prediction cones calibrated on multi-wave CDC PLACES releases (2018–2023), "
        "decomposes exact additive risk drivers, explains external hospital-utilization predictions via permutation importance, and generates "
        "readiness-checked interventions."
        "</div>",
        unsafe_allow_html=True,
    )

    enriched = _merge_enriched_context(strict_df, chrr_df, hrsa_multi)
    score_col = "access_burden_score_raw" if "access_burden_score_raw" in enriched.columns else "access_burden_score"

    with st.container():
        fc1, fc2, fc3 = st.columns([2, 1, 1])
        opts = enriched[["county_fips", "county", "state", score_col]].dropna(subset=[score_col]).sort_values(score_col, ascending=False).copy()
        opts["display"] = opts["county"].astype(str) + ", " + opts["state"].astype(str) + " (" + opts["county_fips"] + ")"
        disp_list = opts["display"].tolist()
        sel_disp = fc1.selectbox("Focus County for Trajectory & Action Plan", disp_list, index=0, key="fc_county")
        focus_fips = sel_disp.split("(")[-1].rstrip(")")
        damping = fc2.slider("Trend Damping (phi)", 0.65, 0.95, 0.82, step=0.01, key="fc_damp")
        outcome_choice = fc3.selectbox(
            "Clinical Outcome Model (CHR&R)",
            ["Preventable Hospital Stays", "Life Expectancy", "Premature Death (YPLL)"],
            key="fc_outcome",
        )

        st.markdown("**Counterfactual Policy Scenario Levers (Phased Over 1–5 Years):**")
        p1, p2, p3, p4 = st.columns(4)
        d_unins = p1.slider("Uninsured Shift (pp)", -8.0, 0.0, -3.0, step=0.5, key="fc_pol_unins")
        d_trpt = p2.slider("Transport Barrier Shift (pp)", -6.0, 0.0, -2.0, step=0.5, key="fc_pol_trpt")
        d_food = p3.slider("Food Insecurity Shift (pp)", -6.0, 0.0, -2.0, step=0.5, key="fc_pol_food")
        hpsa_red = p4.slider("HPSA Workforce Expansion (%)", 0, 50, 25, step=5, key="fc_pol_hpsa")

    policy_items = (
        ("access2_pct", float(d_unins)),
        ("lacktrpt_pct", float(d_trpt)),
        ("foodinsecu_pct", float(d_food)),
        ("hpsa_scale", float(1.0 - hpsa_red / 100.0)),
    )

    panel_scope = None
    if places_panel is not None:
        valid_fips = set(enriched["county_fips"])
        sub_p = places_panel[places_panel["county_fips"].isin(valid_fips)]
        if len(sub_p) >= 20:
            panel_scope = sub_p

    fc_res = _run_forecast_cached(strict_df, panel_scope, f"{state_scope}_{len(strict_df)}", float(damping), policy_items)
    traj_df = fc_res["trajectories"]
    summ_df = fc_res["summary"]

    bt_res = _run_backtest_cached(places_panel, float(damping)) if places_panel is not None else None

    c_traj = traj_df[traj_df["county_fips"] == focus_fips].sort_values("horizon")
    c_summ = summ_df[summ_df["county_fips"] == focus_fips].iloc[0]
    c_row = enriched[enriched["county_fips"] == focus_fips].iloc[0]

    # Top KPI Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    reg = str(c_summ["regime"])
    reg_accent = {
        "Accelerating Crisis": "crimson",
        "Chronic High Burden": "amber",
        "Emerging Watchlist": "violet",
    }.get(reg, "emerald")
    _kpi_card(k1, "Current Baseline (2025)", f"{c_summ['current_score']:.1f}", f"EB trend: {c_summ['annual_slope_eb']:+.2f} pts/yr ({int(c_summ['n_history_waves'])} waves)", "cyan")
    _kpi_card(k2, "Short-Term (+1Y / +2Y)", f"{c_summ['proj_1y']:.1f} → {c_summ['proj_2y']:.1f}", f"Years 2026–2027 (phi={damping:.2f})", "violet")
    _kpi_card(k3, "Long-Term (+5Y / +10Y)", f"{c_summ['proj_5y']:.1f} → {c_summ['proj_10y']:.1f}", f"95% PI width at 10Y: {c_summ['ci95_width_10y']:.1f} pts", "amber")
    cf_10y = float(c_summ["counterfactual_10y"])
    pol_save = cf_10y - float(c_summ["proj_10y"])
    _kpi_card(k4, "Policy Counterfactual (10Y)", f"{cf_10y:.1f}", f"Scenario delta: {pol_save:+.1f} pts", "emerald")
    if bt_res is not None:
        _kpi_card(k5, reg, f"MAE {bt_res['mae']:.2f}", f"2023 Backtest 95% cov: {bt_res['coverage_95']:.1%}", reg_accent)
    else:
        _kpi_card(k5, "Trajectory Regime", reg, "Single-wave prior mode", reg_accent)

    # Row 1: Fan Chart + Exact Additive Waterfall
    r1_left, r1_right = st.columns([3, 2])
    with r1_left:
        fig_fan = go.Figure()

        # Plot real 2018-2023 historical proxy trace if available.
        if places_panel is not None:
            hist_full = places_panel[places_panel["county_fips"] == focus_fips].sort_values("brfss_year")
            if len(hist_full):
                # Compute wave proxy anchored to county's historical PLACES indicators.
                from accesskit.forecast import _compute_wave_proxy_scores

                hp_scored = _compute_wave_proxy_scores(places_panel)
                chist = hp_scored[hp_scored["county_fips"] == focus_fips].sort_values("brfss_year").dropna(subset=["_wave_proxy_score"])
                if len(chist):
                    fig_fan.add_trace(
                        go.Scatter(
                            x=chist["brfss_year"] + 2,  # map BRFSS survey year -> PLACES release year (2020..2025)
                            y=chist["_wave_proxy_score"],
                            mode="lines+markers",
                            name="Historical PLACES Releases (2020–2025)",
                            line=dict(color="#c084fc", width=2.5),
                            marker=dict(size=7, color="#c084fc", line=dict(color="#04070f", width=1)),
                        )
                    )

        yrs = c_traj["year"].to_numpy()
        # 95% Confidence Cone
        fig_fan.add_trace(
            go.Scatter(
                x=np.concatenate([yrs, yrs[::-1]]),
                y=np.concatenate([c_traj["ci95_high"], c_traj["ci95_low"].iloc[::-1]]),
                fill="toself",
                fillcolor="rgba(56, 189, 248, 0.13)",
                line=dict(color="rgba(0,0,0,0)"),
                hoverinfo="skip",
                name="95% Prediction Interval",
            )
        )
        # 80% Confidence Cone
        fig_fan.add_trace(
            go.Scatter(
                x=np.concatenate([yrs, yrs[::-1]]),
                y=np.concatenate([c_traj["ci80_high"], c_traj["ci80_low"].iloc[::-1]]),
                fill="toself",
                fillcolor="rgba(56, 189, 248, 0.24)",
                line=dict(color="rgba(0,0,0,0)"),
                hoverinfo="skip",
                name="80% Prediction Interval",
            )
        )
        # Baseline Projection
        fig_fan.add_trace(
            go.Scatter(
                x=yrs,
                y=c_traj["projected_score"],
                mode="lines+markers+text",
                name="Baseline Damped Projection",
                line=dict(color="#38bdf8", width=3.2),
                marker=dict(size=9, color="#38bdf8", line=dict(color="#04070f", width=1.5)),
                text=[f"Now {v:.1f}" if h == 0 else (f"+{h}Y {v:.1f}" if h in (5, 10) else "") for h, v in zip(c_traj["horizon"], c_traj["projected_score"])],
                textposition="top center",
                textfont=dict(size=10, color="#e0f2fe"),
            )
        )
        # Policy Counterfactual Trajectory
        fig_fan.add_trace(
            go.Scatter(
                x=yrs,
                y=c_traj["counterfactual_score"],
                mode="lines+markers",
                name="Policy Counterfactual",
                line=dict(color="#10b981", width=3.0, dash="dash"),
                marker=dict(size=8, symbol="diamond", color="#10b981"),
            )
        )
        fig_fan.add_hline(
            y=65,
            line_dash="dot",
            line_color="rgba(244, 63, 94, 0.55)",
            annotation_text="High-Burden Cutoff (65)",
            annotation_position="bottom right",
        )
        fig_fan.update_yaxes(title_text="Burden Score (0–100)", range=[0, 108])
        fig_fan.update_xaxes(title_text="Calendar Year (2020–2025 Obs · 2026–2035 Proj)")
        fig_fan.update_layout(hovermode="x unified")
        st.plotly_chart(
            _plotly_luminous_layout(
                fig_fan,
                height=480,
                title=f"Multi-Horizon Fan Forecast — {c_row['county']}, {c_row['state']}",
                margin=dict(l=54, r=24, t=58, b=76),
                legend_bottom=True,
            ),
            use_container_width=True,
        )

    with r1_right:
        drv_res = explain_county_drivers(strict_df, focus_fips, reference="median")
        drv_df = drv_res["drivers"]
        wf_x = ["Benchmark"] + [lbl.replace(" (18-64)", "") for lbl in drv_df["label"].tolist()] + ["Total"]
        wf_measure = ["absolute"] + ["relative"] * len(drv_df) + ["total"]
        wf_y = [drv_res["base_score"]] + drv_df["contribution"].tolist() + [drv_res["county_score"]]
        wf_text = (
            [f"{drv_res['base_score']:.1f}"]
            + [f"{v:+.1f}" for v in drv_df["contribution"]]
            + [f"{drv_res['county_score']:.1f}"]
        )
        fig_wf = go.Figure(
            go.Waterfall(
                x=wf_x,
                y=wf_y,
                measure=wf_measure,
                text=wf_text,
                textposition="outside",
                increasing=dict(marker=dict(color="#f43f5e")),
                decreasing=dict(marker=dict(color="#10b981")),
                totals=dict(marker=dict(color="#38bdf8")),
                connector=dict(line=dict(color="rgba(148,163,184,0.35)", width=1.2)),
            )
        )
        fig_wf.update_yaxes(title_text="Burden Points", range=[0, max(112.0, float(drv_res["county_score"]) + 14.0)])
        st.plotly_chart(
            _plotly_luminous_layout(
                fig_wf,
                height=480,
                title=f"Additive Attribution (Err {drv_res['sum_check_error']:.1e})",
                margin=dict(l=50, r=24, t=58, b=76),
            ),
            use_container_width=True,
        )

    # Row 2: 4-Quadrant Trajectory Matrix + Clinical Outcome Model Explainability
    r2_left, r2_right = st.columns([1, 1])
    with r2_left:
        sample_sum = summ_df.dropna(subset=["current_score", "delta_5y"]).copy()
        sample_sum["pop_size"] = np.clip(np.sqrt(sample_sum["population"].fillna(25_000)), 80, 1400)
        fig_quad = px.scatter(
            sample_sum.sample(min(len(sample_sum), 1400), random_state=42),
            x="current_score",
            y="delta_5y",
            color="regime",
            size="pop_size",
            size_max=18,
            color_discrete_map=_REGIME_COLORS,
            hover_name="county",
            hover_data={"state": True, "county_fips": True, "current_score": ":.1f", "proj_5y": ":.1f", "annual_slope_eb": ":+.2f", "pop_size": False},
            labels={"current_score": "Current Access Burden Score (2025)", "delta_5y": "Projected 5-Year Change (pts)"},
            title="4-Quadrant Trajectory Regime Map (2025 vs +5Y Delta)",
        )
        fig_quad.add_vline(x=65.0, line_dash="dash", line_color="rgba(248, 250, 252, 0.4)")
        fig_quad.add_hline(y=0.35 * sum(damping ** k for k in range(1, 6)), line_dash="dot", line_color="rgba(168, 85, 247, 0.5)")
        # Highlight Focus County
        fig_quad.add_trace(
            go.Scatter(
                x=[c_summ["current_score"]],
                y=[c_summ["delta_5y"]],
                mode="markers+text",
                marker=dict(size=16, symbol="star", color="#facc15", line=dict(color="#04070f", width=1.5)),
                text=[f"  {c_row['county']}"],
                textposition="middle right",
                name="Focus County",
                textfont=dict(color="#facc15", size=11),
            )
        )
        st.plotly_chart(
            _plotly_luminous_layout(
                fig_quad,
                height=460,
                margin=dict(l=54, r=24, t=56, b=76),
                legend_bottom=True,
            ),
            use_container_width=True,
        )

    with r2_right:
        target_map = {
            "Preventable Hospital Stays": ("preventable_hosp", "Preventable Hosp. Stays / 100k Medicare"),
            "Life Expectancy": ("life_expectancy", "County Life Expectancy (Years)"),
            "Premature Death (YPLL)": ("premature_death", "Premature Death (YPLL / 100k)"),
        }
        t_col, t_lbl = target_map[outcome_choice]
        if t_col in enriched.columns and enriched[t_col].notna().sum() >= 50:
            xai_feats = (
                "access2_pct", "lacktrpt_pct", "foodinsecu_pct", "ghlth_pct", "diabetes_pct",
                "pcp_rate_per100k", "other_pcp_rate_per100k", "broadband_pct", "rural_pct",
                "child_poverty_pct", "compound_shortage_index",
            )
            feat_lbls = (
                ("access2_pct", "Uninsured Adults (%)"),
                ("lacktrpt_pct", "Transport Barriers (%)"),
                ("foodinsecu_pct", "Food Insecurity (%)"),
                ("ghlth_pct", "Fair/Poor Health (%)"),
                ("diabetes_pct", "Diagnosed Diabetes (%)"),
                ("pcp_rate_per100k", "PCPs per 100k (CHR&R)"),
                ("other_pcp_rate_per100k", "NP/PA Providers per 100k"),
                ("broadband_pct", "Household Broadband (%)"),
                ("rural_pct", "Rural Share (%)"),
                ("child_poverty_pct", "Child Poverty (%)"),
                ("compound_shortage_index", "HRSA Compound Shortage Index"),
            )
            try:
                xai = _run_outcome_xai_cached(enriched, t_col, xai_feats, focus_fips, feat_lbls, f"{state_scope}_{t_col}")
                imp = xai["importances"].head(10).iloc[::-1]
                fig_imp = go.Figure(
                    go.Bar(
                        x=imp["importance_mean"],
                        y=imp["label"],
                        orientation="h",
                        error_x=dict(type="data", array=imp["importance_std"], color="#94a3b8"),
                        marker=dict(color=imp["importance_mean"], colorscale=_AURORA_SCALE),
                        hovertemplate="%{y}<br>Permutation R2 Drop: %{x:.3f}<extra></extra>",
                    )
                )
                met = xai["metrics"]
                fig_imp.update_xaxes(title_text="Permutation R² Drop (Hold-Out)")
                st.plotly_chart(
                    _plotly_luminous_layout(
                        fig_imp,
                        height=460,
                        title=f"XAI -> {outcome_choice} (R²={met['r2']:.2f}, ρ={met['spearman_rho']:.2f})",
                        margin=dict(l=175, r=24, t=56, b=60),
                    ),
                    use_container_width=True,
                )
                with st.expander("Inspect Local County Perturbation & Partial Dependence Curve", expanded=False):
                    st.caption(xai["caveat"])
                    lc1, lc2 = st.columns(2)
                    with lc1:
                        loc = xai["local_explanations"].head(8).iloc[::-1]
                        if len(loc):
                            fig_loc = go.Figure(
                                go.Bar(
                                    x=loc["local_effect"],
                                    y=loc["label"],
                                    orientation="h",
                                    marker_color=["#f43f5e" if v >= 0 else "#10b981" for v in loc["local_effect"]],
                                )
                            )
                            fig_loc.update_xaxes(title_text=f"Local Deviation vs Median ({t_lbl})")
                            st.plotly_chart(_plotly_luminous_layout(fig_loc, height=320, title=f"Local Drivers — {c_row['county']}"), use_container_width=True)
                    with lc2:
                        pdp = xai["pdp_df"]
                        if len(pdp):
                            fig_pdp = go.Figure(
                                go.Scatter(x=pdp["x"], y=pdp["y_mean"], mode="lines+markers", line=dict(color="#a855f7", width=3), marker=dict(size=6))
                            )
                            fig_pdp.update_xaxes(title_text=str(pdp["label"].iloc[0]))
                            fig_pdp.update_yaxes(title_text=f"Mean Predicted {outcome_choice}")
                            st.plotly_chart(_plotly_luminous_layout(fig_pdp, height=320, title="1D Partial Dependence (#1 Predictor)"), use_container_width=True)
            except ValueError as exc:
                st.info(f"Clinical outcome XAI skipped for {state_scope}: {exc}")
        else:
            st.info("CHR&R enriched clinical indicators not found in active cache; showing burden decomposition only.")

    # Row 3: Horizon-Grouped Action Playbook
    st.markdown("### Explainability-Driven Action Playbook")
    actions_df = recommend_county_actions(
        c_row,
        drv_df,
        c_summ,
        chrr_row=c_row.to_dict(),
        hrsa_multi_row=c_row.to_dict(),
    )

    h_styles = {
        "0–1 yr Immediate": ("ak-action-card ak-action-imm", "IMMEDIATE · 0–1 YR"),
        "1–2 yr Near-Term": ("ak-action-card ak-action-near", "NEAR-TERM · 1–2 YR"),
        "5–10 yr Structural": ("ak-action-card ak-action-long", "STRUCTURAL · 5–10 YR"),
    }
    for _, arow in actions_df.iterrows():
        cls_name, h_tag = h_styles.get(str(arow["horizon"]), ("ak-action-card", str(arow["horizon"])))
        st.markdown(
            f"""
            <div class="{cls_name}">
                <div class="ak-action-hdr">
                    <span class="ak-action-title">{html.escape(str(arow['action_title']))}</span>
                    <span>
                        <span class="ak-action-tag">{html.escape(h_tag)}</span>
                        <span class="ak-action-tag">{html.escape(str(arow['priority']))} · {html.escape(str(arow['domain']))}</span>
                    </span>
                </div>
                <div class="ak-action-meta">
                    <strong>Trigger Driver:</strong> {html.escape(str(arow['trigger_driver']))}<br>
                    <strong>Evidence & Lever:</strong> {html.escape(str(arow['evidence']))} · <code>{html.escape(str(arow['target_lever']))}</code>
                </div>
                <div class="ak-guardrail">
                    <strong>Readiness Guardrail:</strong> {html.escape(str(arow['readiness_guardrail']))}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    brief_lines = [
        f"# AccessKit County Forecast & Action Brief: {c_row['county']} County, {c_row['state']} ({focus_fips})",
        "",
        f"- **Regime:** {c_summ['regime']} (Current Score: {c_summ['current_score']:.1f}/100, EB Slope: {c_summ['annual_slope_eb']:+.2f} pts/yr)",
        f"- **Projected Trajectory (Damping {damping:.2f}):** +1Y `{c_summ['proj_1y']:.1f}` | +2Y `{c_summ['proj_2y']:.1f}` | +5Y `{c_summ['proj_5y']:.1f}` | +10Y `{c_summ['proj_10y']:.1f}` (95% PI width: {c_summ['ci95_width_10y']:.1f})",
        f"- **Counterfactual 10Y Score under Policy Scenario:** `{cf_10y:.1f}` ({pol_save:+.1f} pts vs baseline)",
        "",
        "## Exact Driver Attribution vs Scope Benchmark",
        drv_df[["label", "raw_value", "percentile", "contribution"]].to_markdown(index=False),
        "",
        "## Recommended Actions",
        actions_df[["horizon", "priority", "action_title", "trigger_driver", "readiness_guardrail"]].to_markdown(index=False),
        "",
        "_Caveat: Non-causal predictive & prioritization screening output._",
    ]
    exp1, exp2 = st.columns(2)
    exp1.download_button(
        "Download County Action Brief (.md)",
        "\n".join(brief_lines).encode(),
        file_name=f"accesskit_action_brief_{focus_fips}.md",
        mime="text/markdown",
    )
    exp2.download_button(
        "Download All 1/2/5/10Y County Forecasts (.csv)",
        summ_df.to_csv(index=False).encode(),
        file_name=f"accesskit_forecasts_{state_scope.lower()}.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Tab 3: Uncertainty & Stability Audit
# ---------------------------------------------------------------------------
def _render_tab_uncertainty(strict_df: pd.DataFrame, state_scope: str, include_hrsa: bool, budget_k: int) -> None:
    import plotly.express as px
    import plotly.graph_objects as go

    st.markdown(
        "<div class='ak-banner'>"
        "<strong>Uncertainty Propagation & Selection Stability:</strong> CDC PLACES rates carry 95% confidence bounds and 657 counties "
        "lack optional HRSN items. Propagating CI noise and weighting perturbations separates rock-solid Top-K targets from statistical noise."
        "</div>",
        unsafe_allow_html=True,
    )
    u1, u2, u3 = st.columns(3)
    n_sim = u1.select_slider("Monte Carlo Draws", options=[100, 250, 500], value=100, key="unc_nsim")
    corr_mode = u2.selectbox("Error Correlation Model", ["independent", "empirical_copula"], key="unc_corr")
    weight_mode = u3.selectbox("Weighting Scenario", ["equal", "dirichlet", "leave_one_out"], key="unc_wt")

    res = _run_uncertainty_cached(strict_df, state_scope, include_hrsa, int(n_sim), corr_mode, weight_mode, int(budget_k))
    mc_sum = res["mc"]["summary"]
    tbl = res["table"]
    freq_col = [c for c in tbl.columns if c.startswith(("inclusion_prob_k", "scenario_selection_freq_k"))][0]

    k1, k2, k3, k4 = st.columns(4)
    _kpi_card(k1, "Median Rank IQR", f"{mc_sum['median_rank_iqr']:.1f}", f"Across {mc_sum['n_counties']:,} counties", "cyan")
    _kpi_card(k2, "Mean Top-10% MCSE", f"{mc_sum['mean_mc_se_top10pct']:.4f}", f"Max MCSE: {mc_sum['max_mc_se_top10pct']:.4f}", "violet")
    _kpi_card(k3, "Smoke vs Full Diff", f"{mc_sum['convergence_mean_abs_diff']:.4f}", "Mean absolute freq drift", "amber")
    _kpi_card(k4, "High-Confidence Core", f"{int((tbl[freq_col] >= 0.80).sum()):,}", f"Counties selected >=80% at K={budget_k}", "emerald")

    c_left, c_right = st.columns([3, 2])
    with c_left:
        top25 = tbl.sort_values("rank_median").head(25).iloc[::-1].copy()
        top25["label"] = top25["county"].astype(str) + ", " + top25["state"].astype(str)
        fig_cat = go.Figure()
        fig_cat.add_trace(
            go.Scatter(
                x=top25["rank_median"],
                y=top25["label"],
                mode="markers",
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=(top25["rank_ci_high"] - top25["rank_median"]).clip(lower=0),
                    arrayminus=(top25["rank_median"] - top25["rank_ci_low"]).clip(lower=0),
                    color="rgba(148, 163, 184, 0.5)",
                ),
                marker=dict(size=10, color=top25[freq_col], colorscale=_EMERALD_SCALE, showscale=True, colorbar=dict(title="Freq")),
                hovertemplate="%{y}<br>Median rank: %{x:.1f}<br>95% CI: [%{customdata[0]:.0f}, %{customdata[1]:.0f}]<extra></extra>",
                customdata=np.column_stack([top25["rank_ci_low"], top25["rank_ci_high"]]),
            )
        )
        fig_cat.update_xaxes(title_text="Simulated Rank (1 = Highest Burden, 95% Interval)")
        st.plotly_chart(
            _plotly_luminous_layout(fig_cat, height=520, title="Caterpillar Rank Intervals — Top 25 Counties", margin=dict(l=135, r=24, t=58, b=48)),
            use_container_width=True,
        )

    with c_right:
        drv = tbl["primary_instability_driver"].value_counts().reset_index()
        drv.columns = ["driver", "counties"]
        fig_drv = px.bar(
            drv, x="counties", y="driver", orientation="h", color="driver",
            color_discrete_sequence=["#38bdf8", "#a855f7", "#f59e0b", "#10b981", "#f43f5e"],
            title="Primary Instability Driver Attribution",
            labels={"counties": "Counties", "driver": ""},
        )
        fig_drv.update_layout(showlegend=False)
        st.plotly_chart(_plotly_luminous_layout(fig_drv, height=250), use_container_width=True)

        if "access2_pct" in res["eb"]:
            eb_df = res["eb"]["access2_pct"].dropna(subset=["raw", "eb_mean"])
            fig_eb = px.scatter(
                eb_df.sample(min(len(eb_df), 800), random_state=42),
                x="raw", y="eb_mean", color="se", color_continuous_scale=_AURORA_SCALE,
                hover_data={"county": True, "state": True, "se": ":.2f"},
                labels={"raw": "Raw Uninsured (%)", "eb_mean": "EB Shrunk (%)", "se": "SE"},
                title="Empirical Bayes Shrinkage (Uninsured 18–64)",
            )
            lo_v, hi_v = float(min(eb_df["raw"].min(), eb_df["eb_mean"].min())), float(max(eb_df["raw"].max(), eb_df["eb_mean"].max()))
            fig_eb.add_trace(go.Scatter(x=[lo_v, hi_v], y=[lo_v, hi_v], mode="lines", line=dict(dash="dash", color="#94a3b8"), showlegend=False))
            st.plotly_chart(_plotly_luminous_layout(fig_eb, height=260), use_container_width=True)

    st.download_button("Download Uncertainty Audit Table (CSV)", tbl.sort_values("rank_median").to_csv(index=False).encode(), f"accesskit_uncertainty_{state_scope.lower()}.csv", "text/csv")
    st.dataframe(tbl.sort_values("rank_median").head(300), use_container_width=True)


# ---------------------------------------------------------------------------
# Tab 4: Spatial Access & Border Effects
# ---------------------------------------------------------------------------
def _render_tab_spatial(national_strict_df: pd.DataFrame, chrr_df: pd.DataFrame | None) -> None:
    import plotly.graph_objects as go

    st.markdown(
        "<div class='ak-warn-banner'>"
        "<strong>Geodesic Distance Caveat:</strong> Spatial 2SFCA/E2SFCA computations use straight-line centroid distances (km) "
        "to expose cross-border catchment distortion. Supply a road-network OD matrix via Python API for local siting."
        "</div>",
        unsafe_allow_html=True,
    )
    s1, s2, s3, s4 = st.columns(4)
    catchment_km = s1.slider("Catchment Radius (km)", 30, 150, 60, step=10, key="sp_catch")
    decay = s2.selectbox("Distance Decay", ["gaussian", "zones", "step"], key="sp_decay")
    sigma = s3.slider("Gaussian Sigma (km)", 15, 60, 30, step=5, disabled=(decay != "gaussian"), key="sp_sigma")
    conus_states = sorted(
        national_strict_df[national_strict_df["latitude"].between(23.0, 50.5) & national_strict_df["longitude"].between(-126.0, -65.0)]["state"].unique()
    )
    default_st = "IL" if "IL" in conus_states else conus_states[0]
    border_state = s4.selectbox("Border-Effect State", conus_states, index=conus_states.index(default_st), key="sp_state")

    res = _run_spatial_cached(national_strict_df, chrr_df, float(catchment_km), decay, float(sigma), border_state)
    st.caption(f"Supply source: **{res['supply_source']}**")

    conus, be = res["conus"], res["border"]
    if len(be):
        abs_pct = be["border_pct_change"].abs().dropna()
        b1, b2, b3, b4 = st.columns(4)
        _kpi_card(b1, f"{border_state} Counties", f"{len(be):,}", "Evaluated in CONUS", "cyan")
        _kpi_card(b2, "Affected > 1%", f"{int((abs_pct > 1.0).sum()):,}", "Cross-border provider spillover", "violet")
        _kpi_card(b3, "Median |% Change|", f"{abs_pct.median():.2f}%", "Within-state vs cross-border", "amber")
        _kpi_card(b4, "Max |% Change|", f"{abs_pct.max():.1f}%", "Peak administrative border distortion", "crimson")

    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(
            _plot_choropleth_fig(conus, "spatial_access_pcp_per_10k", "Spatial PCP / 10k", f"CONUS Spatial Accessibility ({decay.upper()}, {catchment_km} km)", reverse_scale=True),
            use_container_width=True,
        )
    with right:
        if len(be):
            top_be = be.assign(abs_chg=be["border_pct_change"].abs()).nlargest(15, "abs_chg").iloc[::-1]
            fig_be = go.Figure()
            fig_be.add_trace(go.Bar(name="Within-State Only", y=top_be["county"], x=top_be["access_within_10k"], orientation="h", marker_color="#f97316"))
            fig_be.add_trace(go.Bar(name="Cross-Border Included", y=top_be["county"], x=top_be["access_cross_10k"], orientation="h", marker_color="#10b981"))
            fig_be.update_layout(barmode="group", xaxis_title="Effective PCPs per 10k")
            st.plotly_chart(
                _plotly_luminous_layout(fig_be, height=520, title=f"{border_state} Border Truncation — Top 15", margin=dict(l=110, r=24, t=58, b=68), legend_bottom=True),
                use_container_width=True,
            )

    if len(be):
        st.download_button(f"Download {border_state} Border-Effect Table (CSV)", be.sort_values("border_pct_change", key=lambda s: s.abs(), ascending=False).to_csv(index=False).encode(), f"accesskit_border_effect_{border_state.lower()}.csv", "text/csv")
        st.dataframe(be.sort_values("border_pct_change", key=lambda s: s.abs(), ascending=False), use_container_width=True)


# ---------------------------------------------------------------------------
# Tab 5: Budget & Equity Allocation
# ---------------------------------------------------------------------------
def _render_tab_allocation(strict_df: pd.DataFrame, chrr_df: pd.DataFrame | None, state_scope: str) -> None:
    import plotly.express as px

    st.markdown(
        "<div class='ak-warn-banner'>"
        "<strong>Scenario Experiment Only:</strong> Compares Greedy, Cost-Benefit, Exact MILP, and Uncertainty-Penalized Robust MILP "
        "under explicit equity-share constraints without assuming unverified clinical cost-effectiveness."
        "</div>",
        unsafe_allow_html=True,
    )
    work = strict_df.dropna(subset=["access_burden_score_raw", "population"]).copy()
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

    a1, a2, a3, a4 = st.columns(4)
    max_b = max(int(min(len(work), 200)), 15)
    budget = a1.slider("Stylized Budget (B)", 10, max_b, min(60, max_b), step=5, key="alloc_b")
    cost_mode = a2.selectbox("County Cost Model", ["Population-Scaled (log10)", "Uniform (1.0 per county)"], key="alloc_cost")
    lam = a3.slider("Uncertainty Penalty (lambda)", 0.0, 3.0, 1.0, step=0.25, key="alloc_lam")
    target_grp = sorted(work["equity_group"].unique())[0]
    floor_pct = a4.slider(f"Min Budget Share: {target_grp} (%)", 0, 95, 0, step=5, key="alloc_floor")

    pop = np.maximum(pd.to_numeric(work["population"], errors="coerce").to_numpy(), 100.0)
    if cost_mode.startswith("Population") and pop.max() > pop.min():
        lp = np.log10(pop)
        work["stylized_cost"] = np.round(0.6 + 1.6 * (lp - lp.min()) / (lp.max() - lp.min()), 3)
    else:
        work["stylized_cost"] = 1.0

    floor = {target_grp: floor_pct / 100.0} if floor_pct > 0 else None
    results, summary_rows = {}, []
    for method in ("greedy_rank", "cost_benefit", "exact_milp", "robust_milp"):
        res = allocate_resources(
            work,
            budget=float(budget),
            need_col="access_burden_score_raw",
            cost_col="stylized_cost",
            uncertainty_col="uncertainty_proxy",
            method=method,
            uncertainty_penalty=float(lam),
            group_col="equity_group",
            min_group_budget_share=floor,
        )
        results[method] = res
        sel = res["selected_df"]
        summary_rows.append(
            {
                "Method": method,
                "Status": res["status"],
                "Selected": res["n_selected"],
                "Raw Need Sum": round(res["objective_raw"], 1),
                "Total Cost": round(res["total_cost"], 2),
                "Budget Used (%)": round(res["budget_utilization"] * 100, 1),
                "Violations": res["constraint_violations"],
                "Optimality Gap": res["optimality_gap"],
                f"{target_grp} Share (%)": round(res["group_budget_shares"].get(target_grp, 0.0) * 100, 1),
                "Mean Uncertainty": round(float(sel["uncertainty_proxy"].mean()), 2) if len(sel) else np.nan,
            }
        )

    sum_df = pd.DataFrame(summary_rows)
    if (sum_df["Status"] == "infeasible").any():
        st.error(f"Infeasible under budget B={budget} and {floor_pct}% minimum share for {target_grp}.")
    st.dataframe(sum_df, use_container_width=True)

    c_left, c_right = st.columns([2, 3])
    with c_left:
        valid_s = sum_df[sum_df["Status"] != "infeasible"].dropna(subset=["Mean Uncertainty"])
        if len(valid_s):
            fig_tr = px.scatter(
                valid_s, x="Mean Uncertainty", y="Raw Need Sum", size="Selected", color="Method",
                color_discrete_sequence=["#38bdf8", "#a855f7", "#f59e0b", "#10b981"],
                hover_name="Method",
                title="Need Captured vs. Uncertainty Trade-Off",
            )
            st.plotly_chart(
                _plotly_luminous_layout(
                    fig_tr,
                    height=440,
                    margin=dict(l=54, r=28, t=56, b=76),
                    legend_bottom=True,
                ),
                use_container_width=True,
            )

    with c_right:
        rob_sel = results["robust_milp"]["selected_df"]
        if len(rob_sel):
            fig_sel = _plot_choropleth_fig(
                rob_sel, "access_burden_score_raw", "Need Score",
                f"Robust MILP (lambda={lam}) Selected Counties (n={len(rob_sel)})",
                single_state=None if state_scope == "ALL" else state_scope,
            )
            st.plotly_chart(_plotly_luminous_layout(fig_sel, height=440), use_container_width=True)

    if len(results["robust_milp"]["selected_df"]):
        st.download_button("Download Robust MILP Allocation (CSV)", results["robust_milp"]["selected_df"].to_csv(index=False).encode(), f"accesskit_robust_milp_b{budget}.csv", "text/csv")


# ---------------------------------------------------------------------------
# Tab 6: Custom CSV & Risk Lab
# ---------------------------------------------------------------------------
def _render_community_analytics(community: dict[str, pd.DataFrame], is_synthetic: bool) -> None:
    import plotly.express as px
    import plotly.graph_objects as go

    residents, areas = community["residents"], community["areas"]
    providers = community.get("providers")
    ratios = provider_ratios(areas, providers if providers is not None and len(providers) else None)
    shortage = shortage_score(areas, residents)
    burden = travel_burden(residents)

    k1, k2, k3, k4 = st.columns(4)
    _kpi_card(k1, "Residents", f"{len(residents):,}", "Simulated" if is_synthetic else "User CSV", "cyan")
    _kpi_card(k2, "Preventive Care Uptake", f"{residents['preventive_care_uptake'].mean():.1%}", "Baseline uptake rate", "emerald")
    _kpi_card(k3, "Median Travel Time", f"{burden['median_minutes']:.0f} min", f"p90: {burden['p90_minutes']:.0f} min", "amber")
    _kpi_card(k4, "Severe Shortage Areas", f"{int((shortage['shortage_band'] == 'severe shortage').sum())} / {len(areas)}", "Shortage score > 65", "crimson")

    c1, c2 = st.columns(2)
    with c1:
        fig_t = px.histogram(residents, x="travel_minutes", nbins=30, color_discrete_sequence=["#38bdf8"], labels={"travel_minutes": "Travel Minutes"}, title="Resident Travel-Time Burden")
        fig_t.add_vline(x=30, line_dash="dash", line_color="#f43f5e", annotation_text="30 min")
        fig_t.add_vline(x=burden["median_minutes"], line_color="#10b981", annotation_text=f"Median ({burden['median_minutes']:.0f}m)")
        st.plotly_chart(_plotly_luminous_layout(fig_t, height=380), use_container_width=True)

    with c2:
        top_sh = shortage.head(20).iloc[::-1].copy()
        top_sh["area_lbl"] = "Area " + top_sh["area_id"].astype(str)
        fig_sh = px.bar(
            top_sh, x="shortage_score", y="area_lbl", color="shortage_band", orientation="h",
            color_discrete_map={"adequate": "#10b981", "watch": "#eab308", "shortage": "#f97316", "severe shortage": "#f43f5e"},
            labels={"shortage_score": "Shortage Score (0–100)", "area_lbl": ""},
            title="Highest-Shortage Small Areas (Top 20)",
        )
        st.plotly_chart(_plotly_luminous_layout(fig_sh, height=380), use_container_width=True)

    st.markdown("### Calibrated Missed-Care Risk Modeling & Subgroup Fairness (`v0.4.0`)")
    m1, m2, m3 = st.columns(3)
    model_type = m1.selectbox("Model Family", ["logistic", "gradient_boosting"], key="lab_model")
    cw_choice = m2.selectbox("Class Weight", ["None (Calibrated Default)", "balanced (Legacy Reweighted)"], key="lab_cw")
    cal_method = m3.selectbox("Post-Hoc Calibration (Train Split Only)", ["none", "sigmoid", "isotonic"], key="lab_cal")

    X, y = build_feature_matrix(community)
    cw = "balanced" if cw_choice.startswith("balanced") else None
    result = train_baseline(X, y, model_type=model_type, class_weight=cw, calibrate=cal_method)
    met = result["metrics"]
    slope_int = calibration_slope_intercept(result["y_test"], result["y_prob"])

    r1, r2, r3, r4, r5 = st.columns(5)
    _kpi_card(r1, "ROC-AUC", f"{met['roc_auc']:.3f}", "Hold-out discrimination", "cyan")
    _kpi_card(r2, "Brier Score", f"{met['brier_score']:.3f}", "Probabilistic accuracy", "emerald")
    _kpi_card(r3, "ECE", f"{met['ece']:.4f}", "Expected calibration error", "violet")
    _kpi_card(r4, "Mean Pred vs Prev", f"{met['mean_predicted']:.3f} vs {met['prevalence']:.3f}", f"Slope: {slope_int['slope']:.2f}", "amber")
    _kpi_card(r5, "Precision @ Top 10%", f"{met['precision_at_top_decile']:.1%}", f"Recall: {met['recall_at_top_decile']:.1%}", "crimson")

    cal_df = calibration_table(result["y_test"], result["y_prob"])
    cl, cr = st.columns(2)
    with cl:
        fig_cal = go.Figure()
        lim = float(max(cal_df["mean_predicted"].max(), cal_df["observed_rate"].max(), 0.1)) * 1.08
        fig_cal.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", line=dict(dash="dash", color="#94a3b8"), name="Perfect Calibration"))
        fig_cal.add_trace(go.Scatter(x=cal_df["mean_predicted"], y=cal_df["observed_rate"], mode="lines+markers", line=dict(color="#38bdf8", width=2.8), marker=dict(size=8), name="Model Deciles"))
        fig_cal.update_xaxes(title_text="Mean Predicted Risk")
        fig_cal.update_yaxes(title_text="Observed Missed-Care Rate")
        st.plotly_chart(_plotly_luminous_layout(fig_cal, height=360, title="Reliability Curve (Hold-Out)"), use_container_width=True)

    with cr:
        test_res = residents.set_index("resident_id").loc[result["X_test"].index]
        for by in ("insurance", "sex"):
            if by in test_res.columns:
                st.write(f"**Subgroup Fairness — {by.title()}**")
                st.dataframe(subgroup_metrics(test_res[by], result["y_test"], result["y_prob"]).round(3), use_container_width=True)

    with st.expander("Area Provider Ratios, Care Gaps & Shortage Table", expanded=False):
        for by in ("insurance", "sex"):
            if by in residents.columns:
                st.write(f"**Care Gaps by {by.title()}**")
                st.dataframe(care_gap_rates(residents, by), use_container_width=True)
        st.dataframe(shortage.merge(ratios[["area_id", "share_accepting_new"]], on="area_id", how="left"), use_container_width=True)


def _render_tab_lab() -> None:
    st.markdown(
        "<div class='ak-banner'>"
        "<strong>Custom CSV & Teaching Sandbox:</strong> Upload your own de-identified resident/area CSVs (processed 100% locally) "
        "or explore a seeded synthetic community to audit calibration and subgroup fairness."
        "</div>",
        unsafe_allow_html=True,
    )
    lab_mode = st.radio("Workspace Mode", ["Upload Your Own CSVs", "Synthetic Teaching Sandbox"], horizontal=True, key="lab_mode")
    if lab_mode == "Upload Your Own CSVs":
        sample = generate_community(CommunityConfig(n_residents=250, n_areas=10, seed=7))
        with st.expander("Required CSV Schema & One-Click Sample Templates", expanded=True):
            schema_df = pd.DataFrame(
                [
                    {"File": "residents.csv", "Required Columns": "resident_id, area_id, travel_minutes, preventive_care_uptake (0/1)", "Optional Columns (Auto-Defaulted)": "age, sex, insurance, chronic_condition_count, transport_access, language_concordant"},
                    {"File": "areas.csv", "Required Columns": "area_id, population (> 0)", "Optional Columns (Auto-Defaulted)": "rurality_score, deprivation_score, n_providers, latitude, longitude"},
                    {"File": "providers.csv (optional)", "Required Columns": "provider_id, area_id", "Optional Columns (Auto-Defaulted)": "accepting_new_patients, evening_hours"},
                ]
            )
            st.table(schema_df)
            t1, t2, t3 = st.columns(3)
            t1.download_button("Download residents_template.csv", sample["residents"].to_csv(index=False).encode(), "residents_template.csv", "text/csv")
            t2.download_button("Download areas_template.csv", sample["areas"].to_csv(index=False).encode(), "areas_template.csv", "text/csv")
            t3.download_button("Download providers_template.csv", sample["providers"].to_csv(index=False).encode(), "providers_template.csv", "text/csv")

        u1, u2, u3 = st.columns(3)
        res_f = u1.file_uploader("Upload residents.csv (required)", type="csv", key="up_res")
        area_f = u2.file_uploader("Upload areas.csv (required)", type="csv", key="up_area")
        prov_f = u3.file_uploader("Upload providers.csv (optional)", type="csv", key="up_prov")
        if res_f and area_f:
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    paths = {}
                    for name, uploaded in [("residents", res_f), ("areas", area_f), ("providers", prov_f)]:
                        if uploaded is not None:
                            p = Path(tmp) / f"{name}.csv"
                            p.write_bytes(uploaded.getvalue())
                            paths[name] = str(p)
                    community = load_community_csv(paths["residents"], paths["areas"], paths.get("providers"))
                _render_community_analytics(community, is_synthetic=False)
            except ValueError as exc:
                st.error(f"CSV validation failed: {exc}")
        else:
            st.info("Upload both `residents.csv` and `areas.csv` above (or download the templates to test immediately).")
    else:
        s1, s2 = st.columns(2)
        n_res = s1.slider("Synthetic Residents", 1000, 20000, 6000, step=1000, key="syn_n")
        seed = s2.number_input("Random Seed", value=42, step=1, key="syn_seed")
        community = generate_community(CommunityConfig(n_residents=int(n_res), seed=int(seed)))
        _render_community_analytics(community, is_synthetic=True)


# ---------------------------------------------------------------------------
# Tab 7: User Guide, Data Ledger & Methods
# ---------------------------------------------------------------------------
def _render_tab_guide(bundle: dict[str, object]) -> None:
    st.markdown("## User Guide, Federal Data Fusion Ledger & Methods")
    g1, g2, g3 = st.columns(3)
    with g1:
        st.markdown(
            "<div class='ak-card'><strong>1. Health Policy & Strategy</strong><br>"
            "Start in <em>National & State Explorer</em>, inspect state-level & 360° county fingerprints, then switch to "
            "<em>Forecasting, Explainability & Action Plan</em> for 1/2/5/10Y trajectories and policy simulations.</div>",
            unsafe_allow_html=True,
        )
    with g2:
        st.markdown(
            "<div class='ak-card ak-card-violet'><strong>2. Methodologists</strong><br>"
            "Audit CI rank stability via Monte Carlo draws, measure cross-border E2SFCA truncation, "
            "and compare Greedy vs Exact & Robust MILP under subgroup constraints.</div>",
            unsafe_allow_html=True,
        )
    with g3:
        st.markdown(
            "<div class='ak-card ak-card-emerald'><strong>3. Local Health Systems</strong><br>"
            "Upload custom local <code>residents.csv</code> + <code>areas.csv</code> inside <em>Custom CSV & Risk Lab</em> (zero data leave your machine) "
            "to calibrate missed-care models and audit subgroup fairness.</div>",
            unsafe_allow_html=True,
        )

    st.markdown("### Integrated Open Federal Data Ledger")
    ledger = [
        {"Dataset": "CDC PLACES 2025 Release (BRFSS 2023)", "Agency": "CDC / RWJF", "Coverage": f"{len(bundle['places']):,} counties (48 states + DC; KY & PA absent)", "Role": "Baseline prevalence + 95% CIs, strict burden ranking, Monte Carlo"},
        {"Dataset": "CDC PLACES Historical Panel (2020–2025 Releases)", "Agency": "CDC / Socrata", "Coverage": f"{len(bundle['places_panel']):,} county-year rows (BRFSS 2018–2023)" if bundle["places_panel"] is not None else "Not staged in cache", "Role": "6-wave OLS slope estimation, Empirical Bayes trend shrinkage, 2023 walk-forward backtest"},
        {"Dataset": "HRSA HPSA Tri-Discipline (PC, MH, DH)", "Agency": "HRSA BHW", "Coverage": f"{len(bundle['hrsa_multi']):,} designated counties" if bundle["hrsa_multi"] is not None else f"{len(bundle['hrsa']):,} PC-HPSA counties", "Role": "Primary Care, Mental Health, Dental shortages & compound shortage index"},
        {"Dataset": "HRSA Medically Underserved Areas/Pop (MUA/P)", "Agency": "HRSA BHW", "Coverage": "Designated MUA/P service areas (IMU < 62)", "Role": "Structural capital & FQHC expansion eligibility triggers"},
        {"Dataset": "County Health Rankings & Roadmaps (2024–2025)", "Agency": "UWPHI / RWJF", "Coverage": f"{len(bundle['chrr']):,} counties (20 indicators + YoY deltas)" if bundle["chrr"] is not None else "Not staged in cache", "Role": "Preventable Hospital Stays outcome modeling, AMA PCPs for E2SFCA, broadband & rural guardrails"},
    ]
    st.table(pd.DataFrame(ledger))

    st.markdown("### Mathematical Formulations")
    st.latex(
        r"\hat{y}_{i,t+h} = y_{i,t} + \hat{\beta}_i^{\text{EB}} \sum_{k=1}^{h} \phi^k, \qquad "
        r"\sigma_i^2(h) = \sigma_{\text{meas},i}^2 + \left(\text{SE}(\hat{\beta}_i^{\text{EB}})\sum_{k=1}^h \phi^k\right)^2 "
        r"+ \sigma_{\text{rw}}^2 \sum_{k=1}^{h}\phi^{2(k-1)}"
    )
    st.latex(
        r"\Delta_{i,j} = w_i \left(r_{i,j} - \bar{r}_j\right), \quad \text{Base} + \sum_{j \in \mathcal{C}_i} \Delta_{i,j} = S_i^{\text{raw}}, \qquad "
        r"A_i^{\text{E2SFCA}} = \sum_{j} \frac{S_j \, w(d_{ij})}{\sum_{k} D_k \, w(d_{kj})}"
    )

    st.markdown("### Responsible Use & Non-Causal Research Boundaries")
    st.markdown(
        "- **Predictive vs. Causal:** Hold-out gradient-boosted permutation importance explains *associations* with Medicare Preventable Hospital Stays and Life Expectancy; it does **not** prove causal treatment effects.\n"
        "- **Geodesic vs. Network Travel Time:** Spatial E2SFCA maps use straight-line county-centroid geodesic distances (km); provide road-network OD matrices via Python API for facility siting.\n"
        "- **Screening Tool Only:** `accesskit` is an analytical decision-support platform—not an official HRSA HPSA/MUA designation or clinical medical device."
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="accesskit — Multi-Agency Healthcare Access & Forecasting Workbench",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_theme()

    with st.sidebar:
        st.markdown("### Global Analysis Controls")
        refresh_clicked = st.button("Refresh Public Data Cache", use_container_width=True)
        refresh_flag = 1 if refresh_clicked else 0

    bundle = _load_public_bundle(refresh_flag)
    places_all: pd.DataFrame = bundle["places"]
    hrsa_all: pd.DataFrame = bundle["hrsa"]
    places_panel: pd.DataFrame | None = bundle["places_panel"]
    hrsa_multi: pd.DataFrame | None = bundle["hrsa_multi"]
    chrr_df: pd.DataFrame | None = bundle["chrr"]

    available_states = sorted(places_all["state"].dropna().unique().tolist())
    with st.sidebar:
        scope_choice = st.selectbox("Geography Scope", ["National (All Counties)"] + available_states, index=0, key="sb_scope")
        state_scope = "ALL" if scope_choice.startswith("National") else scope_choice
        scoring_choice = st.radio("Scoring Engine", ["Strict v0.4.0 (Deterministic)", "Legacy v0.3.0 (Baseline)"], key="sb_scoring")
        scoring_mode = "strict" if scoring_choice.startswith("Strict") else "legacy"
        tie_policy = st.selectbox("Tie Policy", ["fips", "min", "average", "dense"], disabled=(scoring_mode == "legacy"), key="sb_tie")
        missing_policy = st.selectbox("Missing-Indicator Policy", ["available_mean", "require_all", "min_components"], key="sb_miss")
        min_comp = st.slider("Minimum Components Required", 1, 5, 4, key="sb_minc") if missing_policy == "min_components" else 1
        include_hrsa = st.toggle("Include HRSA HPSA Component", value=True, key="sb_hrsa")

        st.markdown("---")
        st.markdown("### Priority Screening Budget")
        budget_preset = st.selectbox("Budget Preset", ["Top 50", "Top 100", "Top 10%", "Custom"], index=1, key="sb_bpreset")

    df = _score_counties_cached(places_all, hrsa_all, state_scope, include_hrsa, scoring_mode, tie_policy, missing_policy, int(min_comp))
    strict_df = (
        df
        if scoring_mode == "strict"
        else _score_counties_cached(places_all, hrsa_all, state_scope, include_hrsa, "strict", "fips", missing_policy, int(min_comp))
    )
    national_strict_df = (
        strict_df
        if state_scope == "ALL"
        else _score_counties_cached(places_all, hrsa_all, "ALL", include_hrsa, "strict", "fips", "available_mean", 1)
    )

    n_scope = max(len(df), 1)
    with st.sidebar:
        if budget_preset == "Top 50":
            budget_k = min(50, n_scope)
        elif budget_preset == "Top 100":
            budget_k = min(100, n_scope)
        elif budget_preset == "Top 10%":
            budget_k = max(int(np.ceil(0.10 * n_scope)), 1)
        else:
            budget_k = st.slider("Custom Top-K", 5, min(n_scope, 500), min(50, n_scope), key="sb_bk")
        boundary_policy = st.selectbox("Boundary Tie Policy", ["include_ties", "exclude_ties", "canonical_fips"], key="sb_bpol")
        st.caption("Local execution only. Zero user data leave your machine.")

    n_missing_hrsn = int(strict_df["missing_hrsn"].sum())
    panel_pill = f"PLACES Panel 2018–2023 ({len(places_panel):,} rows)" if places_panel is not None else "PLACES Single-Wave"
    hrsa_pill = f"HRSA PC+MH+DH+MUA ({len(hrsa_multi):,} counties)" if hrsa_multi is not None else "HRSA PC HPSA"
    chrr_pill = f"CHR&R 2024–2025 ({len(chrr_df):,} counties)" if chrr_df is not None else "CHR&R Off"

    st.markdown(
        f"""
        <div class="ak-hero">
            <div class="ak-hero-top">
                <div class="ak-brand-wrap">
                    <h1 class="ak-brand">accesskit</h1>
                    <span class="ak-badge">v{__version__} · Spatial & Trajectory Intelligence</span>
                </div>
                <span class="ak-live-badge"><span class="ak-pulse"></span> MULTI-AGENCY DATA FUSION ACTIVE</span>
            </div>
            <p class="ak-sub">
                Uncertainty-aware U.S. county healthcare-access screening, 1/2/5/10-year Empirical-Bayes trajectory forecasting,
                exact driver & clinical-outcome explainability, and constrained equity resource allocation.
            </p>
            <div class="ak-strip">
                <span class="ak-pill ak-pill-accent">{len(places_all):,} Counties · {places_all['state'].nunique()} States/DC</span>
                <span class="ak-pill ak-pill-accent">{panel_pill}</span>
                <span class="ak-pill ak-pill-accent">{hrsa_pill}</span>
                <span class="ak-pill ak-pill-accent">{chrr_pill}</span>
                <span class="ak-pill ak-pill-warn">KY & PA absent in PLACES 2025 · {n_missing_hrsn:,} counties missing HRSN</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
        [
            "1. National & State Explorer",
            "2. Forecasting, Explainability & Action Plan",
            "3. Uncertainty & Stability Audit",
            "4. Spatial Access & Border Effects",
            "5. Budget & Equity Allocation",
            "6. Custom CSV & Risk Lab",
            "7. User Guide, Data Ledger & Methods",
        ]
    )

    with tab1:
        _render_tab_explorer(
            df, strict_df, places_all, hrsa_all, chrr_df, hrsa_multi,
            state_scope, include_hrsa, scoring_mode, missing_policy,
            int(min_comp), int(budget_k), boundary_policy,
        )
    with tab2:
        _render_tab_forecasting(strict_df, places_panel, chrr_df, hrsa_multi, state_scope)
    with tab3:
        _render_tab_uncertainty(strict_df, state_scope, include_hrsa, int(budget_k))
    with tab4:
        _render_tab_spatial(national_strict_df, chrr_df)
    with tab5:
        _render_tab_allocation(strict_df, chrr_df, state_scope)
    with tab6:
        _render_tab_lab()
    with tab7:
        _render_tab_guide(bundle)


if __name__ == "__main__":
    main()
