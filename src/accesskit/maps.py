"""National map visualizations — dark, print-ready, honest.

Three static figures (matplotlib only, no geojson download):

- ``plot_national_map`` — hero map: every U.S. county as a glowing
  centroid dot on a dark canvas, sized by population, colored by
  access-burden score on a custom perceptual colormap, with Alaska /
  Hawaii insets and annotated extremes.
- ``plot_state_tile_cartogram`` — equal-area tile-grid cartogram of
  states (one tile per state, so small states stay visible).
- ``plot_measure_small_multiples`` — four access measures as small
  centroid maps on a shared dark canvas.

Plus ``write_plotly_choropleth`` — an interactive county choropleth
HTML (plotly optional extra, ``pip install accesskit-health[maps]``)
using plotly's built-in USA county geometry keyed by FIPS.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

# Custom perceptual ramp: deep indigo -> teal -> gold -> ember red.
# Monotonic in lightness through the middle so ordering reads even in
# grayscale; warm end = worse access.
ACCESSKIT_CMAP = LinearSegmentedColormap.from_list(
    "accesskit_ember",
    ["#1b2a6b", "#155e8a", "#0d9488", "#65a30d", "#eab308",
     "#f97316", "#dc2626", "#7f1d1d"],
)

_BG = "#0b1020"
_PANEL = "#111830"
_INK = "#e8ecf8"
_MUTED = "#9aa7c7"

# Tile-grid positions (col, row), row 0 at top. Approximate geography,
# equal area per state — the standard cartogram trade-off.
STATE_TILES = {
    "AK": (0, 0), "ME": (11, 0),
    "WA": (0, 1), "ID": (1, 1), "MT": (2, 1), "ND": (3, 1),
    "MN": (4, 1), "WI": (5, 1), "MI": (6, 1), "NY": (9, 1),
    "VT": (10, 1), "NH": (11, 1),
    "OR": (0, 2), "NV": (1, 2), "WY": (2, 2), "SD": (3, 2),
    "IA": (4, 2), "IL": (5, 2), "IN": (6, 2), "OH": (7, 2),
    "PA": (8, 2), "NJ": (9, 2), "CT": (10, 2), "MA": (11, 2),
    "CA": (0, 3), "UT": (1, 3), "CO": (2, 3), "NE": (3, 3),
    "MO": (4, 3), "KY": (5, 3), "WV": (6, 3), "VA": (7, 3),
    "MD": (8, 3), "DE": (9, 3),
    "AZ": (1, 4), "NM": (2, 4), "KS": (3, 4), "AR": (4, 4),
    "TN": (5, 4), "NC": (6, 4), "SC": (7, 4), "DC": (8, 4),
    "OK": (3, 5), "LA": (4, 5), "MS": (5, 5), "AL": (6, 5),
    "GA": (7, 5),
    "HI": (0, 6), "TX": (3, 6), "FL": (7, 6), "PR": (8, 6),
}


def _dark_ax(fig, rect):
    ax = fig.add_axes(rect)
    ax.set_facecolor(_BG)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def _scatter_counties(ax, df, value_col, vmin, vmax, size_scale=1.0):
    """Glowing centroid dots: halo layer + core layer."""
    sizes = (np.sqrt(df["population"].fillna(0).clip(lower=0)) / 55.0
             ).clip(1.2, 42) * size_scale
    for alpha, scale in ((0.10, 3.2), (0.22, 1.9)):
        ax.scatter(df["longitude"], df["latitude"], s=sizes * scale,
                   c=df[value_col], cmap=ACCESSKIT_CMAP,
                   vmin=vmin, vmax=vmax, alpha=alpha, linewidths=0)
    return ax.scatter(df["longitude"], df["latitude"], s=sizes,
                      c=df[value_col], cmap=ACCESSKIT_CMAP,
                      vmin=vmin, vmax=vmax, alpha=0.92, linewidths=0)


def plot_national_map(counties: pd.DataFrame, path: str | Path,
                      value_col: str = "access_burden_score",
                      title: str = "Where healthcare access is hardest "
                                   "in America",
                      subtitle: str = "Counties in CDC PLACES, colored by "
                                      "access-burden score (0–100) · "
                                      "dot size = population") -> Path:
    """Hero map: all counties as glowing centroid dots, dark canvas."""
    df = counties.dropna(subset=["latitude", "longitude", value_col]).copy()
    vmin, vmax = 0.0, 100.0
    if value_col != "access_burden_score":
        vmin, vmax = float(df[value_col].quantile(0.02)), float(
            df[value_col].quantile(0.98))

    fig = plt.figure(figsize=(14, 8.6), dpi=200)
    fig.patch.set_facecolor(_BG)
    fig.text(0.045, 0.945, title, color=_INK, fontsize=25,
             fontweight="bold", ha="left", va="center")
    fig.text(0.045, 0.905, subtitle, color=_MUTED, fontsize=12.5,
             ha="left", va="center")

    ax = _dark_ax(fig, [0.02, 0.07, 0.96, 0.80])
    conus = df[(df["longitude"].between(-126, -65))
               & (df["latitude"].between(23, 50.5))]
    sc = _scatter_counties(ax, conus, value_col, vmin, vmax)
    ax.set_xlim(-126, -65)
    ax.set_ylim(23, 50.5)
    ax.set_aspect(1.25)

    # Alaska / Hawaii insets.
    for (states, xlim, ylim, rect, label) in [
            (["AK"], (-172, -128), (50, 72.5), [0.035, 0.075, 0.20, 0.20],
             "Alaska"),
            (["HI"], (-162, -154), (18, 23.2), [0.245, 0.075, 0.11, 0.11],
             "Hawaii")]:
        sub = df[df["state"].isin(states)]
        if len(sub):
            iax = _dark_ax(fig, rect)
            iax.set_facecolor(_PANEL)
            _scatter_counties(iax, sub, value_col, vmin, vmax,
                              size_scale=1.6)
            iax.set_xlim(*xlim)
            iax.set_ylim(*ylim)
            iax.set_aspect(1.6 if states == ["AK"] else 1.1)
            iax.text(0.04, 0.94, label, transform=iax.transAxes,
                     color=_MUTED, fontsize=9, va="top")

    # Annotated extremes (highest burden) with leader lines.
    top = conus.nlargest(3, value_col)
    offsets = [(26, 30), (-170, -55), (34, 34)]
    for (i, (_, r)), (dx, dy) in zip(enumerate(top.iterrows()), offsets):
        ax.annotate(
            f"{r['county']} County, {r['state']}\n"
            f"score {r[value_col]:.0f} · #{int(r.get('national_rank', i+1))} "
            f"of {len(df):,}",
            xy=(r["longitude"], r["latitude"]),
            xytext=(dx, dy), textcoords="offset points",
            color=_INK, fontsize=10.5, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=_MUTED, lw=1.0,
                            connectionstyle="arc3,rad=0.18"),
            bbox=dict(boxstyle="round,pad=0.35", fc=_PANEL,
                      ec="#2a3766", alpha=0.92))
    low = conus.nsmallest(1, value_col).iloc[0]
    ax.annotate(
        f"{low['county']} County, {low['state']}\n"
        f"score {low[value_col]:.0f} · lowest burden",
        xy=(low["longitude"], low["latitude"]),
        xytext=(24, 22), textcoords="offset points",
        color=_INK, fontsize=10.5,
        arrowprops=dict(arrowstyle="-", color=_MUTED, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.35", fc=_PANEL,
                  ec="#2a3766", alpha=0.92))

    cbar = fig.colorbar(sc, ax=ax, shrink=0.55, pad=0.01,
                        ticks=[0, 25, 50, 75, 100])
    cbar.set_label("Access-burden score  →  worse access", color=_MUTED,
                   fontsize=11)
    cbar.ax.tick_params(colors=_MUTED)
    cbar.outline.set_visible(False)

    fig.text(0.045, 0.028,
             "Sources: CDC PLACES county measures + HRSA primary-care "
             "shortage-area designations · accesskit · "
             "score = equal-weighted national percentiles "
             "(uninsured, transport barriers, food insecurity, "
             "fair/poor health, HPSA per 100k)",
             color=_MUTED, fontsize=9, ha="left")
    fig.savefig(path, facecolor=_BG, bbox_inches="tight")
    plt.close(fig)
    return Path(path)


def plot_state_tile_cartogram(states: pd.DataFrame, path: str | Path,
                              value_col: str = "burden_pop_weighted") -> Path:
    """Equal-area state tile cartogram, dark canvas, labeled tiles."""
    vals = states.set_index("state")[value_col]
    vmin, vmax = float(vals.min()), float(vals.max())
    norm = plt.Normalize(vmin, vmax)

    fig = plt.figure(figsize=(12.5, 7.6), dpi=200)
    fig.patch.set_facecolor(_BG)
    fig.text(0.04, 0.94, "Access burden by state",
             color=_INK, fontsize=23, fontweight="bold")
    fig.text(0.04, 0.895,
             "One tile per state (equal area) · population-weighted "
             "county burden score · darker red = worse access",
             color=_MUTED, fontsize=12)
    ax = _dark_ax(fig, [0.02, 0.06, 0.96, 0.80])
    for state, (col, row) in STATE_TILES.items():
        if state not in vals.index:
            continue
        v = float(vals[state])
        color = ACCESSKIT_CMAP(norm(v))
        tile = FancyBboxPatch((col + 0.04, -row - 0.96), 0.92, 0.92,
                              boxstyle="round,pad=0.02,rounding_size=0.12",
                              fc=color, ec=_BG, lw=1.5)
        ax.add_patch(tile)
        lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
        ink = "#0b1020" if lum > 0.55 else "#ffffff"
        ax.text(col + 0.5, -row - 0.42, state, ha="center", va="center",
                color=ink, fontsize=11, fontweight="bold")
        ax.text(col + 0.5, -row - 0.68, f"{v:.0f}", ha="center",
                va="center", color=ink, fontsize=9.5)
    ax.set_xlim(-0.3, 12.3)
    ax.set_ylim(-7.3, 0.3)
    ax.set_aspect("equal")
    sm = plt.cm.ScalarMappable(cmap=ACCESSKIT_CMAP, norm=norm)
    cbar = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.01)
    cbar.set_label("Population-weighted burden score", color=_MUTED)
    cbar.ax.tick_params(colors=_MUTED)
    cbar.outline.set_visible(False)
    fig.text(0.04, 0.025,
             "Sources: CDC PLACES + HRSA HPSA · accesskit",
             color=_MUTED, fontsize=9)
    fig.savefig(path, facecolor=_BG, bbox_inches="tight")
    plt.close(fig)
    return Path(path)


_MEASURES = [
    ("access2_pct", "Uninsured adults 18–64 (%)"),
    ("lacktrpt_pct", "Transportation barriers (%)"),
    ("foodinsecu_pct", "Food insecurity (%)"),
    ("ghlth_pct", "Fair / poor health (%)"),
]


def plot_measure_small_multiples(counties: pd.DataFrame,
                                 path: str | Path) -> Path:
    """Four access measures as small dark centroid maps (CONUS)."""
    df = counties.dropna(subset=["latitude", "longitude"]).copy()
    conus = df[(df["longitude"].between(-126, -65))
               & (df["latitude"].between(23, 50.5))]
    fig = plt.figure(figsize=(14, 8.4), dpi=200)
    fig.patch.set_facecolor(_BG)
    fig.text(0.04, 0.95, "What drives the burden score",
             color=_INK, fontsize=23, fontweight="bold")
    fig.text(0.04, 0.912,
             "County-level components, each on its own scale · "
             "dot size = population",
             color=_MUTED, fontsize=12)
    rects = [[0.02, 0.50, 0.47, 0.38], [0.51, 0.50, 0.47, 0.38],
             [0.02, 0.06, 0.47, 0.38], [0.51, 0.06, 0.47, 0.38]]
    for (col, label), rect in zip(_MEASURES, rects):
        ax = _dark_ax(fig, rect)
        vmin, vmax = (float(conus[col].quantile(0.02)),
                      float(conus[col].quantile(0.98)))
        sc = _scatter_counties(ax, conus.dropna(subset=[col]), col,
                               vmin, vmax, size_scale=0.75)
        ax.set_xlim(-126, -65)
        ax.set_ylim(23, 50.5)
        ax.set_aspect(1.25)
        ax.set_title(label, color=_INK, fontsize=13, loc="left",
                     fontweight="bold")
        cbar = fig.colorbar(sc, ax=ax, shrink=0.75, pad=0.01)
        cbar.ax.tick_params(colors=_MUTED, labelsize=9)
        cbar.outline.set_visible(False)
    fig.savefig(path, facecolor=_BG, bbox_inches="tight")
    plt.close(fig)
    return Path(path)


def write_plotly_choropleth(counties: pd.DataFrame, path: str | Path,
                            value_col: str = "access_burden_score") -> Path:
    """Interactive county choropleth HTML (requires plotly extra).

    Uses plotly's built-in USA county geometry keyed by 5-digit FIPS;
    no geojson download or bundling needed.
    """
    import plotly.express as px

    df = counties.copy()
    df["county_fips"] = df["county_fips"].astype(str).str.zfill(5)
    df["label"] = df["county"] + " County, " + df["state"]
    # County geometry is fetched by the viewer's browser from
    # plotly's public datasets repo (nothing bundled in the package).
    fig = px.choropleth(
        df, locations="county_fips",
        geojson=("https://raw.githubusercontent.com/plotly/datasets/"
                 "master/geojson-counties-fips.json"),
        color=value_col, scope="usa", hover_name="label",
        hover_data={value_col: ":.1f", "access2_pct": ":.1f",
                    "lacktrpt_pct": ":.1f", "county_fips": False},
        color_continuous_scale=[
            [0.0, "#1b2a6b"], [0.25, "#0d9488"], [0.5, "#eab308"],
            [0.75, "#f97316"], [1.0, "#7f1d1d"]],
        range_color=(0, 100),
        labels={value_col: "Access-burden score"},
        title="Healthcare access burden by U.S. county — accesskit",
    )
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=_BG, plot_bgcolor=_BG,
        geo=dict(bgcolor=_BG, lakecolor=_BG),
        title_font_size=20, margin=dict(l=10, r=10, t=60, b=10),
        annotations=[dict(
            text="Sources: CDC PLACES + HRSA HPSA · score = national "
                 "percentile composite (see docs/methods.md)",
            x=0.01, y=-0.04, xref="paper", yref="paper",
            showarrow=False, font=dict(size=11, color=_MUTED))],
    )
    fig.write_html(str(path), include_plotlyjs="cdn")
    return Path(path)
