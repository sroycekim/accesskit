"""Matplotlib charts for accesskit reports.

Four standard figures, each saved as PNG and embeddable in the
Markdown report: travel-time distribution, shortage score by area,
care-gap rate by subgroup, and model calibration. A county-level
variant supports the real public-data report.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})

_BLUE, _TEAL, _AMBER, _RED = "#2563eb", "#0d9488", "#d97706", "#dc2626"
_BAND_COLORS = {"adequate": _TEAL, "watch": "#65a30d",
                "shortage": _AMBER, "severe shortage": _RED}


def _save(fig, path: Path) -> Path:
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_travel_distribution(residents: pd.DataFrame, path: str | Path) -> Path:
    """Histogram of travel minutes to nearest provider, with 30-min line."""
    t = residents["travel_minutes"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(t, bins=30, color=_BLUE, alpha=0.85)
    ax.axvline(30, color=_RED, linestyle="--", label="30-minute threshold")
    ax.axvline(t.median(), color=_TEAL, linestyle="-",
               label=f"median ({t.median():.0f} min)")
    ax.set_xlabel("Travel time to nearest provider (minutes)")
    ax.set_ylabel("Residents")
    ax.set_title("Travel-time burden")
    ax.legend(frameon=False)
    return _save(fig, Path(path))


def plot_shortage_by_area(shortage: pd.DataFrame, path: str | Path,
                          top_n: int = 20) -> Path:
    """Horizontal bars: highest-shortage areas, colored by band."""
    df = shortage.head(top_n).iloc[::-1]
    colors = [_BAND_COLORS.get(str(b), _BLUE) for b in df["shortage_band"]]
    fig, ax = plt.subplots(figsize=(7, max(4, 0.32 * len(df))))
    ax.barh(df["area_id"].astype(str), df["shortage_score"], color=colors)
    ax.set_xlabel("Shortage score (0-100, higher = worse access)")
    ax.set_ylabel("Area")
    ax.set_title(f"Highest-shortage areas (top {len(df)})")
    for band, color in _BAND_COLORS.items():
        ax.barh([], [], color=color, label=band)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    return _save(fig, Path(path))


def plot_care_gaps(gaps: dict[str, pd.DataFrame], path: str | Path) -> Path:
    """Care-gap rate by subgroup (one panel per grouping)."""
    fig, axes = plt.subplots(1, len(gaps), figsize=(3.6 * len(gaps), 4),
                             squeeze=False)
    for ax, (name, table) in zip(axes[0], gaps.items()):
        rates = (table["care_gap_rate"] * 100).sort_values()
        ax.barh(rates.index.astype(str), rates, color=_AMBER)
        ax.set_xlabel("Care-gap rate (%)")
        ax.set_title(f"by {name}")
        for i, v in enumerate(rates):
            ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9)
        ax.set_xlim(0, max(rates.max() * 1.18, 10))
    fig.suptitle("Preventive-care gaps by subgroup")
    return _save(fig, Path(path))


def plot_calibration(calibration: pd.DataFrame, path: str | Path) -> Path:
    """Observed vs. predicted event rate by risk decile."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    lim = max(calibration["mean_predicted"].max(),
              calibration["observed_rate"].max()) * 1.1
    ax.plot([0, lim], [0, lim], color="gray", linestyle="--",
            label="perfect calibration")
    ax.plot(calibration["mean_predicted"], calibration["observed_rate"],
            marker="o", color=_BLUE, label="model (by risk decile)")
    ax.set_xlabel("Mean predicted risk")
    ax.set_ylabel("Observed missed-care rate")
    ax.set_title("Calibration")
    ax.legend(frameon=False)
    return _save(fig, Path(path))


def plot_county_access(counties: pd.DataFrame, path: str | Path,
                       value_col: str = "access_burden_score",
                       label_col: str = "county",
                       top_n: int = 20) -> Path:
    """Horizontal bars: counties with the highest access-burden score."""
    df = counties.nlargest(top_n, value_col).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, max(4, 0.34 * len(df))))
    ax.barh(df[label_col].astype(str), df[value_col], color=_RED, alpha=0.85)
    ax.set_xlabel("Access burden score (0-100, higher = worse access)")
    ax.set_title(f"Counties with highest access burden (top {len(df)})")
    return _save(fig, Path(path))


def plot_measure_by_county(counties: pd.DataFrame, measure_col: str,
                           title: str, path: str | Path,
                           top_n: int = 20) -> Path:
    """Horizontal bars for one public-health measure across counties."""
    df = counties.nlargest(top_n, measure_col).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, max(4, 0.34 * len(df))))
    ax.barh(df["county"].astype(str), df[measure_col], color=_BLUE, alpha=0.85)
    ax.set_xlabel(title)
    ax.set_title(f"{title} — highest counties")
    return _save(fig, Path(path))


def make_report_charts(residents: pd.DataFrame, shortage: pd.DataFrame,
                       gaps: dict[str, pd.DataFrame],
                       calibration: pd.DataFrame,
                       out_dir: str | Path) -> dict[str, Path]:
    """Generate all four standard report charts into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    return {
        "travel_distribution": plot_travel_distribution(
            residents, out / "travel_distribution.png"),
        "shortage_by_area": plot_shortage_by_area(
            shortage, out / "shortage_by_area.png"),
        "care_gaps": plot_care_gaps(gaps, out / "care_gaps.png"),
        "calibration": plot_calibration(calibration, out / "calibration.png"),
    }
