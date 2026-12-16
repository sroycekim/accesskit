"""Command-line interface.

``accesskit demo`` / ``accesskit analyze`` — synthetic or your CSVs.
``accesskit fetch places|hrsa|acs --state CA`` — real public data.
``accesskit county --state CA`` — end-to-end real county report
(CDC PLACES + HRSA HPSA, no API key, no data preparation).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .fairness import subgroup_metrics
from .io import load_community_csv
from .metrics import (build_feature_matrix, care_gap_rates, provider_ratios,
                      shortage_score, travel_burden)
from .models import calibration_table, train_baseline
from .synthetic import CommunityConfig, generate_community


def _run_report(community: dict, out_dir: Path, label: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    residents, areas, providers = (community["residents"], community["areas"],
                                   community["providers"])
    ratios = provider_ratios(areas, providers if len(providers) else None)
    shortage = shortage_score(areas, residents)
    burden = travel_burden(residents)
    gaps = {by: care_gap_rates(residents, by) for by in ("insurance", "sex")}

    X, y = build_feature_matrix(community)
    results = {name: train_baseline(X, y, model_type=name)
               for name in ("logistic", "gradient_boosting")}
    best = results["gradient_boosting"]
    test_residents = residents.set_index("resident_id").loc[best["X_test"].index]
    fairness = {
        "insurance": subgroup_metrics(test_residents["insurance"],
                                      best["y_test"], best["y_prob"]).round(3),
        "sex": subgroup_metrics(test_residents["sex"],
                                best["y_test"], best["y_prob"]).round(3),
    }
    calibration = calibration_table(best["y_test"], best["y_prob"]).round(3)

    summary = {
        "data": label,
        "n_residents": int(len(residents)),
        "n_areas": int(len(areas)),
        "preventive_care_uptake": round(float(residents["preventive_care_uptake"].mean()), 3),
        "travel_burden": {k: round(v, 3) for k, v in burden.items()},
        "areas_severe_shortage": int((shortage["shortage_band"] == "severe shortage").sum()),
        "models": {k: {m: round(v, 3) for m, v in r["metrics"].items()}
                   for k, r in results.items()},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    shortage.to_csv(out_dir / "shortage_by_area.csv", index=False)
    ratios.to_csv(out_dir / "provider_ratios.csv", index=False)
    calibration.to_csv(out_dir / "calibration.csv", index=False)
    for name, table in {**gaps, **{f"fairness_{k}": v for k, v in fairness.items()}}.items():
        table.to_csv(out_dir / f"{name}.csv")

    lines = [
        "# accesskit report", "",
        f"Data: {label}  ",
        f"Residents: {summary['n_residents']:,} · Areas: {summary['n_areas']}",
        "",
        "## Access summary",
        f"- Preventive-care uptake: {summary['preventive_care_uptake']:.1%}",
        f"- Median travel to nearest provider: {burden['median_minutes']:.0f} min "
        f"(p90 {burden['p90_minutes']:.0f} min; "
        f"{burden['share_over_30min']:.1%} travel over 30 min)",
        f"- Areas in severe shortage: {summary['areas_severe_shortage']} of {len(areas)}",
        "",
        "## Highest-shortage areas",
        shortage.head(10)[["area_id", "population", "providers_per_10k",
                           "shortage_score", "shortage_band"]].to_markdown(index=False),
        "",
        "## Care gaps by subgroup",
    ]
    for name, table in gaps.items():
        lines += [f"### {name}", table.to_markdown(), ""]
    lines.append("## Missed-care risk models (hold-out)")
    for name, metrics in summary["models"].items():
        lines.append(
            f"- {name}: ROC-AUC {metrics['roc_auc']}, avg precision "
            f"{metrics['average_precision']}, Brier {metrics['brier_score']}, "
            f"precision@top-decile {metrics['precision_at_top_decile']}")
    lines += ["", "## Calibration (gradient boosting, by risk decile)",
              calibration.to_markdown(index=False), "",
              "## Subgroup performance (gradient boosting)"]
    for name, table in fairness.items():
        lines += [f"### {name}", table.to_markdown(), ""]
    try:
        from .viz import make_report_charts
        charts = make_report_charts(residents, shortage, gaps, calibration,
                                    out_dir)
        lines += ["", "## Charts", ""]
        for title, fname in [
                ("Travel-time burden", "travel_distribution.png"),
                ("Highest-shortage areas", "shortage_by_area.png"),
                ("Care gaps by subgroup", "care_gaps.png"),
                ("Calibration", "calibration.png")]:
            lines += [f"### {title}", f"![{title}]({fname})", ""]
        summary["charts"] = sorted(p.name for p in charts.values())
    except ImportError:
        lines += ["", "_Charts skipped: install matplotlib "
                      "(`pip install accesskit[viz]`) to include them._"]
    lines.append("_Generated locally by accesskit. Synthetic/demo data are "
                 "simulated; validate on your own population before operational use._")
    (out_dir / "report.md").write_text("\n".join(lines))
    return summary


def _run_county_report(state: str, out_dir: Path) -> dict:
    """Real county report from CDC PLACES + HRSA HPSA (no key needed)."""
    from .public_data import county_access_table

    out_dir.mkdir(parents=True, exist_ok=True)
    df = county_access_table(state)
    df.to_csv(out_dir / f"county_access_{state.lower()}.csv", index=False)
    top = df.head(15)
    summary = {
        "state": state,
        "n_counties": int(len(df)),
        "sources": ["CDC PLACES county data (data.cdc.gov)",
                    "HRSA primary-care HPSA designations (data.hrsa.gov)"],
        "highest_burden_counties": top["county"].head(5).tolist(),
        "median_uninsured_pct": round(float(df["access2_pct"].median()), 1),
        "median_transport_barrier_pct": round(
            float(df["lacktrpt_pct"].median()), 1),
    }
    cols = ["county", "population", "access_burden_score", "access2_pct",
            "lacktrpt_pct", "foodinsecu_pct", "checkup_pct",
            "n_hpsa_designations", "max_hpsa_score"]
    lines = [
        f"# accesskit county access report — {state}", "",
        "Real public data: CDC PLACES (modeled county health measures) "
        "joined with HRSA primary-care Health Professional Shortage Area "
        "designations. No API key, no data preparation.", "",
        f"Counties: {summary['n_counties']} · Median uninsured "
        f"(adults 18-64): {summary['median_uninsured_pct']}% · Median "
        f"transportation barriers: "
        f"{summary['median_transport_barrier_pct']}%", "",
        "## Highest access burden", "",
        "`access_burden_score` is a transparent within-state percentile "
        "composite (uninsured, transportation barriers, food insecurity, "
        "fair/poor health, HPSA designations per 100k). It ranks counties "
        "for further investigation; it is not an official designation. "
        "See docs/methods.md.", "",
        top[cols].to_markdown(index=False), "",
    ]
    try:
        from .viz import plot_county_access, plot_measure_by_county
        plot_county_access(df, out_dir / "county_access_burden.png")
        plot_measure_by_county(df, "access2_pct",
                               "Uninsured adults 18-64 (%)",
                               out_dir / "county_uninsured.png")
        plot_measure_by_county(df, "lacktrpt_pct",
                               "Transportation barriers (%)",
                               out_dir / "county_transport.png")
        lines += ["## Charts", "",
                  "![Access burden](county_access_burden.png)", "",
                  "![Uninsured](county_uninsured.png)", "",
                  "![Transportation barriers](county_transport.png)", ""]
        summary["charts"] = ["county_access_burden.png",
                             "county_uninsured.png", "county_transport.png"]
    except ImportError:
        lines += ["_Charts skipped: install matplotlib "
                  "(`pip install accesskit[viz]`)._", ""]
    lines.append("_Sources: CDC PLACES 2025 release (BRFSS-based modeled "
                 "estimates); HRSA HPSA designations. Modeled estimates "
                 "carry uncertainty — review confidence limits and local "
                 "context before operational decisions._")
    (out_dir / "report.md").write_text("\n".join(lines))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="accesskit",
        description="Healthcare-access analytics: provider ratios, travel burden, "
                    "shortage scoring, care gaps, calibrated risk models — locally.")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="full report on synthetic data, zero setup")
    demo.add_argument("--residents", type=int, default=8000)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--out", default="accesskit-report")

    analyze = sub.add_parser("analyze", help="full report on your own CSVs")
    analyze.add_argument("--residents-csv", required=True)
    analyze.add_argument("--areas-csv", required=True)
    analyze.add_argument("--providers-csv", default=None)
    analyze.add_argument("--out", default="accesskit-report")

    fetch = sub.add_parser(
        "fetch", help="download real public data (CDC PLACES / HRSA / ACS)")
    fetch.add_argument("source", choices=["places", "hrsa", "acs"])
    fetch.add_argument("--state", required=True, help="state abbreviation, e.g. CA")
    fetch.add_argument("--out", default=None, help="output CSV path")

    county = sub.add_parser(
        "county", help="real county access report for a state "
                       "(CDC PLACES + HRSA, no API key)")
    county.add_argument("--state", required=True)
    county.add_argument("--out", default="accesskit-county-report")

    args = parser.parse_args(argv)
    if args.command == "fetch":
        from . import public_data
        fn = {"places": public_data.fetch_places,
              "hrsa": public_data.fetch_hrsa_hpsa,
              "acs": public_data.fetch_acs}[args.source]
        try:
            df = fn(args.state)
        except RuntimeError as exc:
            parser.exit(2, f"error: {exc}\n")
        out = Path(args.out or f"{args.source}_{args.state.lower()}.csv")
        df.to_csv(out, index=False)
        print(f"{len(df)} rows written to {out}")
        print(df.head(10).to_string(index=False))
        return 0
    if args.command == "county":
        summary = _run_county_report(args.state.upper(), Path(args.out))
        print(json.dumps(summary, indent=2))
        print(f"\nReport written to {args.out}/report.md")
        return 0
    if args.command == "demo":
        community = generate_community(
            CommunityConfig(n_residents=args.residents, seed=args.seed))
        summary = _run_report(community, Path(args.out),
                              "synthetic community (simulated, no real people)")
    else:
        community = load_community_csv(args.residents_csv, args.areas_csv,
                                       args.providers_csv)
        summary = _run_report(community, Path(args.out), "user-supplied CSV data")
    print(json.dumps(summary, indent=2))
    print(f"\nReport written to {args.out}/report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
