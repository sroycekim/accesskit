"""Command-line interface: ``accesskit demo`` and ``accesskit analyze``."""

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
    lines.append("_Generated locally by accesskit. Synthetic/demo data are "
                 "simulated; validate on your own population before operational use._")
    (out_dir / "report.md").write_text("\n".join(lines))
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

    args = parser.parse_args(argv)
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
