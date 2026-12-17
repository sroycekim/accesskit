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


def _run_report(community: dict, out_dir: Path, label: str, *,
                is_synthetic: bool = False) -> dict:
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
        "is_synthetic": is_synthetic,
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
                      "(`pip install accesskit-health[viz]`) to include them._"]
    lines.append("_Generated locally by accesskit. Synthetic/demo data are "
                 "simulated; validate on your own population before operational use._")
    (out_dir / "report.md").write_text("\n".join(lines))
    return summary


def _run_county_report(state: str, out_dir: Path, *,
                       cache_dir: str | Path | None = None,
                       refresh: bool = False) -> dict:
    """Real county report from CDC PLACES + HRSA HPSA (no key needed)."""
    from .public_data import county_access_table

    out_dir.mkdir(parents=True, exist_ok=True)
    df = county_access_table(state, cache_dir=cache_dir, refresh=refresh)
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
                  "(`pip install accesskit-health[viz]`)._", ""]
    lines.append("_Sources: CDC PLACES 2025 release (BRFSS-based modeled "
                 "estimates); HRSA HPSA designations. Modeled estimates "
                 "carry uncertainty — review confidence limits and local "
                 "context before operational decisions._")
    (out_dir / "report.md").write_text("\n".join(lines))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _run_national_report(out_dir: Path, refresh: bool = False, *,
                         cache_dir: str | Path | None = None) -> dict:
    """Full U.S. county report: all CDC PLACES counties (2,956 in 2025), states, maps."""
    import time

    from .public_data import national_access_table, state_summary

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    df = national_access_table(cache_dir=cache_dir, refresh=refresh)
    states = state_summary(df)
    df.to_csv(out_dir / "county_access_national.csv", index=False)
    states.to_csv(out_dir / "state_summary.csv", index=False)
    top = df.head(20)
    bottom = df.tail(10).iloc[::-1]
    score = df["access_burden_score"]
    summary = {
        "scope": "national (all U.S. counties)",
        "n_counties": int(len(df)),
        "n_states": int(df["state"].nunique()),
        "total_population": int(df["population"].fillna(0).sum()),
        "sources": ["CDC PLACES county data (data.cdc.gov)",
                    "HRSA primary-care HPSA designations (data.hrsa.gov)"],
        "burden_score_distribution": {
            q: round(float(score.quantile(p)), 1)
            for q, p in [("p10", .1), ("p25", .25), ("median", .5),
                         ("p75", .75), ("p90", .9), ("p99", .99)]},
        "median_uninsured_pct": round(float(df["access2_pct"].median()), 1),
        "median_transport_barrier_pct": round(
            float(df["lacktrpt_pct"].median()), 1),
        "highest_burden_counties": [
            f"{r.county} County, {r.state}" for r in top.head(5).itertuples()],
        "lowest_burden_counties": [
            f"{r.county} County, {r.state}"
            for r in bottom.head(5).itertuples()],
        "highest_burden_states_pop_weighted":
            states.head(5)["state"].tolist(),
        "lowest_burden_states_pop_weighted":
            states.tail(5)["state"].tolist()[::-1],
    }
    cols = ["national_rank", "county", "state", "population",
            "access_burden_score", "access2_pct", "lacktrpt_pct",
            "foodinsecu_pct", "checkup_pct", "n_hpsa_designations",
            "max_hpsa_score"]
    lines = [
        "# accesskit national access report — all U.S. counties", "",
        "Real public data: CDC PLACES (modeled county health measures) "
        "joined with HRSA primary-care Health Professional Shortage "
        "Area designations. No API key, no data preparation.", "",
        f"Counties: {summary['n_counties']:,} · States/territories: "
        f"{summary['n_states']} · Population covered: "
        f"{summary['total_population']:,} · Median uninsured "
        f"(adults 18-64): {summary['median_uninsured_pct']}% · Median "
        f"transportation barriers: "
        f"{summary['median_transport_barrier_pct']}%", "",
        "`access_burden_score` is a transparent national percentile "
        "composite (uninsured, transportation barriers, food "
        "insecurity, fair/poor health, HPSA designations per 100k). "
        "It ranks counties for further investigation; it is not an "
        "official designation. See docs/methods.md.", "",
        "Coverage note: CDC PLACES 2025 modeled measures cover 2,956 "
        "counties in 48 states + DC (Kentucky and Pennsylvania are "
        "absent from the source release; some measures cover fewer "
        "counties). Counties without a measure are ranked on the "
        "available components.", "",
        "## Highest access burden (national top 20)", "",
        top[cols].to_markdown(index=False), "",
        "## Lowest access burden (national bottom 10)", "",
        bottom[cols].to_markdown(index=False), "",
        "## States ranked by population-weighted burden", "",
        states[["state", "n_counties", "population",
                "burden_pop_weighted", "burden_median_county",
                "uninsured_pct_pop_weighted",
                "counties_in_national_top_decile",
                "highest_burden_county"]].to_markdown(index=False), "",
    ]
    charts = []
    try:
        from .maps import (plot_measure_small_multiples,
                           plot_national_map, plot_state_tile_cartogram)
        plot_national_map(df, out_dir / "national_access_map.png")
        plot_state_tile_cartogram(states,
                                  out_dir / "state_tile_cartogram.png")
        plot_measure_small_multiples(
            df, out_dir / "measure_small_multiples.png")
        charts += ["national_access_map.png", "state_tile_cartogram.png",
                   "measure_small_multiples.png"]
        lines += ["## Maps", "",
                  "![National access map](national_access_map.png)", "",
                  "![State tile cartogram](state_tile_cartogram.png)", "",
                  "![Measure small multiples]"
                  "(measure_small_multiples.png)", ""]
    except ImportError:
        lines += ["_Maps skipped: install matplotlib "
                  "(`pip install accesskit-health[viz]`)._", ""]
    try:
        from .maps import write_plotly_choropleth
        write_plotly_choropleth(df, out_dir / "national_choropleth.html")
        charts.append("national_choropleth.html")
        lines += ["Interactive county choropleth: "
                  "`national_choropleth.html` (open in a browser).", ""]
    except ImportError:
        lines += ["_Interactive choropleth skipped: install plotly "
                  "(`pip install accesskit-health[maps]`) for "
                  "`national_choropleth.html`._", ""]
    summary["charts"] = charts
    lines.append("_Sources: CDC PLACES 2025 release (BRFSS-based modeled "
                 "estimates); HRSA HPSA designations. Modeled estimates "
                 "carry uncertainty — review confidence limits and local "
                 "context before operational decisions._")
    (out_dir / "report.md").write_text("\n".join(lines))
    summary["runtime_seconds"] = round(time.time() - t0, 1)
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
        "fetch",
        help="download real public data (PLACES / HRSA / panel / chrr / all)")
    fetch.add_argument(
        "source",
        choices=["places", "hrsa", "acs", "panel", "hrsa-multi", "chrr", "all"])
    fetch.add_argument("--state", default="all",
                       help="state abbreviation (e.g. CA), or 'all' "
                            "(default: all)")
    fetch.add_argument("--out", default=None, help="output CSV path")
    fetch.add_argument("--cache-dir", default=None,
                       help="directory for cached public-data downloads")
    fetch.add_argument("--refresh", action="store_true",
                       help="re-download public data instead of cache")

    county = sub.add_parser(
        "county", help="real county access report for a state, or "
                       "--state all for every U.S. county "
                       "(CDC PLACES + HRSA, no API key)")
    county.add_argument("--state", required=True,
                        help="state abbreviation, or 'all' for national")
    county.add_argument("--out", default=None)
    county.add_argument("--cache-dir", default=None,
                        help="directory for cached public-data downloads")
    county.add_argument("--refresh", action="store_true",
                        help="re-download public data instead of cache")

    national = sub.add_parser(
        "national", help="full U.S. county access report with maps "
                         "(same as county --state all)")
    national.add_argument("--out", default="accesskit-national-report")
    national.add_argument("--cache-dir", default=None,
                          help="directory for cached public-data downloads")
    national.add_argument("--refresh", action="store_true",
                          help="re-download public data instead of cache")

    web = sub.add_parser(
        "web",
        aliases=["serve"],
        help="launch the local web observatory & open browser")
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8509)
    web.add_argument("--no-browser", action="store_true",
                     help="do not automatically open the web browser")
    web.add_argument("--cache-dir", default=None,
                     help="directory for cached public-data downloads")

    args = parser.parse_args(argv)
    if args.command in ("web", "serve"):
        try:
            import starlette  # noqa: F401
            import uvicorn  # noqa: F401
        except ImportError:
            parser.exit(
                2,
                "Web observatory requires optional dependencies. Install with:\n"
                '  pip install "accesskit-health[web]"\n',
            )
        from . import server
        srv_args = ["--host", str(args.host), "--port", str(args.port)]
        if args.cache_dir:
            srv_args.extend(["--cache-dir", str(args.cache_dir)])
        if not args.no_browser:
            srv_args.append("--open")
        server.main(srv_args)
        return 0
    if args.command == "fetch":
        from . import public_data
        if args.source == "all":
            bundle = public_data.fetch_all_public_data(
                cache_dir=args.cache_dir, refresh=args.refresh)
            for name, frame in bundle.items():
                print(f"{name}: {len(frame)} rows")
            return 0
        fn = {
            "places": public_data.fetch_places,
            "hrsa": public_data.fetch_hrsa_hpsa,
            "acs": public_data.fetch_acs,
            "panel": public_data.fetch_places_panel,
            "hrsa-multi": public_data.fetch_hrsa_multidiscipline,
            "chrr": public_data.fetch_chrr,
        }[args.source]
        try:
            if args.source in ("places", "hrsa"):
                df = fn(args.state, cache_dir=args.cache_dir,
                        refresh=args.refresh)
            elif args.source in ("panel", "hrsa-multi", "chrr"):
                df = fn(cache_dir=args.cache_dir, refresh=args.refresh)
            else:
                df = fn(args.state)
        except RuntimeError as exc:
            parser.exit(2, f"error: {exc}\n")
        out = Path(args.out or f"{args.source}_{args.state.lower()}.csv")
        df.to_csv(out, index=False)
        print(f"{len(df)} rows written to {out}")
        print(df.head(10).to_string(index=False))
        return 0
    if args.command == "national" or (
            args.command == "county" and args.state.lower() == "all"):
        out = args.out or "accesskit-national-report"
        summary = _run_national_report(Path(out), refresh=args.refresh,
                                       cache_dir=args.cache_dir)
        print(json.dumps(summary, indent=2))
        print(f"\nReport written to {out}/report.md")
        return 0
    if args.command == "county":
        out = args.out or "accesskit-county-report"
        summary = _run_county_report(args.state.upper(), Path(out),
                                     cache_dir=args.cache_dir,
                                     refresh=args.refresh)
        print(json.dumps(summary, indent=2))
        print(f"\nReport written to {out}/report.md")
        return 0
    if args.command == "demo":
        community = generate_community(
            CommunityConfig(n_residents=args.residents, seed=args.seed))
        summary = _run_report(community, Path(args.out),
                              "synthetic community (simulated, no real people)",
                              is_synthetic=True)
    else:
        community = load_community_csv(args.residents_csv, args.areas_csv,
                                       args.providers_csv)
        summary = _run_report(community, Path(args.out), "user-supplied CSV data",
                              is_synthetic=False)
    print(json.dumps(summary, indent=2))
    print(f"\nReport written to {args.out}/report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
