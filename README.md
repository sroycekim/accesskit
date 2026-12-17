# accesskit-health

[![PyPI](https://img.shields.io/pypi/v/accesskit-health.svg)](https://pypi.org/project/accesskit-health/)
[![Python](https://img.shields.io/pypi/pyversions/accesskit-health.svg)](https://pypi.org/project/accesskit-health/)
[![CI](https://github.com/sroycekim/accesskit/actions/workflows/ci.yml/badge.svg)](https://github.com/sroycekim/accesskit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/sroycekim/accesskit/blob/main/LICENSE)

**Open-source, local-first U.S. healthcare access observatory, uncertainty-aware screening benchmark, 1–10 year trajectory forecaster, and equity-constrained allocation toolkit.**

Automatically fuses **five keyless U.S. federal datasets** — CDC PLACES 2025 (with 95% confidence bounds), CDC PLACES 2020–2025 6-wave longitudinal panel, HRSA Tri-Discipline HPSAs (Primary Care, Mental Health, Dental) & MUA/P, and County Health Rankings & Roadmaps 2024–2025 — across **2,956+ U.S. counties**, or scores your own resident and clinic CSVs **100% locally** with zero external data transmission.

---

## Interactive Web Observatory Showcase (`v0.5.3`)

### 1. National & Single-State Explorer (`Explorer`)
Interactive U.S. and tight Mercator single-state choropleth maps (pan, scroll/button zoom, click-to-inspect with crisp selected-county polygon highlight, target ring, label, and zoom-preserving county switching), population-weighted state burden treemap or within-state score histogram, 360° percentile radar, CDC PLACES 95% CI error-bar comparisons, and a live `Strict v0.4` vs. `Legacy v0.3` deterministic audit.

![accesskit-health Explorer Observatory](https://raw.githubusercontent.com/sroycekim/accesskit/main/assets/observatory_explorer.png)

### 2. 1–10 Year Forecasting, Counterfactual Policy Levers & Clinical XAI
Damped Empirical-Bayes trajectory projections anchored seamlessly to current scores, counterfactual policy lever simulation (`Policy Δ`), exact additive driver decomposition waterfalls (`residual < 10⁻⁹`), hold-out `HistGradientBoostingRegressor` clinical outcome XAI (Medicare preventable hospital stays, life expectancy, premature death), and readiness-checked action playbooks.

![1–10 Year Forecasting and Explainable Driver Attribution](https://raw.githubusercontent.com/sroycekim/accesskit/main/assets/observatory_forecast_xai.png)

### 3. Publication-Grade A4 Editorial Print Reports (`Print A4`)
One-click **Monochrome B&W** (grayscale + dash-encoded series for laser printers) and **Editorial Color** A4 reports for any workspace or combined **Executive Dossier**, exportable cleanly via browser Print / Save PDF.

![A4 Monochrome Editorial Dossier Print Preview](https://raw.githubusercontent.com/sroycekim/accesskit/main/assets/observatory_a4_report.png)

---

## Installation & Local Launch Options

Everything runs locally on your own machine (`http://127.0.0.1:8509`) with zero API keys required for federal data:

| Install Option | Command | What You Get |
|---|---|---|
| **Zero-install 1-line launch (`uvx`)** | `uvx --from "accesskit-health[web]" accesskit-health web` | Launches the 7-workspace web observatory and opens your browser automatically with no permanent install |
| **Standard Local Web App (Recommended)** | `pip install "accesskit-health[web]"` then `accesskit-health web` | Lightweight Starlette + Plotly.js web observatory (`--no-browser` and `--port` supported) |
| **Core Python Library & CLI Only** | `pip install accesskit-health` | Importable Python toolkit (`import accesskit_health`) + `accesskit-health` CLI without web server extras |
| **Full Suite (incl. Streamlit)** | `pip install "accesskit-health[all]"` | Everything above plus Streamlit (`streamlit run app.py`) and Matplotlib/Plotly exports |
| **Docker Container** | `docker build -t accesskit-health . && docker run -p 8509:8509 accesskit-health` | Reproducible containerized web observatory on port `8509` |
| **Latest GitHub `main`** | `pip install "accesskit-health[web] @ git+https://github.com/sroycekim/accesskit.git"` | Unreleased development snapshot directly from GitHub |

> [!IMPORTANT]
> **Local-First Privacy Policy (Public vs. Sensitive Clinical CSVs)**
>
> - **Public / Synthetic Data:** Exploring U.S. federal datasets (CDC PLACES, HRSA HPSA/MUA, CHR&R) or synthetic cohorts works safely in both local and hosted setups.
> - **Sensitive Medical / Patient CSVs (PHI / PII / HIPAA):** **Never upload confidential, patient-level, or identifiable healthcare records to any public or third-party cloud server.** Always run `accesskit-health web` (at `127.0.0.1`) or the offline CLI (`accesskit-health analyze`) **strictly locally on your own computer**, where uploaded CSVs run inside an ephemeral temporary directory deleted immediately after scoring and never leave your device.

---

## Seven Integrated Workspaces

1. **Explorer** — Multi-agency U.S. & state choropleths (`+`/`−`/`Reset View`), nationwide county autocomplete search, cascading `State + County` picker, `Strict v0.4` vs. `Legacy v0.3` audit, and 360° county profiles.
2. **Forecast & XAI** — 1 / 2 / 5 / 10-year damped Empirical-Bayes projections with 2023 walk-forward backtests, interactive policy levers, exact additive waterfalls, hold-out clinical outcome XAI, and broadband/rural readiness-checked playbooks.
3. **Uncertainty Audit** — DerSimonian-Laird Empirical Bayes shrinkage and 500-draw Monte Carlo rank stability (`Rank IQR`, Top-K selection frequency, `MCSE`, Empirical Copula, Dirichlet, and Leave-One-Out sensitivity).
4. **Spatial 2SFCA** — Geodesic 2SFCA & E2SFCA primary-care accessibility with Gaussian/stepped-zone distance decay and cross-border state-line truncation diagnostics.
5. **Budget Allocation** — Benchmarks Greedy, Cost-Benefit, Exact MILP, and Uncertainty-Penalized Robust MILP (`scipy.optimize.milp`) under explicit rural/small-county equity floors.
6. **CSV & Risk Lab** — Calibrated missed preventive-care modeling (`LogisticRegression` / `HistGradientBoosting`, Platt/Isotonic calibration, `ROC-AUC`, `Brier`, `ECE`) and subgroup fairness tables.
7. **Guide & Glossary** — Searchable 20-term methodological glossary, hover-hint toggle, federal data fusion ledger, official documentation links, and authorship details.

---

## Quickstart: CLI & Python API (`import accesskit_health`)

*(Renamed from `import accesskit` to `import accesskit_health` in `v0.5.0+` to guarantee zero top-level namespace collision with the unrelated Rust UI accessibility project `AccessKit`.)*

### Command-Line Workflows

```bash
accesskit-health web                      # launch 7-tab local browser observatory
accesskit-health national                 # rank & map all 2,956 U.S. counties
accesskit-health county --state MA        # single-state report & tables
accesskit-health fetch all                # download & cache all 5 federal datasets
accesskit-health demo                     # seeded 8,000-resident synthetic pipeline
accesskit-health analyze --residents-csv residents.csv --areas-csv areas.csv
```

![National access-burden map](https://raw.githubusercontent.com/sroycekim/accesskit/main/assets/national_access_map.png)

### Python API

```python
from accesskit_health import (
    fetch_all_public_data,
    national_access_table,
    county_access_table,
    state_summary,
    project_county_trajectories,
    explain_county_drivers,
)

bundle = fetch_all_public_data()          # CDC PLACES, panel, HRSA PC/MH/DH+MUA, CHR&R
us = national_access_table()              # deterministic Strict v0.4 ranking (2,956 counties)
print(state_summary(us).head())           # NaN-safe population-weighted state summary

fc = project_county_trajectories(us, history_panel=bundle["places_panel"])
drivers = explain_county_drivers(us, "01051")  # exact additive decomposition (residual < 1e-9)
```

```python
from accesskit_health import (
    CommunityConfig,
    generate_community,
    shortage_score,
    care_gap_rates,
    build_feature_matrix,
    train_baseline,
)

community = generate_community(CommunityConfig(n_residents=8000, seed=42))
X, y = build_feature_matrix(community)
result = train_baseline(X, y, model_type="gradient_boosting")
print(result["metrics"])
```

---

## Modules Inside

| Module | Role |
|---|---|
| `accesskit_health.public_data` | Automated keyless loaders (`fetch_places`, `fetch_places_panel`, `fetch_hrsa_hpsa`, `fetch_hrsa_multidiscipline`, `fetch_chrr`, `fetch_all_public_data`), deterministic `strict` vs. `legacy` county ranking, `select_top_k`, and `state_summary` |
| `accesskit_health.forecast` | 1/2/5/10-year damped Empirical-Bayes trajectory forecasting, walk-forward backtests, exact additive driver attribution, hold-out clinical outcome XAI, and readiness-checked action playbooks |
| `accesskit_health.uncertainty` | DerSimonian-Laird Empirical Bayes shrinkage and Monte Carlo CI / Empirical Copula / weight / leave-one-out rank-stability audits |
| `accesskit_health.validation` | External Medicare claims capture enrichment, Benjamini-Hochberg FDR control, LOSO and spatial-block cross-validation |
| `accesskit_health.spatial` | Geodesic/travel-time 2SFCA & E2SFCA spatial accessibility and administrative border-truncation diagnostics |
| `accesskit_health.allocation` | Exact & uncertainty-penalized MILP resource allocation under subgroup equity floors |
| `accesskit_health.server` | Standalone Starlette + Uvicorn + Plotly.js web observatory backend (`accesskit-health web`) and A4 print report builder |
| `accesskit_health.models` & `fairness` | Calibrated missed-care modeling, ECE, calibration slope/intercept, and subgroup equity tables |
| `accesskit_health.metrics`, `io`, `synthetic`, `viz`, `maps`, `cli` | Shortage scoring, validated local CSV loading, seeded synthetic cohorts, Matplotlib/Plotly visuals, and CLI entry points |

---

## Documentation

- [Usage & Install Guide](https://github.com/sroycekim/accesskit/blob/main/docs/usage.md) — CLI commands, launch options, and Python API
- [CSV Data Schema](https://github.com/sroycekim/accesskit/blob/main/docs/data-schema.md) — custom CSV columns and public data fields
- [Methods Note](https://github.com/sroycekim/accesskit/blob/main/docs/methods.md) — scoring formulas, Empirical Bayes, 2SFCA, MILP, and limitations
- [FAQ](https://github.com/sroycekim/accesskit/blob/main/docs/faq.md) — API keys, local privacy, caching, and namespace details

## Responsible Use

`accesskit-health` is an exploratory research, screening-audit, and decision-support platform — not a clinical medical device or an official federal HRSA designation. CDC PLACES values are modeled BRFSS estimates with uncertainty, HRSA HPSA designations reflect federal criteria and application history, and counterfactual/XAI modules represent screening sensitivity and predictive associations rather than causal claims.

## Citation

If you use `accesskit-health` in research or public-health operations, please cite [CITATION.cff](https://github.com/sroycekim/accesskit/blob/main/CITATION.cff):

> Kim, D. H. (2026). *accesskit-health: Open-source healthcare-access analytics toolkit* (Version 0.5.3) [Software]. MIT License. ORCID: [0009-0009-2727-6545](https://orcid.org/0009-0009-2727-6545).

## License

MIT — see [LICENSE](https://github.com/sroycekim/accesskit/blob/main/LICENSE). Integrated public datasets remain under their respective federal/institutional open data terms (CDC PLACES, HRSA, U.S. Census Bureau, County Health Rankings & Roadmaps).
