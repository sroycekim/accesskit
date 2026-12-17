# accesskit

<!-- Badges
[![PyPI](https://img.shields.io/pypi/v/accesskit-health.svg)](https://pypi.org/project/accesskit-health/)
[![Python](https://img.shields.io/pypi/pyversions/accesskit-health.svg)](https://pypi.org/project/accesskit-health/)
**Live web app:** https://accesskit.streamlit.app/

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/sroycekim/accesskit/blob/main/LICENSE)
-->

**Open-source healthcare-access analytics — rank every U.S. county in
CDC PLACES by access burden, or zoom into any state, from public data
to a charted, mapped report in one command. No API key, no data
preparation.**

Millions of people — especially in rural and underserved communities —
live far from primary care, face long travel times, and miss preventive
care that would catch disease early. The analytics to find those gaps
are standard in public health but usually locked inside proprietary
pipelines or one-off spreadsheets. accesskit makes them open,
reproducible, and usable by anyone.

![National access-burden map](https://raw.githubusercontent.com/sroycekim/accesskit/main/assets/national_access_map.png)

*Real output: `accesskit national` — 2,956 counties in CDC PLACES
joined with HRSA shortage-area designations, ranked nationally with
dark-mode maps, a state tile cartogram, and an interactive
choropleth.*

![State tile cartogram](https://raw.githubusercontent.com/sroycekim/accesskit/main/assets/state_tile_cartogram.png)

## Who is this for?

- **Public health departments** prioritizing outreach, mobile clinics,
  or shortage-area applications across counties
- **Researchers** studying access, equity, and preventive-care gaps
  who want a reproducible baseline pipeline
- **Students and instructors** learning health-services analytics on
  synthetic data with known ground truth, then real public data
- **Nonprofits and community organizations** building the evidence
  case for where need is greatest
- **Data scientists** who need calibrated, fairness-checked
  missed-care risk models instead of a bare AUC

## Quickstart (under 5 minutes)

### Real county data — zero preparation

```bash
pip install accesskit-health
accesskit national              # every county in CDC PLACES, ranked + mapped
accesskit county --state CA     # or any single state: TX, NY, WA, ...
accesskit county --state all    # same as `accesskit national`
```

Downloads CDC PLACES county health measures and HRSA primary-care
shortage-area designations, joins them, and writes a report with
maps, charts, ranked county/state tables, and CSVs. The national run
covers 2,956 counties in 48 states + DC (Kentucky and Pennsylvania
are absent from the CDC PLACES 2025 release) and takes seconds once
downloads are cached in `~/.cache/accesskit`. No API key. Raw
tables too:

```bash
accesskit fetch places --state all  # CDC PLACES, all counties
accesskit fetch hrsa --state all    # HRSA shortage areas, all counties
accesskit fetch panel               # CDC PLACES 2020-2025 longitudinal panel
accesskit fetch hrsa-multi          # HRSA PC + MH + DH + MUA/P multi-discipline
accesskit fetch chrr                # County Health Rankings 2024-2025 matrix
accesskit fetch all                 # All five federal datasets in one command
accesskit fetch acs --state CA      # Census ACS (free API key required)
```

### Synthetic demo — learn safely

```bash
accesskit demo                  # full report on synthetic data
```

![Care gaps by subgroup](https://raw.githubusercontent.com/sroycekim/accesskit/main/assets/care_gaps.png)

### Your own data

```bash
accesskit analyze --residents-csv residents.csv --areas-csv areas.csv
```

Only a few columns are required — see
[docs/data-schema.md](https://github.com/sroycekim/accesskit/blob/main/docs/data-schema.md).

### Web observatory (no coding)

```bash
pip install "accesskit-health[all]"
python -m accesskit.server --host 127.0.0.1 --port 8509
```

Opens the standalone seven-workspace Bento web observatory (Explorer,
1/2/5/10-year Forecasting & XAI, Uncertainty Audit, Spatial 2SFCA,
Robust Allocation, CSV & Risk Lab, and Data Ledger & Methods). For a
Streamlit runtime, `streamlit run app.py` is also included. Everything
runs locally; zero user data are uploaded.

### Python API

```python
from accesskit import county_access_table, national_access_table, state_summary

us = national_access_table()          # 2,956 counties, national ranks
print(us[["national_rank", "county", "state", "access_burden_score"]].head())
print(state_summary(us).head())       # population-weighted state rollup
ca = county_access_table("CA")        # single state, within-state ranks
```

```python
from accesskit import (CommunityConfig, generate_community,
                       shortage_score, care_gap_rates,
                       build_feature_matrix, train_baseline)

community = generate_community(CommunityConfig(n_residents=8000, seed=42))
print(shortage_score(community["areas"], community["residents"]).head())
print(care_gap_rates(community["residents"], by="insurance"))

X, y = build_feature_matrix(community)       # label: missed preventive care
result = train_baseline(X, y, model_type="gradient_boosting")
print(result["metrics"])                      # ROC-AUC, Brier, precision@decile...
```

## Use cases

| Question | accesskit answer |
|---|---|
| Which counties in our state face the worst access burden? | `accesskit county --state XX` ranked table + charts |
| How does every U.S. county rank, and where are the national hotspots? | `accesskit national` — hero map, tile cartogram, interactive choropleth, state rollup |
| Where are the federally designated shortage areas? | HRSA HPSA counts/scores joined to every county |
| How large are preventive-care gaps by insurance or sex? | Care-gap rates with group sizes and travel medians |
| Who is most likely to miss preventive care, for outreach? | Calibrated risk model, precision@top-decile, subgroup checks |
| I have resident-level data but no pipeline | `accesskit analyze` on two CSVs |
| I need teaching data with realistic access gradients | Seeded synthetic community generator |

Compared with ad-hoc spreadsheets, accesskit is reproducible
(seeded, versioned, tested), transparent (every score formula is
documented in [docs/methods.md](https://github.com/sroycekim/accesskit/blob/main/docs/methods.md)), and
fairness-aware by default (calibration and subgroup performance in
every report). Compared with proprietary platforms, it is free, MIT
licensed, and runs entirely on your machine.

## What's inside

| Module | What it does |
|---|---|
| `accesskit.public_data` | One-click loaders for CDC PLACES (single-wave & 6-wave longitudinal panel), HRSA PC/MH/DH HPSA + MUA/P, CHR&R 2024–2025, and Census ACS (`fetch_all_public_data`) |
| `accesskit.synthetic` | Seeded synthetic community generator: areas, providers, residents with access barriers and preventive-care uptake |
| `accesskit.metrics` | Provider ratios, travel-time burden, transparent shortage-area scoring, care-gap rates, feature matrix |
| `accesskit.models` | Logistic-regression and gradient-boosting baselines, ROC-AUC / average precision / Brier / precision@top-decile, calibration tables |
| `accesskit.fairness` | Subgroup prevalence, discrimination, calibration gap, Brier, ECE, missing-group and small-sample flags |
| `accesskit.uncertainty` | DerSimonian-Laird Empirical Bayes shrinkage and Monte Carlo CI / weight / leave-one-out rank-stability analysis |
| `accesskit.validation` | Independent external outcome capture, Benjamini-Hochberg FDR, LOSO and spatial-block cross-validation |
| `accesskit.spatial` | Geodesic/travel-time 2SFCA & E2SFCA spatial accessibility and administrative border-effect diagnostics |
| `accesskit.allocation` | Exact & uncertainty-penalized MILP resource-allocation scenarios with subgroup equity constraints |
| `accesskit.forecast` | 1/2/5/10-year damped Empirical-Bayes trajectory forecasting, backtesting, exact additive driver attribution, hold-out outcome XAI, and readiness-checked action playbooks |
| `accesskit.server` | Standalone Starlette + Plotly.js multi-workspace web observatory with A4 editorial print reports (`python -m accesskit.server`) |
| `accesskit.viz` | Report charts: travel burden, shortage by area, care gaps, calibration, county rankings |
| `accesskit.maps` | Dark-mode national hero map, state tile cartogram, measure small multiples, interactive plotly choropleth (`[maps]` extra) |
| `accesskit.io` | Validated loading of your own residents/areas/providers CSVs |
| `accesskit.cli` | `demo` / `analyze` / `fetch` / `county` / `national` one-command reports |
| `app.py` | Seven-tab Streamlit workbench for `[all]` deployments |

## Documentation

- [Usage guide](https://github.com/sroycekim/accesskit/blob/main/docs/usage.md) — every command and entry point
- [Data schema](https://github.com/sroycekim/accesskit/blob/main/docs/data-schema.md) — CSV columns and public tables
- [Methods note](https://github.com/sroycekim/accesskit/blob/main/docs/methods.md) — score formulas, limitations,
  responsible use
- [FAQ](https://github.com/sroycekim/accesskit/blob/main/docs/faq.md) — API keys, privacy, caching, citation

## Design principles

- **Public benefit first.** Access analytics should not require a
  proprietary platform. Score weights are explicit and adaptable,
  never a black box.
- **Real data, zero prep.** Public datasets load in one command;
  synthetic data and a bundled public sample cover offline use.
- **Calibration and fairness are not optional.** Every report includes
  calibration by risk decile and subgroup performance, because outreach
  decisions affect real communities.
- **Local and private.** Downloads are public data, cached locally.
  Your data never leave your machine. Nothing phones home.

## Caveats

accesskit is a research and education toolkit, not a medical device.
CDC PLACES values are modeled estimates with uncertainty; HRSA
designations reflect federal criteria and application history;
synthetic-data performance does not transfer automatically to any real
population. Validate locally, review subgroup results, and involve
community, clinical, and privacy governance before operational use.
See [docs/methods.md](https://github.com/sroycekim/accesskit/blob/main/docs/methods.md).

## Contributing

See [CONTRIBUTING.md](https://github.com/sroycekim/accesskit/blob/main/CONTRIBUTING.md). Issues and pull requests welcome.

## Citation

If you use accesskit in your work, please cite it — see
[CITATION.cff](https://github.com/sroycekim/accesskit/blob/main/CITATION.cff):

> Kim, D. H. (2026). *accesskit: Open-source healthcare-access
> analytics toolkit* (Version 0.4.3) [Software]. MIT License.
> ORCID: 0009-0009-2727-6545.

## License

MIT — see [LICENSE](https://github.com/sroycekim/accesskit/blob/main/LICENSE). Public data remain under their
providers' terms (CDC PLACES, HRSA, U.S. Census Bureau).
