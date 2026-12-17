# Usage guide

accesskit runs entirely on your machine. Three ways in, from zero
setup to full control.

## 1. Real county data — no data preparation, no API key

```bash
pip install accesskit-health
accesskit national              # all counties in CDC PLACES, ranked + mapped
accesskit county --state CA     # single state
accesskit county --state all    # same as national
```

Downloads CDC PLACES county health measures and HRSA primary-care
shortage-area designations, joins them, and writes a report directory
with `report.md`, maps/charts, `summary.json`, and CSV tables.
`accesskit national` ranks all 2,956 counties in CDC PLACES 2025
(48 states + DC; Kentucky and Pennsylvania are absent from the
source release) with national percentiles, a state rollup
(`state_summary.csv`), a dark-mode hero map, a state tile
cartogram, measure small multiples, and — with the `[maps]` extra
(`pip install "accesskit-health[maps]"`) — an interactive plotly
county choropleth (`national_choropleth.html`). Any state
abbreviation works for the state report (`--state TX`, ...).
Downloads cache in `~/.cache/accesskit` (HRSA file ~50 MB once,
national PLACES table after first run); `--refresh` re-downloads.
A cached national run takes a few seconds.

Fetch the raw public tables separately if you want them:

```bash
accesskit fetch places --state all    # CDC PLACES, all counties
accesskit fetch hrsa --state all      # HRSA HPSA, all counties
accesskit fetch acs --state CA        # Census ACS (needs free API key)
```

The Census ACS API requires a free key: sign up at
https://api.census.gov/data/key_signup.html and set
`CENSUS_API_KEY`. CDC PLACES and HRSA need no key.

## 2. Synthetic demo — learn the pipeline safely

```bash
accesskit demo                        # 8,000 synthetic residents
accesskit demo --residents 20000 --seed 7 --out my-report
```

Writes `report.md` (access summary, highest-shortage areas, care gaps
by subgroup, model metrics, calibration, subgroup fairness, charts),
`summary.json`, and CSV tables. All data are simulated.

## 3. Your own data

Prepare `residents.csv` and `areas.csv` (see
[data-schema.md](data-schema.md); only a few columns are required):

```bash
accesskit analyze --residents-csv residents.csv --areas-csv areas.csv
# optional: --providers-csv providers.csv
```

## Web observatory (no coding)

Choose the install option that fits your environment:

- **Zero-install 1-line run (`uvx`)**:
  ```bash
  uvx --from "accesskit-health[web]" accesskit-health web
  ```
- **Standard local install (Recommended)**:
  ```bash
  pip install "accesskit-health[web]"
  accesskit-health web
  ```
  Automatically starts the standalone web observatory on `http://127.0.0.1:8509` and opens your browser (pass `--no-browser` or `--port 8600` as needed).
- **Docker**:
  ```bash
  docker build -t accesskit-health .
  docker run -p 8509:8509 accesskit-health
  ```
- **Full suite (incl. Streamlit `app.py`)**:
  ```bash
  pip install "accesskit-health[all]"
  streamlit run app.py
  ```

Pick synthetic data, upload CSVs, or load real county data across all 2,956+ U.S. counties and explore metrics, 1–10Y forecasts, XAI waterfalls, E2SFCA spatial maps, Robust MILP allocations, and A4 editorial print reports interactively. Uploaded files stay strictly on your machine.

## Python API

```python
from accesskit_health import county_access_table, national_access_table, state_summary

us = national_access_table()          # national ranks, all PLACES counties
print(state_summary(us).head())
ca = county_access_table("CA")        # within-state ranks

places = fetch_places("TX")           # raw CDC PLACES county table
```

```python
from accesskit_health import (CommunityConfig, generate_community,
                              shortage_score, care_gap_rates,
                              build_feature_matrix, train_baseline)

community = generate_community(CommunityConfig(n_residents=8000, seed=42))
print(shortage_score(community["areas"], community["residents"]).head())
print(care_gap_rates(community["residents"], by="insurance"))

X, y = build_feature_matrix(community)
result = train_baseline(X, y, model_type="gradient_boosting")
print(result["metrics"])
```

Offline? `load_sample_counties()` returns the bundled real CDC
PLACES sample for California counties with no network needed.
