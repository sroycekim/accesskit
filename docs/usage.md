# Usage guide

accesskit runs entirely on your machine. Three ways in, from zero
setup to full control.

## 1. Real county data — no data preparation, no API key

```bash
pip install accesskit
accesskit county --state CA
```

Downloads CDC PLACES county health measures and HRSA primary-care
shortage-area designations for the state, joins them, and writes
`accesskit-county-report/` with `report.md`, charts, `summary.json`,
and the full county table as CSV. Any state abbreviation works
(`--state TX`, `--state NY`, ...). The first run downloads the HRSA
file (~50 MB) once and caches it in `~/.cache/accesskit`.

Fetch the raw public tables separately if you want them:

```bash
accesskit fetch places --state CA     # CDC PLACES -> places_ca.csv
accesskit fetch hrsa --state CA       # HRSA HPSA by county -> hrsa_ca.csv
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

## Web app (no coding)

```bash
pip install "accesskit[app]"
streamlit run app.py
```

Pick synthetic data, upload CSVs, or load real county data for any
state and explore metrics, shortage tables/maps, care-gap charts, and
model results interactively. Uploaded files never leave your machine.

## Python API

```python
from accesskit import county_access_table, fetch_places

ca = county_access_table("CA")        # real PLACES + HRSA, ranked
print(ca[["county", "access_burden_score", "access2_pct"]].head())

places = fetch_places("TX")           # raw CDC PLACES county table
```

```python
from accesskit import (CommunityConfig, generate_community,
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
