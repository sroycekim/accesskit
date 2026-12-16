# accesskit

**Open-source healthcare-access analytics — provider shortages, travel
burden, and preventive-care gaps, from raw CSVs to a calibrated,
fairness-checked report in one command.**

Millions of people — especially in rural and underserved communities —
live far from primary care, face long travel times, and miss preventive
care that would catch disease early. The analytics to find those gaps
(provider-to-population ratios, travel-time burden, shortage-area
scoring, care-gap rates by subgroup) are standard in public health but
usually locked inside proprietary pipelines or one-off spreadsheets.
accesskit makes them open, reproducible, and usable by anyone:
researchers, students, community organizations, and public-health
analysts.

Everything runs **locally**. The bundled data generator is fully
synthetic (no real people), and you can point the same pipeline at
your own CSVs.

## Quickstart (under 5 minutes)

```bash
pip install accesskit          # or: pip install -e .  from a clone
accesskit demo                 # full report on synthetic data, zero setup
```

That writes `accesskit-report/` containing `report.md` (access summary,
highest-shortage areas, care gaps by subgroup, model metrics,
calibration, subgroup fairness), plus `summary.json` and CSV tables.

### Use your own data

`residents.csv` — one row per resident
`resident_id`*, `area_id`*, `travel_minutes`*, `preventive_care_uptake`*
(0/1), plus optional `age`, `sex`, `insurance`
(private/public/uninsured), `chronic_condition_count`,
`transport_access`, `language_concordant`

`areas.csv` — one row per small area
`area_id`*, `population`*, plus optional `rurality_score` (0–1),
`deprivation_score` (0–1), `n_providers`

`providers.csv` (optional) — `provider_id`*, `area_id`*,
`accepting_new_patients`, `evening_hours`

```bash
accesskit analyze --residents-csv residents.csv --areas-csv areas.csv
```

### Python API

```python
from accesskit import (
    CommunityConfig, generate_community, shortage_score,
    care_gap_rates, build_feature_matrix, train_baseline,
)

community = generate_community(CommunityConfig(n_residents=8000, seed=42))
print(shortage_score(community["areas"], community["residents"]).head())
print(care_gap_rates(community["residents"], by="insurance"))

X, y = build_feature_matrix(community)       # label: missed preventive care
result = train_baseline(X, y, model_type="gradient_boosting")
print(result["metrics"])                      # ROC-AUC, Brier, precision@decile...
```

## What's inside

| Module | What it does |
|---|---|
| `accesskit.synthetic` | Seeded synthetic community generator: areas, providers, residents with access barriers and preventive-care uptake |
| `accesskit.metrics` | Provider ratios, travel-time burden, transparent shortage-area scoring, care-gap rates, feature matrix |
| `accesskit.models` | Logistic-regression and gradient-boosting baselines, ROC-AUC / average precision / Brier / precision@top-decile, calibration tables |
| `accesskit.fairness` | Subgroup prevalence, discrimination, and calibration-gap evaluation |
| `accesskit.io` | Validated loading of your own residents/areas/providers CSVs |
| `accesskit.cli` | `accesskit demo` / `accesskit analyze` one-command reports |

## Design principles

- **Public benefit first.** Access analytics should not require a
  proprietary platform. Shortage scoring weights are explicit and
  adaptable, never a black box.
- **No real data bundled.** The generator is documented simulation;
  bring your own data under your own governance.
- **Calibration and fairness are not optional.** Every report includes
  calibration by risk decile and subgroup performance, because outreach
  decisions affect real communities.
- **Minimal dependencies.** numpy, pandas, scikit-learn. Nothing phones home.

## Caveats

accesskit is a research and education toolkit, not a medical device.
Synthetic-data performance does not transfer automatically to any real
population; validate locally, review subgroup results, and involve
community, clinical, and privacy governance before operational use.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Issues and pull requests welcome.

## Citation

See [CITATION.cff](CITATION.cff).

## License

MIT — see [LICENSE](LICENSE).
