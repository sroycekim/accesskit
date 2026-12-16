# Methods note

accesskit favors transparent, documented measures over black boxes.
Every score below can be recomputed by hand from the inputs, and the
weights are explicit so communities can adapt them.

## Shortage score (synthetic / your areas)

For each small area, four components scaled 0–1, equal-weighted,
averaged, ×100:

- **Supply gap**: `clip(1 − providers_per_10k / 10, 0, 1)` — 10
  providers per 10,000 population is the benchmark for no gap.
- **Rurality**: `rurality_score` as supplied (0 urban – 1 rural).
- **Deprivation**: `deprivation_score` as supplied (0–1).
- **Travel burden** (when resident data are given): share of the
  area's residents travelling over 30 minutes to the nearest provider.

Bands: <25 adequate, 25–45 watch, 45–65 shortage, >65 severe
shortage. These bands are descriptive conveniences, not official
designations (compare HRSA HPSA below).

## Access burden score (real counties)

For each county in a state, equal-weighted **within-state percentile
ranks** (0–1) of: uninsured share (CDC PLACES `ACCESS2`),
transportation barriers (`LACKTRPT`), food insecurity
(`FOODINSECU`), fair/poor general health (`GHLTH`), and HRSA
primary-care HPSA designations per 100k population; averaged ×100.

Percentile ranks make the score a *relative ranking within the
state* — useful for prioritizing where to look first, not an
absolute measure and not comparable across states or years without
care. It is **not** an official shortage designation.

## Care-gap rates

`care_gap_rate = 1 − preventive_care_uptake` within each subgroup,
reported with group size, median travel time, and the percentage-
point difference from the overall uptake rate. Small subgroups have
noisy rates; check `n` before acting.

## Missed-care risk models

Baselines only: logistic regression (standardized, class-weighted)
and histogram gradient boosting, stratified 75/25 hold-out, label =
missed preventive care. Reported: ROC-AUC, average precision, Brier
score, precision/recall at the top risk decile (outreach triage),
calibration by risk decile, and per-subgroup prevalence,
discrimination, and calibration gap.

A model that ranks well can still be badly calibrated or perform
unevenly across subgroups — that is why calibration and subgroup
tables are in every report, not optional extras.

## Limitations

- CDC PLACES values are **modeled estimates** (BRFSS-based) with
  confidence intervals; accesskit fetches crude prevalence point
  estimates. Consult the intervals before ranking close counties.
- HRSA HPSA designations reflect federal criteria and application
  history; absence of a designation does not prove adequate access,
  and designation counts partly reflect how many applications an area
  has filed.
- The synthetic generator encodes documented statistical
  assumptions for teaching and pipeline testing. Performance on
  synthetic data says nothing about any real population.
- Travel time, rurality, and deprivation inputs are only as good as
  the source data supplied.
- County geography hides within-county variation; tract-level
  analysis (PLACES also publishes tract data) may be needed locally.

## Responsible use

accesskit is a research and education toolkit, not a medical device
and not a substitute for local public-health judgment. Before
operational use: validate on your population, review subgroup
results, check privacy and data-governance requirements for any
resident-level data, and involve community and clinical partners.
Risk scores should direct *additional* outreach and resources toward
underserved people — never to withhold care. Everything runs
locally; no data are uploaded anywhere by this toolkit.
