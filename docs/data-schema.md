# Data schema

## Your own CSVs (`accesskit analyze`, web-app upload)

### `residents.csv` — one row per resident

| Column | Required | Meaning |
|---|---|---|
| `resident_id` | yes | Unique resident identifier |
| `area_id` | yes | Small area the resident lives in (joins `areas.csv`) |
| `travel_minutes` | yes | Travel time to nearest primary-care provider |
| `preventive_care_uptake` | yes | 1 if preventive care received, else 0 |
| `age` | no (default 45) | Age in years |
| `sex` | no (default `F`) | `F` / `M` |
| `insurance` | no (default `private`) | `private` / `public` / `uninsured` |
| `chronic_condition_count` | no (default 0) | Number of chronic conditions |
| `transport_access` | no (default true) | Reliable transport available |
| `language_concordant` | no (default true) | Provider speaks resident's language |

### `areas.csv` — one row per small area

| Column | Required | Meaning |
|---|---|---|
| `area_id` | yes | Unique area identifier |
| `population` | yes | Area population |
| `rurality_score` | no (default 0.3) | 0 urban – 1 rural |
| `deprivation_score` | no (default 0.3) | 0 low – 1 high deprivation |
| `n_providers` | no (default 0) | Primary-care providers in the area |
| `latitude`, `longitude` | no | Enables the map in the web app |

### `providers.csv` — optional, one row per provider

| Column | Required | Meaning |
|---|---|---|
| `provider_id` | yes | Unique provider identifier |
| `area_id` | yes | Area the provider practices in |
| `accepting_new_patients` | no (default true) | Panel open to new patients |
| `evening_hours` | no (default false) | Offers evening hours |

## Public-data tables (`accesskit fetch`, `accesskit county`)

### CDC PLACES (`fetch_places`)

One row per county: `county_fips`, `county`, `state`, `population`,
`population_18plus`, `latitude`, `longitude`, and one
`<measure>_pct` column per measure (crude prevalence %). Defaults:
`access2_pct` (uninsured 18–64), `checkup_pct` (annual checkup),
`lacktrpt_pct` (transportation barriers), `foodinsecu_pct`,
`housinsecu_pct`, `ghlth_pct` (fair/poor health), `diabetes_pct`,
`disability_pct`. Any PLACES measure ID can be requested via the
Python API. Source: CDC PLACES 2025 release via data.cdc.gov
(dataset `swc5-untb`), modeled from BRFSS — estimates, not counts.

### HRSA HPSA (`fetch_hrsa_hpsa`)

One row per county with primary-care shortage designations:
`county_fips`, `county`, `n_hpsa_designations`, `max_hpsa_score`,
`mean_hpsa_score`, `hpsa_designation_population`. Counties with no
designation are absent. Source: HRSA data warehouse public download
(`BCD_HPSA_FCT_DET_PC.csv`), cached locally after first download.

### Census ACS (`fetch_acs`)

One row per county: `county_fips`, `county`, `population_acs`,
`per_capita_income`, `poverty_rate_pct`,
`no_vehicle_household_pct`. ACS 5-year estimates via api.census.gov;
requires a free API key in `CENSUS_API_KEY`.

### County access table (`county_access_table`)

PLACES joined with HRSA on `county_fips`, plus
`hpsa_per_100k` and `access_burden_score` (see
[methods.md](methods.md)). A bundled offline sample of the PLACES
table for California is available via `load_sample_counties()`.
