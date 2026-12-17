# AccessKit Technical Specification & Migration Note

## 1. Cache Resolution & CLI Forwarding

`accesskit.public_data.default_cache_dir()` resolves the cache directory in order:
1. `ACCESSKIT_CACHE` environment variable (exact path)
2. `$XDG_CACHE_HOME/accesskit`
3. `~/.cache/accesskit`

The `fetch`, `county`, and `national` CLI subcommands accept `--cache-dir` and `--refresh`, forwarding both to `fetch_places`, `fetch_hrsa_hpsa`, `county_access_table`, and `national_access_table`.

## 2. `county_access_table` & `national_access_table` Scoring Modes

`county_access_table(...)` supports explicit policy parameters with `scoring_mode="strict"` (default) and `scoring_mode="legacy"` (reproducing v0.3.0 behavior):

| Parameter | `scoring_mode="strict"` (default) | `scoring_mode="legacy"` |
|---|---|---|
| Ranking score | Unrounded `access_burden_score_raw` (0–100) | Pre-rounded `access_burden_score` (1 decimal) |
| Tie policy (`tie_policy`) | `"fips"` (deterministic ascending `county_fips`), or `"min"`, `"average"`, `"dense"`, `"legacy_first"` | `"legacy_first"` (input row order) |
| Row sort | Deterministic `(-access_burden_score_raw, county_fips)` via mergesort, `NaN` last | Input-order-dependent sort on rounded score |
| Duplicate FIPS (`duplicate_fips`) | `"error"` (raises `ValueError`) | `"legacy_keep"` |
| Zero / invalid population | `hpsa_per_100k = NaN` when `population <= 0` or `NaN` | Produces `inf` or `NaN` |
| HRSA missingness (`hrsa_missing_policy`) | `"preserve_na"`: adds `hrsa_matched` bool; `n_hpsa_designations=0` for unmatched; `max_hpsa_score`/`mean_hpsa_score` stay `NaN` when unmatched or missing in source | `"legacy_zero"`: fills all missing HRSA fields with `0` |
| Component missingness (`missing_policy`) | `"available_mean"` (default), `"require_all"`, or `"min_components"` (`min_components >= 1`); exposes `n_components_available`, `n_components_total` | Available-component mean without counts; all-`NaN` county raises `IntCastingNaNError` |
| Rank columns | `score_scope`, `scope_rank` (`Int64` or `float` for `"average"`), `national_rank` (populated only for `state="all"`, else `<NA>`), `state_rank` | `national_rank` (`1..N` even for single-state calls), `state_rank` (`int`) |

### Mathematical Definitions

Let $c \in \{1, \dots, M\}$ index the available components for a table ($M = 4$ without HRSA: `access2_pct`, `lacktrpt_pct`, `foodinsecu_pct`, `ghlth_pct`; $M = 5$ with HRSA: adding `hpsa_per_100k_raw = n_hpsa_designations / population * 100_000` where `population > 0`). Each component's within-scope percentile rank is computed via `pandas.Series.rank(pct=True)` over valid rows in the requested geography (`state="all"` nationally, or single state).

For county $i$ with $m_i$ non-missing components:
- Under `missing_policy="available_mean"` (with `min_components=1`):
  $$S_i^{\text{raw}} = \frac{100}{m_i} \sum_{c: x_{i,c} \text{ valid}} r_{i,c}, \quad m_i \ge \text{min\_components}, \quad \text{else } \text{NaN}.$$
- Under `missing_policy="require_all"`: $S_i^{\text{raw}}$ is `NaN` whenever $m_i < M$.
- Display score: $S_i = \text{round}(S_i^{\text{raw}}, 1)$.
- Rank computation rounds $S_i^{\text{raw}}$ only to 12 decimal places inside tie-aware `.rank()` to prevent IEEE-754 floating-point noise from splitting mathematically identical percentile averages.

## 3. Top-$K$ Selection (`select_top_k`)

`select_top_k(df, k, *, score_col="access_burden_score_raw", id_col="county_fips", boundary_policy="include_ties", higher_is_worse=True)` removes rows with missing `score_col`, sorts deterministically by `(score_col, id_col)`, and resolves boundary ties at rank $K$:
- `"include_ties"`: includes all rows tied (within $10^{-12}$) at the $K$-th score.
- `"exclude_ties"`: excludes rows tied at the boundary if including them exceeds $K$.
- `"canonical_fips"`: breaks ties deterministically by `id_col` to return $\min(K, N_{\text{valid}})$ rows.

## 4. State Summary (`state_summary`)

`state_summary(counties, *, legacy=False)` computes population-weighted state averages using only rows where **both** the target measure is non-missing and `population > 0` (preventing missing-measure counties from shrinking the numerator while inflating the population denominator). Counties with all-`NaN` burden scores are handled safely without raising `ValueError` in `idxmax()`.

## 5. Migration Note (`v0.3.0` -> `strict` default)

- **Backward reproduction:** Pass `scoring_mode="legacy"` to `county_access_table` / `national_access_table` and `legacy=True` to `state_summary` to reproduce prior outputs.
- **Observed offline CA comparison (58 bundled CDC PLACES counties + deterministic synthetic HRSA fixture):**
  - Input row-order reversal changed county ordering under `scoring_mode="legacy"` (`legacy_order_invariant = false`), whereas `scoring_mode="strict"` was invariant (`strict_order_invariant = true`).
  - 28 counties lacking an HPSA score (27 absent from HRSA, 1 matched with `NaN` score) were coerced to `max_hpsa_score = 0.0` under `legacy`, whereas `strict` preserved `NaN` and separated unmatched vs. matched status via `hrsa_matched`.
  - On a 250-county synthetic near-tie fixture, pre-rounding in `legacy` collapsed 250 counties into 193 unique display scores and caused row-order-dependent rank flips.
