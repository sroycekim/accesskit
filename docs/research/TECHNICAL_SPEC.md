# AccessKit Technical Specification & Migration Note

## 1. Cache Resolution & CLI Forwarding

`accesskit.public_data.default_cache_dir()` resolves the cache directory in order:
1. `ACCESSKIT_CACHE` environment variable
2. `$XDG_CACHE_HOME/accesskit`
3. `~/.cache/accesskit`

The `fetch`, `county`, and `national` CLI subcommands accept `--cache-dir` and `--refresh`, forwarding both to `fetch_places`, `fetch_hrsa_hpsa`, `county_access_table`, and `national_access_table`. `accesskit demo` sets `summary["is_synthetic"] = True` and `accesskit analyze` sets `False`.

## 2. Public Data Loaders & `county_access_table` (`strict` vs. `legacy`)

- `fetch_places(..., include_ci=False, dataset=PLACES_DATASET)` paginates via `$offset` (`_PLACES_PAGE_SIZE=50_000`) and, when `include_ci=True`, pivots `low_confidence_limit` (`<m>_ci_low`), `high_confidence_limit` (`<m>_ci_high`), and `measure_year_min`/`measure_year_max`.
- `fetch_hrsa_hpsa(..., detailed=False)` filters `HPSA Status == "Designated"` and, when `detailed=True`, deduplicates `HPSA ID` per county (`n_unique_hpsa_ids`), classifies `Designation Type` (`n_geographic_hpsa`, `n_population_hpsa`, `n_facility_hpsa`), and sums `total_hpsa_shortage_fte` and `total_underserved_population`.
- `county_access_table(..., scoring_mode="strict"|"legacy")`:
  - `strict` (default): sorts deterministically by `(-access_burden_score_raw, county_fips)`, supports explicit `tie_policy` (`"fips"`, `"min"`, `"average"`, `"dense"`, `"legacy_first"`), `missing_policy` (`"available_mean"`, `"require_all"`, `"min_components"`), `duplicate_fips="error"`, `hrsa_missing_policy="preserve_na"` (with `hrsa_matched`), `NaN` for `population <= 0`, and populates `national_rank` only when `state="all"`.
  - `legacy`: reproduces v0.3.0 behavior (pre-rounded sorting, `fillna(0)` on HRSA fields, `national_rank` populated on single-state calls).
- `select_top_k(df, k, *, boundary_policy="include_ties"|"exclude_ties"|"canonical_fips")` resolves boundary ties explicitly within $10^{-12}$.
- `state_summary(counties, *, legacy=False)` filters `vals.notna() & (population > 0)` in both numerator and denominator of population-weighted means and guards all-`NaN` states.

## 3. Uncertainty & Stability Engine (`accesskit.uncertainty`)

- `estimate_se_from_ci(ci_low, ci_high, z=1.959964)`: recovers SE from 95% confidence limits, returning `NaN` on invalid or inverted bounds.
- `empirical_bayes_shrink(values, se, groups=None)`: DerSimonian-Laird random-effects shrinkage $\hat{\theta}_i^{\text{EB}} = B_i y_i + (1 - B_i)\hat{\mu}_{\text{RE}}$, $B_i = \hat{\tau}^2 / (\hat{\tau}^2 + s_i^2)$, returning `eb_mean`, `eb_se`, `shrinkage_weight`, `prior_mean`, `tau2`.
- `monte_carlo_rank_stability(...)`: propagates CI Gaussian noise truncated to `[0, 100]` (`corr_mode="independent"` or `"empirical_copula"`) and optional weight/leave-one-out perturbations (`weight_mode="equal"`, `"dirichlet"`, `"leave_one_out"`), returning per-county rank median, 95% rank interval, IQR, Top-$K$ / Top-10% inclusion probabilities (or scenario selection frequencies for arbitrary weights), Monte Carlo SE, convergence checks, and variance-driver attribution.

## 4. Independent Validation & Spatial Accessibility (`validation.py`, `spatial.py`)

- `evaluate_external_capture(...)` & `benjamini_hochberg(p_values)`: computes enrichment ratio, external top-decile capture recall, Spearman $\rho$, Kendall $\tau$, and BH-FDR $q$-values.
- `leave_one_state_out_splits` & `spatial_block_cv_splits` + `cross_validate_eb_composite`: fits EB priors and empirical CDF reference distributions strictly inside training folds (zero test leakage).
- `haversine_distance_km`, `two_step_fca`, & `compare_border_effect`: implements Luo & Wang (2003) 2SFCA (`decay="step"`) and Luo & Qi (2009) E2SFCA (`decay="gaussian"` or `"zones"`), accepting geodesic distances or user-supplied road travel times, plus within-state vs. cross-border distortion measurement.

## 5. Constrained Resource Allocation Scenarios (`accesskit.allocation`)

- `allocate_resources(...)` solves binary knapsack selection $\max \sum_i (\mu_i - \lambda s_i) x_i$ subject to $\sum_i c_i x_i \le B$, optional `max_selected`, and minimum subgroup budget-share constraints ($\sum_{i \in G_g} c_i x_i \ge r_g \sum_i c_i x_i$) via `scipy.optimize.milp`, alongside `greedy_rank` and `cost_benefit` baselines.
- `exhaustive_optimal_allocation(...)` verifies exact zero optimality gap on $N \le 18$ ground-truth instances.

## 6. Model Calibration & Data Validation (`models.py`, `metrics.py`, `io.py`, `fairness.py`)

- `train_baseline(..., class_weight=None, calibrate="none"|"sigmoid"|"isotonic")` eliminates the $+0.047$ prior distortion from default `class_weight="balanced"`, separates diagnostic `calibration_table` from training-fold-only `CalibratedClassifierCV`, and adds `expected_calibration_error` and `calibration_slope_intercept`.
- `provider_ratios` / `shortage_score` guard zero/missing populations (`NaN`) and sort deterministically on unrounded `shortage_score_raw`; `load_community_csv` rejects missing uptake/negative travel/non-positive population and fills partial `NaN`s in optional columns; `subgroup_metrics` preserves `NaN` groups as `"(missing)"` and flags `small_sample` ($n < 30$).
