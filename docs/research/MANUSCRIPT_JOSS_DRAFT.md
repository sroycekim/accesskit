# `accesskit-health`: An Open-Source Python Toolkit for Uncertainty-Aware Healthcare Access Screening and Allocation Scenarios

*Draft JOSS-format software paper — generated from verified local implementation and benchmarks.*

## Summary

`accesskit-health` (importable as `accesskit`) is a local-first, MIT-licensed open-source Python toolkit and command-line application for reproducible U.S. county and small-area healthcare access analytics. It integrates automated loaders for public federal datasets (CDC PLACES with 95% confidence limits, HRSA primary-care Health Professional Shortage Areas, and U.S. Census ACS) with deterministic composite scoring, Empirical Bayes shrinkage, Monte Carlo rank-stability propagation, independent external/temporal/spatial cross-validation, Two-Step and Enhanced Two-Step Floating Catchment Area (2SFCA/E2SFCA) spatial accessibility with state-border diagnostics, constrained mixed-integer resource-allocation scenarios, calibrated missed-care risk modeling, and subgroup fairness auditing.

## Statement of Need

Public health departments, nonprofits, and health-services researchers routinely rely on modeled small-area estimates (such as CDC PLACES) and administrative shortage designations (HRSA HPSA) to prioritize counties or tracts for outreach and mobile clinics. However, existing tools split across disconnected ecosystems: federal portals provide point estimates or static CSVs without sensitivity propagation; spatial libraries such as PySAL `access` [@pysal_access] and R `accessibility` [@ipeagit_accessibility] compute travel-matrix FCA scores without public-data ingestion or small-area uncertainty handling; and national ranking programs such as County Health Rankings & Roadmaps have retired single ordinal state rankings precisely because uncertainty makes point-rank comparisons brittle.

Without integrated uncertainty and data-hygiene tooling, naive pipelines silently suffer from pre-rounding tie distortion, input-order-dependent rank breaking, conflation of missing HRSA designations with zero shortage, population-weighted denominator errors on missing measures, and variance-induced tail bias when optional survey modules are absent. `accesskit-health` bridges this gap in a single reproducible, tested Python package.

## Software Architecture & Features

- **`accesskit.public_data`**: Paginated Socrata loader for CDC PLACES (with 95% confidence intervals and measure-year metadata), deduplicated HRSA HPSA aggregation (`n_unique_hpsa_ids`, geographic/population/facility breakdown, shortage FTE), `strict` vs. `legacy` deterministic county scoring, explicit `tie_policy` (`fips`, `min`, `average`, `dense`), `select_top_k` boundary policies, and NaN-safe `state_summary`.
- **`accesskit.uncertainty`**: DerSimonian-Laird Empirical Bayes shrinkage (`empirical_bayes_shrink`), CI-to-SE recovery, and Monte Carlo rank-stability simulation (`monte_carlo_rank_stability`) separating calibrated CI measurement error from Dirichlet weight and leave-one-indicator-out sensitivity scenarios.
- **`accesskit.validation`**: Enrichment ratio, external top-decile capture recall, Benjamini-Hochberg FDR control, Leave-One-State-Out (LOSO) and spatial-block cross-validation with zero train-test leakage (`cross_validate_eb_composite`), and subgroup equity audits.
- **`accesskit.spatial`**: Vectorized geodesic distance matrices, 2SFCA and E2SFCA (Gaussian and zone-decay) supporting custom road travel-time matrices, and `compare_border_effect` for quantifying state-boundary truncation bias.
- **`accesskit.allocation`**: Exact and uncertainty-penalized binary knapsack MILP solvers (`scipy.optimize.milp`) with subgroup equity floors, infeasible-constraint detection, greedy/cost-benefit baselines, and brute-force verification (`exhaustive_optimal_allocation`).
- **`accesskit.models`, `fairness`, `metrics`, `io`, `synthetic`, `viz`, `maps`, `cli`**: Calibrated missed-care baseline modeling (`CalibratedClassifierCV`, ECE, calibration slope/intercept), subgroup fairness diagnostics preserving missing group labels, seeded synthetic communities, and one-command Markdown/CSV/PNG/HTML reporting.

## Quality Control & Reproducibility

The codebase includes 40 automated unit, property, boundary, regression, and mocked-integration tests (plus 2 optional `[app]`/`[maps]` tests), achieving **97% total line coverage** (`95%–100%` across every core computation module). Clean wheel and source distributions build cleanly and pass all core tests and CLI smoke workflows in a fresh isolated Python 3.12 virtual environment.

## Limitations & Responsible Use

`accesskit-health` is an exploratory research and educational toolkit, not a medical device or an official federal shortage designation. CDC PLACES values are modeled BRFSS estimates lacking published cross-measure error covariances; HRSA HPSA counts reflect administrative designation history; centroid-based 2SFCA distances do not replace road-network travel times; and constrained allocation scenarios do not establish causal clinical efficacy.

## Author Contributions & AI-Use Disclosure

Do Hyung Kim conceived the package, research questions, and public-benefit scope, and retains final editorial and scientific responsibility. AI-assisted software engineering and statistical auditing support was used under human supervision to identify methodological edge cases, implement modular extensions, execute frozen-snapshot benchmarks, and draft documentation; all code, tests, and quantitative claims were verified directly against executed runs.
