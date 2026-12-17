# Pre-Registered Validation Protocol

**Status:** Pre-registered prior to downloading full live public snapshots (`PLACES`, `HRSA HPSA/MUA`, `CHR&R`) and prior to running any comparative real-data experiments. Any subsequent post-hoc additions or modifications to metrics, exclusions, or hypotheses will be explicitly tagged `[Exploratory]`.

---

## 1. Research Questions & Pre-Specified Hypotheses

**Primary Research Question:**
When screening U.S. counties for healthcare access barriers under a fixed review budget ($K \in \{50, 100, \text{top } 10\%\}$), does an uncertainty-, missingness-, and scope-aware ranking method select priority counties more stably than equal-weight point-estimate percentile ranking without sacrificing capture of independent, non-BRFSS access and utilization outcomes?

- **H1 (Stability vs. Independent Capture):** Propagating published CDC PLACES 95% confidence intervals via Empirical Bayes shrinkage (`eb_shrunk_composite`) and Monte Carlo inclusion priority (`mc_inclusion_priority`) improves rank and Top-$K$ selection stability (lower rank IQR, higher temporal/bootstrap Jaccard) relative to `legacy_equal_weight` and `strict_equal_weight`, without reducing capture of independent Medicare preventable hospital stays (`v005_rawvalue`) by $\ge 5\%$ relative enrichment.
- **H2 (Optional-Module Missingness Tail Bias):** Under `available_mean` scoring across 5 components, counties missing the optional social-needs modules (`FOODINSECU`, `LACKTRPT`, etc.; ~658 counties in CDC PLACES 2025) exhibit higher composite variance (fewer averaged components) and disproportionate selection into the Top-$50$ / Top-$100$ tail compared with complete-data counties; restricting to common-core components (`common_core_equal_weight`) or applying EB shrinkage eliminates this variance-induced selection bias.
- **H3 (Reference-Scope Divergence):** Computing `state_rank` from national percentiles vs. within-state percentiles produces measurable within-state rank and Top-$10\%$ disagreement across states when component distributions differ in shape or missingness.
- **H4 (HRSA Row-Count vs. Severity Divergence):** Raw HRSA component row counts (`n_hpsa_designations`) diverge substantially from unique HPSA counts (`n_unique_hpsa_ids`), maximum HPSA severity (`max_hpsa_score`), shortage FTE (`total_hpsa_shortage_fte`), and geographic vs. facility HPSA composition.

---

## 2. Comparator Methods (Fixed Set)

All 7 comparators are evaluated on the **identical county universe and budget**:

1. `legacy_equal_weight`: Baseline v0.3.0 behavior (`scoring_mode="legacy"`, pre-rounded `access_burden_score`, row-order tie breaking, HRSA missing=0, `available_mean`).
2. `strict_equal_weight`: Deterministic `scoring_mode="strict"`, unrounded `access_burden_score_raw`, `tie_policy="fips"`, `available_mean`.
3. `common_core_equal_weight`: Deterministic `strict` composite restricted to measures with near-universal county coverage (`access2_pct`, `ghlth_pct`, `hpsa_per_100k`) to eliminate optional-module missingness asymmetry.
4. `single_uninsured`: Single-indicator baseline ranking counties by CDC PLACES `access2_pct` (adults 18–64 without health insurance).
5. `hrsa_only`: Federal shortage-designation baseline ranking counties by `hpsa_per_100k` (tie-broken by `max_hpsa_score`, `county_fips`).
6. `eb_shrunk_composite`: Empirical Bayes precision-weighted shrinkage applied to each PLACES measure using its published 95% confidence interval prior to within-scope percentile averaging with HPSA rate.
7. `mc_inclusion_priority`: Ranking by empirical Top-10% (or Top-$K$) selection frequency across $N_{\text{sim}} = 500$ Monte Carlo draws propagating published PLACES 95% CIs (with convergence verified against $N_{\text{sim}} = 100$ smoke draws), tie-broken by median simulated score and `county_fips`.

---

## 3. Data Sources, Linkage, Exclusions, & Missingness Rules

- **Primary unit of analysis:** U.S. county / county-equivalent identified by 5-digit zero-padded string `county_fips`.
- **Source 1 — CDC PLACES:**
  - 2025 release (`swc5-untb`, BRFSS survey year 2023) and 2024 release (`fu4u-a9bh`, BRFSS survey year 2022), crude prevalence (`CrdPrv`) with `low_confidence_limit` and `high_confidence_limit`.
  - Release year and measurement year (`year`) are tracked explicitly.
  - CDC PLACES limitation: values are MRP modeled estimates; CDC does not publish cross-measure error covariances, so independent-draw and empirical-copula sensitivity bounds are reported separately rather than treating unknown covariances as known.
- **Source 2 — HRSA Primary Care HPSA (`BCD_HPSA_FCT_DET_PC.csv`) & MUA/P (`MUA_DET.csv`):**
  - Filtered to `HPSA Status == "Designated"`; aggregate both raw row counts (`n_hpsa_designations`) and deduplicated `HPSA ID` counts/types (`n_unique_hpsa_ids`, geographic/population/facility, shortage FTE).
  - Unmatched counties remain `hrsa_matched = False` with `n_hpsa_designations = 0` and `max_hpsa_score = NaN`.
- **Source 3 — County Health Rankings & Roadmaps (CHR&R) 2025 & 2024 Analytic CSVs:**
  - Independent non-BRFSS external outcomes (never used as composite inputs):
    1. **Primary:** Preventable Hospital Stays (`v005_rawvalue`, CMS Medicare Mapping Medicare Disparities claims).
    2. **Secondary 1:** Primary Care Physicians supply deficit (`-v004_rawvalue`, AMA/AHRF).
    3. **Secondary 2:** Uninsured rate (`v085_rawvalue`, Census SAHIE).
    4. **Secondary 3:** Premature Death (`v001_rawvalue`, NCHS/NVSS YPLL).
    5. **Secondary 4:** HRSA Medically Underserved Area/Population presence (`MUA_DET.csv`).
- **Exclusions & reporting:**
  - Drop aggregate national/state summary rows (`stateabbr == "US"` or FIPS ending in `"000"`).
  - Record exact county counts: PLACES universe, missing-module counties (e.g., KY/PA absent from 2025 PLACES, or missing HRSN modules), HRSA matched vs. unmatched, CHR&R matched vs. non-missing per outcome. Excluded counties are never silently imputed as healthy (`0`).

---

## 4. Evaluation Metrics, Budgets, Validation Splits, & Decision Criteria

- **Budgets:** National $K = 50$, $K = 100$, Top $10\%$ (with explicit boundary tie reporting via `select_top_k(..., boundary_policy="include_ties")`); within-state Top $10\%$ per state.
- **Stability & Decision Value Metrics:**
  - Pairwise Top-$K$ Jaccard similarity, overlap count, and turnover rate ($1 - \text{Jaccard}$).
  - Per-county rank median, 95% rank interval, rank IQR, Monte Carlo standard error ($\text{MCSE} = \sqrt{\hat{p}(1-\hat{p})/N_{\text{sim}}}$), and runtime/peak memory.
- **External Capture & Discrimination Metrics:**
  - Enrichment ratio ($\text{mean outcome in Top-}K / \text{mean outcome overall}$), external Top-$K$ high-burden capture recall (share of top-decile external-outcome counties captured in priority Top-$K$), Spearman $\rho$, and Kendall $\tau$.
- **Temporal & Spatial Cross-Validation:**
  - **Temporal:** Fit/compute on PLACES 2024 -> evaluate Top-$K$ stability vs. PLACES 2025 and forward capture on CHR&R 2025 Preventable Hospital Stays.
  - **Geographic:** Leave-One-State-Out (LOSO) and 5-fold KMeans spatial-block CV on standardized `(latitude, longitude)`. Empirical Bayes priors and scaling are fitted **strictly within training folds**.
- **Subgroup Equity Checks:**
  - Rural ($\ge 50\%$ rural via CHR&R `v058_rawvalue`) vs. Urban ($< 50\%$ rural), and Missing-HRSN vs. Complete-HRSN counties.
- **Multiple Testing & Falsification Criteria:**
  - Apply Benjamini-Hochberg FDR control across comparator $\times$ outcome correlation tests ($\alpha_{\text{FDR}} = 0.05$).
  - **Falsification / Null Trigger:** If uncertainty-aware methods fail to improve stability or incur $\ge 5\%$ relative loss in Preventable Hospital Stays enrichment ratio compared with `strict_equal_weight`, report the exact trade-off or null result without post-hoc redefinition of the primary outcome.
