# Uncertainty-Aware Screening vs. Fixed Equal-Weight Ranking of U.S. Counties for Healthcare Access Barriers: An Empirical Audit and Reproducible Benchmark

*Draft empirical research manuscript — all figures and statistics strictly derived from frozen public snapshots and executed benchmark scripts.*

## Abstract

**Background:** County-level healthcare access screening frequently ranks counties using equal-weight percentile composites of modeled survey indicators and federal shortage counts. Yet modeled small-area estimates carry substantial uncertainty and non-random module missingness whose impact on fixed-budget priority selection ($K=50$, $K=100$, top $10\%$) is rarely audited.

**Methods:** Using pre-registered validation protocols and frozen snapshots of CDC PLACES (2025 release, $N=2{,}956$ counties across 48 states + DC; 2024 release, $N=3{,}144$ counties), HRSA Primary Care HPSA designations, and County Health Rankings & Roadmaps (2024–2025), we audited baseline equal-weight ranking against six alternatives including Empirical Bayes (EB) shrinkage (`eb_shrunk_composite`), Monte Carlo CI-inclusion priority (`mc_inclusion_priority`, $N_{\text{sim}}=500$), and common-core restriction (`common_core_equal_weight`). We evaluated selection stability (500-draw Monte Carlo rank IQR and 2024→2025 Jaccard overlap) alongside capture of independent, non-BRFSS external outcomes—primarily Medicare Preventable Hospital Stays (`v005_rawvalue`)—with Benjamini-Hochberg FDR control, zero-leakage Leave-One-State-Out (LOSO) and 5-fold spatial-block cross-validation, 2SFCA/E2SFCA spatial border analysis, and stylized MILP allocation scenarios.

**Results:** Code and statistical auditing revealed severe sensitivity in naive equal-weight pipelines: pre-rounding collapsed 250 synthetic counties into 193 unique scores and flipped rankings on input row-order reversal; missing HRSA scores were conflated with zero shortage; and population-weighted state averages underestimated rates up to 10-fold when missing-value counties remained in the denominator. Across the real 2025 national cohort ($N=2{,}956$), 500-draw CI propagation yielded a median county rank IQR of **220.4** under independent errors (widening to **362.3** under an empirical Spearman copula), with CI uncertainty driving instability in 2,242 counties and indicator leave-one-out in 614 counties. Within-state vs. national percentile reference scopes diverged substantially across 47 states (median Spearman $\rho = 0.6396$, median Top-10% Jaccard $= 0.25$). Raw HRSA designation rows ($21{,}356$) collapsed to $7{,}612$ unique HPSA IDs (60.7% facility-based), and `hpsa_per_100k` showed near-zero correlation with `max_hpsa_score` ($\rho = -0.0301$) and negative enrichment on Medicare preventable hospitalizations (`0.914`, $\rho = -0.0500$). Crucially, `mc_inclusion_priority` improved year-over-year 2024→2025 Top-10% Jaccard (`0.6866` vs. `0.6771`) while achieving the **highest** Medicare preventable-hospitalization enrichment across every budget (**1.2616** vs. 1.2117 at $K=50$; **1.2205** vs. 1.2003 at $K=100$; **1.2066** vs. 1.2024 at Top-10%, $q = 9.67 \times 10^{-63}$), whereas `eb_shrunk_composite` achieved the highest overall correlation with preventable hospitalizations ($\rho = 0.3093$) and premature death ($\rho = 0.7237$). Restricting to common-core indicators boosted temporal Jaccard (`0.7061`) at the cost of reduced hospitalization capture (`1.1821` forward enrichment). Spatial E2SFCA (60 km catchment, $N=2{,}921$ CONUS counties) correlated with rurality ($\rho = 0.4662$) and revealed severe state-border truncation when excluding out-of-state providers (up to `224.6%` change in Illinois, `114.9%` in Mississippi). In stylized MILP allocation scenarios ($B=100$), uncertainty-penalized optimization ($\lambda=2.0$) reduced selected county rank uncertainty by **38.8%** (`2.539` to `1.554`) and raised selected preventable-hospitalization burden (`2,869.5` to `3,067.7`) for less than `0.7%` sacrifice in raw need objective.

**Conclusions:** Propagating small-area confidence intervals via `mc_inclusion_priority` improves Top-$K$ selection stability without sacrificing independent claims-based outcome capture, whereas naive stability heuristics (such as HRSA-only or overly stripped common-core composites) can sacrifice external relevance—demonstrating that selection stability must be audited alongside independent validation rather than treated as accuracy itself.

---

## 1. Introduction & Primary Research Question

Regional health screening tools guide finite public-health outreach budgets. Yet two foundational pitfalls undermine standard composite indices: (1) deterministic artifacts (pre-rounding ties, row-order dependence, zero-imputed missingness, and denominator bugs), and (2) unpropagated statistical uncertainty in modeled small-area estimates (CDC PLACES) and administrative designations (HRSA HPSA).

We pre-registered and tested whether uncertainty-, weight-, missingness-, and scope-aware screening (`eb_shrunk_composite`, `mc_inclusion_priority`, `common_core_equal_weight`) selects limited-budget priority counties ($K=50$, $K=100$, Top 10%) more stably than fixed equal-weight baselines without sacrificing independent external outcome capture.

## 2. Data & Pre-Registered Methods

- **Data snapshots:** CDC PLACES 2025 (`swc5-untb`, survey year 2023, $N=2{,}956$ counties across 48 states + DC, KY/PA absent; `657` counties missing `FOODINSECU`/`LACKTRPT`/`HOUSINSECU`) and 2024 (`fu4u-a9bh`, survey year 2022, $N=3{,}144$); HRSA Primary Care HPSA (`BCD_HPSA_FCT_DET_PC.csv`, `2,693` matched counties); HRSA MUA/P (`MUA_DET.csv`); CHR&R 2024–2025 analytic datasets.
- **Comparators:** `legacy_equal_weight`, `strict_equal_weight`, `common_core_equal_weight`, `single_uninsured`, `hrsa_only`, `eb_shrunk_composite`, and `mc_inclusion_priority`.
- **Independent External Outcomes:** Medicare Preventable Hospital Stays (`v005_rawvalue`, primary), PCP supply (`v004_rawvalue`), SAHIE Uninsured (`v085_rawvalue`), Premature Death (`v001_rawvalue`), and HRSA MUA count, with Benjamini-Hochberg FDR control.

## 3. Empirical Results

### 3.1 Rank Uncertainty, Missingness Confounding (H2), Reference Scope (H3), and HRSA Structure (H4)
- **Monte Carlo Instability:** Across 500 draws on $N=2{,}956$ counties (`9.14 s`, `329.0 MB` peak RSS, mean $\text{MCSE}=0.0018$), raw CI errors induced a median county rank IQR of `220.4` (`362.3` under an empirical Spearman copula; `263.1` under Dirichlet $\alpha=10$ weights; `320.3` under leave-one-indicator-out).
- **Non-Random Missingness Confounding (H2):** Contrary to pure MCAR variance inflation, `98%` (49/50) of the Top-50 uninsured counties (`access2_pct`) belong to the `657` missing-HRSN counties. Consequently, `common_core_equal_weight` selected `52%` missing-HRSN counties at Top-100, vs. `40%` under `strict_equal_weight` and `35%` under `mc_inclusion_priority`. Subgroup audits further showed that missing-HRSN counties selected under 5-component scoring had lower mean `v005` (`2,880–2,909`) than complete-HRSN selected counties (`3,543–3,555`), indicating residual false-positive selection among partial-data counties.
- **Scope Divergence (H3):** Comparing national vs. within-state percentile `state_rank` across 47 states ($\ge 5$ counties) yielded a median Spearman $\rho = 0.6396$ and median Top-10% Jaccard of `0.25`.
- **HRSA Structure (H4):** `21,356` raw designation rows compressed to `7,612` unique `HPSA ID`s (`1,120` geographic, `1,875` population, `4,617` facility). `hpsa_per_100k` correlated weakly with `max_hpsa_score` ($\rho = -0.0301$).

### 3.2 Independent External Capture, Temporal Transfer, & Spatial/State CV (H1)
- **Medicare Preventable Hospital Stays (`v005`):** `mc_inclusion_priority` ranked first in enrichment at $K=50$ (`1.2616`), $K=100$ (`1.2205`), and Top-10% (`1.2066`, recall `0.2361`), outperforming `strict_equal_weight` (`1.2117`, `1.2003`, `1.2024`) and `hrsa_only` (`0.8454`, `0.8823`, `0.9137`). `eb_shrunk_composite` achieved the highest Spearman correlation with `v005` ($\rho = 0.3093$, $q = 1.81 \times 10^{-64}$) and `v001` premature death ($\rho = 0.7237$).
- **Temporal Stability (2024→2025, $N=2{,}956$):** `mc_inclusion_priority` improved Top-10% Jaccard over `strict_equal_weight` (`0.6866` vs. `0.6771`) with equivalent forward `v005` capture (`1.2128` vs. `1.2145`). `common_core_equal_weight` reached `0.7061` Jaccard but dropped in forward `v005` enrichment (`1.1821`). `hrsa_only` reached `0.9866` Jaccard with negative `v005` correlation ($\rho = -0.0505$), proving stability alone is not accuracy.
- **Zero-Leakage CV:** Out-of-fold Spearman $\rho$ for EB composites was `0.3125` (48-state LOSO) and `0.3162` (5-fold spatial block) on `v005`, and `0.6578` (LOSO) / `0.6881` (spatial block) on `v085` SAHIE uninsured.

### 3.3 Spatial Accessibility (Module D) & Constrained Allocation Scenarios (Module E)
- On $N=2{,}921$ CONUS counties (`0.24 s`), 60 km E2SFCA Gaussian vulnerability (`-fca_gaussian`) correlated with rurality ($\rho = 0.4662$) and `strict_equal_weight` ($\rho = 0.4013$), while within-state border truncation distorted scores by up to `224.6%` (IL), `114.9%` (MS), `72.6%` (TX), and `58.6%` (NY).
- In stylized knapsack scenarios ($B=100$), `exact_milp` outperformed `greedy_rank` (`8,444.10` vs. `7,717.73`) and `cost_benefit` (`8,386.47`), while `robust_milp` ($\lambda=2.0$) reduced selected rank uncertainty by `38.8%` (`2.539` to `1.554`) and increased mean selected `v005` (`2,869.5` to `3,067.7`).

## 4. Limitations & Disclosure

1. CDC PLACES models do not publish cross-measure error covariances; independent and empirical-copula runs serve as sensitivity bounds rather than known joint posteriors.
2. CDC PLACES 2025 omits Kentucky and Pennsylvania (`2,956` counties vs. `3,144` in 2024); missing states cannot be assumed healthy.
3. County-centroid geodesic 2SFCA distances are geometric approximations, not road-network travel times.
4. Module E relies on stylized population-scaled costs without causal intervention effect estimates.
5. **AI-Use Disclosure:** AI-assisted engineering and statistical analysis tools were used under direct author supervision; all metrics were verified programmatically on frozen snapshots.
