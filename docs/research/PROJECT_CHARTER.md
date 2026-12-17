# AccessKit Research Project Charter

## 1. Mission & Primary Research Question

**Primary Research Question:**
When screening U.S. counties for healthcare access barriers under a fixed review capacity (e.g., top $K = 50$, $K = 100$, or top 10% counties), does an uncertainty-, weight-, missingness-, and reference-scope-aware ranking method select priority review counties more stably than equal-weight percentile ranking without sacrificing agreement with independent access outcomes?

## 2. Target Audience & Scope

- **Intended users:** Public health researchers, state/local health agency analysts, nonprofit community organizations, and educators.
- **Role of toolkit:** Reproducible educational and analytical software for exploring public healthcare-access data and simulated community access pipelines.
- **Upstream repository:** `sroycekim/accesskit` (PyPI distribution: `accesskit-health`, Python package: `accesskit`).

## 3. Strict Boundaries & Non-Goals

1. **Public and synthetic data only:** No proprietary clinical/company code, private models, patient records, personally identifiable information, or immigration data.
2. **Not a medical device or official designation:** Composite scores (`access_burden_score`, `shortage_score`) are exploratory screening aids. They must never be presented as overall community health rankings or official federal HRSA HPSA designations.
3. **Screening priority vs. causal intervention effect:** Priority ranking does not measure causal treatment or intervention effectiveness. Resource-allocation optimization is restricted to explicit scenario experiments unless validated cost and effect inputs exist.
4. **No unverified claims:** Do not claim institutional endorsement, clinical outcomes, adoption impact, or methodological novelty before empirical benchmarks and ablation studies are completed.
5. **Local-first execution:** Public data are downloaded and cached locally (`ACCESSKIT_CACHE` -> `XDG_CACHE_HOME/accesskit` -> `~/.cache/accesskit`); no user data are transmitted externally.

## 4. Phase Progression

1. **Phase 1 (Current):** Environment verification, full code & statistical audit, TDD regression tests, deterministic scoring & cache-path fixes, migration/technical specification.
2. **Phase 2:** Systematic literature search and competitor feature/maintenance verification (`literature.csv`, `competitors.csv`, `NOVELTY.md`).
3. **Phase 3:** Pre-registered `VALIDATION_PROTOCOL.md`, frozen public data snapshot manifests (CDC PLACES, HRSA HPSA, and optional ACS/external outcomes), and baseline benchmarks (Module A).
4. **Phase 4–6:** Uncertainty & selection-stability modeling (Module B), independent external/temporal/spatial validation (Module C), spatial accessibility comparison if warranted (Module D), constrained scenario allocation (Module E), and release-candidate packaging & manuscript drafts (Module F).
