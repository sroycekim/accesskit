# AccessKit Research & Engineering Task Backlog

## Phase 1 Completed (Session 1)
- [x] Isolated workspace setup on external SSD and Python 3.12 editable dev environment.
- [x] Full baseline test run, synthetic demo verification, and empirical audit of all modules.
- [x] `default_cache_dir()` `XDG_CACHE_HOME` fallback and CLI `--cache-dir` / `--refresh` forwarding.
- [x] Deterministic `strict` scoring, `select_top_k` boundary policies, explicit `tie_policy` / `missing_policy` / `duplicate_fips` / `hrsa_missing_policy`, `legacy` mode preservation, and NaN-safe `state_summary`.

## Open Code Audit Items (Prioritized)
1. **High — `models.py` (`train_baseline`):** `LogisticRegression(class_weight="balanced")` induces systematic positive calibration bias (`+0.047` on default synthetic community) without post-hoc recalibration; separate diagnostic `calibration_table` from actual Platt/isotonic recalibration and update docstrings/reports honestly.
2. **Medium — `metrics.py` (`provider_ratios`, `shortage_score`):** Zero/missing `population` can produce `inf`/`NaN` in `providers_per_10k`; `shortage_score` rounds to 1 decimal before sorting (row-order tie-breaking); `care_gap_rates` drops unobserved categorical levels or small-$n$ flags.
3. **Medium — `io.py` (`load_community_csv`):** Missing `NaN` check on `preventive_care_uptake` before `set(...unique()) <= {0, 1}`; non-positive `population` or `travel_minutes < 0` not validated; missing values in optional columns (`age`, `sex`, etc.) when column exists with partial `NaN`s are not filled by defaults.
4. **Medium — `fairness.py` (`subgroup_metrics`):** Missing `NaN` group handling (`groupby` drops `NaN` silently), small-$n$ confidence intervals, and calibration/AUC edge cases.
5. **Low/Approval-gated — Packaging, Docs & CI:** Reconcile version (`0.3.1` vs `0.3.0`), fix `accesskit[app]`/`accesskit[viz]` -> `accesskit-health[...]` in `README.md`/`docs/usage.md`/`app.py`/`cli.py`, harmonize county counts (`2,956` vs `2,957` vs `~3,100`), add GitHub Actions pytest CI workflow.

## Phase 2–6 Research Roadmap
- **Phase 2:** Literature search (50–100 verified papers) + competitor audit -> `reports/literature.csv`, `reports/competitors.csv`, `reports/NOVELTY.md`.
- **Phase 3:** Fix `docs/research/VALIDATION_PROTOCOL.md` before live public data experiments; snapshot CDC PLACES, HRSA HPSA (and ACS if needed) with SHA-256 manifests; Module A baseline comparison.
- **Phase 4:** Module B uncertainty & selection-stability simulation (synthetic ground truth + real data sensitivity).
- **Phase 5:** Module C independent external/temporal/spatial validation; Module D spatial accessibility (2SFCA/E2SFCA if supply/demand/travel inputs qualify).
- **Phase 6:** Module E constrained scenario allocation (only after A–C pass); Module F release-candidate verification & manuscript drafts.
