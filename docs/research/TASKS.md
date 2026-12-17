# AccessKit Research & Engineering Task Backlog

## Completed in Phase 1–6 (Local Branch `research/accesskit-audit-20261216`)
- [x] External SSD workspace isolation, Python 3.12 env, full code & statistical audit.
- [x] Cache priority (`ACCESSKIT_CACHE` -> `XDG_CACHE_HOME` -> `~/.cache`) & CLI `--cache-dir`/`--refresh`.
- [x] `strict` vs `legacy` scoring, explicit `tie_policy` / `missing_policy` / `duplicate_fips` / `hrsa_missing_policy`, `select_top_k`, and NaN-safe `state_summary`.
- [x] Literature search (161 records, 140 included) & live competitor audit (9 tools).
- [x] Model calibration fix (`class_weight=None`, `CalibratedClassifierCV`, ECE), `metrics`/`io`/`fairness` guards, Socrata `$offset` pagination, PLACES 95% CI & detailed HRSA loaders.
- [x] Pre-registered `VALIDATION_PROTOCOL.md` & frozen 2024/2025 snapshots with SHA-256 manifest.
- [x] Modules A–E implementation & real-data validation (`uncertainty.py`, `validation.py`, `spatial.py`, `allocation.py`).
- [x] 97% total / 95%–100% core computation module coverage, local CI workflow, clean-venv wheel verification, and JOSS + empirical manuscript drafts.

## Remaining User-Approval-Gated Tasks
1. **Packaging/Metadata Alignment:** Reconcile `pyproject.toml` (`0.3.1`) vs `__init__.py` / `CITATION.cff` / `README.md` (`0.3.0`), fix `accesskit[app]`/`accesskit[viz]` doc references -> `accesskit-health[...]`, and harmonize county-count notes (`2,956` in CDC PLACES 2025 excluding national `US` summary row).
2. **External Release / Publication:** Merge to `main`, push to GitHub, publish release/PyPI, mint Zenodo DOI, or submit JOSS/empirical manuscripts only upon explicit user approval.
3. **Optional Extras & Cross-OS CI:** Run optional `[app,maps]` (`streamlit`, `plotly`) tests and verify Linux/Windows runners once CI is pushed.
