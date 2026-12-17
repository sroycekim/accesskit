# AccessKit Research Roadmap

## Phase Progression & Verification Status

| Phase | Scope | Status | Primary Evidence |
|---|---|---|---|
| **Phase 1** | External workspace isolation, full codebase & statistical audit, TDD regression tests, `strict`/`legacy` scoring, CLI cache forwarding | **Completed** | Commits `93c757f`, `0323bfe`, `d8ee4e7` |
| **Phase 2** | Systematic literature search (161 deduplicated records; 140 included across 7 clusters) & competitor matrix (9 tools verified) | **Completed** | External `reports/literature.csv`, `competitors.csv`, `NOVELTY.md` |
| **Phase 3a** | Calibration bias fix (`models.py`), `metrics`/`io`/`fairness` guards, Socrata `$offset` pagination, PLACES 95% CI & HRSA detailed loaders | **Completed** | Commit `1e00695` |
| **Phase 3b** | Pre-registered `VALIDATION_PROTOCOL.md` locked before live data download; 6 frozen public snapshots with SHA-256 manifest | **Completed** | Commit `49b0ecb`, external `data/raw/MANIFEST.json` |
| **Phase 4** | Empirical Bayes shrinkage & Monte Carlo rank-stability engine (`uncertainty.py`); Modules A–B benchmark on 2,956 U.S. counties | **Completed** | Commit `416bd28`, external `runs/modules_ab/` |
| **Phase 5** | External capture + BH-FDR, temporal transfer, LOSO/spatial-block CV (`validation.py`), 2SFCA/E2SFCA + border effects (`spatial.py`); Modules C–D benchmarks | **Completed** | Commit `0cc6953`, external `runs/modules_cd/` |
| **Phase 6** | Constrained/robust MILP allocation (`allocation.py`), >=95% core module coverage (97% total), clean wheel build, JOSS & empirical manuscript drafts | **Completed (Local)** | Commits `941c44f`, `dd751ba`, and Stage 6c commit |

## Pending Approval-Gated Items
- Reconciling version discrepancy (`pyproject.toml` `0.3.1` vs `__init__.py` / `CITATION.cff` / `README.md` `0.3.0`) and fixing `accesskit[app]`/`accesskit[viz]` package extra names across docs before any release.
- Remote `git push`, GitHub PR/release creation, PyPI publication, or journal submission (strictly held for explicit user authorization).
