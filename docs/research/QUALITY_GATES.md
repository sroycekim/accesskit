# AccessKit Quality Gates (10/10 Target Tracker)

Status is recorded strictly from verified evidence; no criterion is marked `PASS` without direct empirical execution.

| Criterion | Status | Current Evidence & Gaps | Verification Command |
|---|---|---|---|
| 1. Usability | `PARTIAL` | Offline synthetic `accesskit demo` runs end-to-end; `--cache-dir` and `--refresh` added. Packaging/docs still have mismatched extras (`accesskit[app]` vs `accesskit-health[app]`) and version drift (`0.3.1` vs `0.3.0`), pending release decision. | `accesskit demo --residents 1000 --seed 42 --out <dir>` |
| 2. Novelty | `UNVERIFIED` | Systematic literature search (50–100 papers) and competitor matrix (CI*Rank, CHR&R, PySAL access, 2SFCA tools) scheduled for Phase 2. | Pending `reports/literature.csv`, `reports/competitors.csv`, `reports/NOVELTY.md` |
| 3. Reproducibility | `PARTIAL` | Deterministic synthetic seed, `strict` row-order invariance, and `legacy` mode implemented. Live public data snapshots, SHA-256 manifests, and lockfile pending Phase 3. | `pytest -v tests/test_audit_regressions.py` |
| 4. Statistical Rigor | `PARTIAL` | Fixed pre-rounding distortion, implicit row-order tie-breaking, HRSA zero-imputation, zero-pop `inf`, and `state_summary` weighted-mean denominator bug. Open: `models.py` logistic miscalibration (`class_weight="balanced"`), `metrics.py` zero-pop/pre-rounding, Monte Carlo & external validation (Modules B–C). | `pytest -v tests/test_audit_regressions.py` |
| 5. Technical Quality | `PARTIAL` | `24 passed, 2 skipped` (optional `streamlit`/`plotly` not installed); overall line coverage `78%` (`public_data.py` 66%, `cli.py` 67%). Target: >=95% core coverage and CI workflow. | `pytest -v --cov=accesskit --cov-report=term-missing` |
| 6. Decision Value | `UNVERIFIED` | `select_top_k` boundary policies implemented. Top-$K$ ($K=50, 100$, top 10%) Jaccard stability, turnover, external capture, and runtime benchmarks pending Modules A–C. | Pending Phase 3–4 benchmark scripts |
| 7. Paper Competitiveness | `UNVERIFIED` | Literature synthesis, ablation results, publication figures, limitations, and contributor/AI-disclosure drafts pending Phases 2–6. | Pending Phase 2–6 deliverables |
| 8. External Impact | `UNVERIFIED` | Not yet published/released or independently reproduced; no download/adoption claims made. | Tracked only with verifiable external evidence |
