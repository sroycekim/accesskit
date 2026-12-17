# Changelog

## 0.5.3 — 2026-12-17
- **Intuitive Selected-County Map Highlight Overlay (`app.js`, `report.js`)**:
  - Added a crisp non-interactive 3-layer selected-county highlight overlay across
    **Explorer**, **Spatial 2SFCA**, and **Allocation** maps — combining a bright
    white county polygon boundary with translucent tint (preserving underlying burden
    color), a centroid target halo ring, and an annotated `"County, ST"` pin label
    while keeping all neighboring county boundaries sharp.
- **Map Zoom & Pan Framing Preservation (`app.js`)**:
  - Added `preserveCurrentGeoView()` + `uirevision` tracking so clicking or searching
    another county within the same national or single-state scope preserves user
    zoom/pan framing until **Reset View** is clicked.
- **Print A4 Highlight Callouts (`report.js`)**:
  - Updated `rethemeTrace()` so **Print A4** reports render crisp dark
    selected-county borders and target callouts (`#0f172a` in Monochrome B&W,
    `#b91c1c` in Editorial Color) on white paper.

## 0.5.2 — 2026-12-17
- **Full Cross-Section State & County Synchronization (`app.js`)**:
  - Unified `#global-scope`, command-bar `#picker-state`, Explorer treemap state
    clicks, Focus Bar `Filter Scope`, and Spatial 2SFCA `#sp-state` through one
    canonical `applyStateScope()` pipeline so switching a State anywhere immediately
    switches Explorer maps, histograms, Uncertainty, Spatial 2SFCA cross-border
    maps, Forecast, and Allocation to that state.
  - Added 1.2° cross-border Mercator framing on Spatial 2SFCA state views and
    automatic budget slider clamping on single-state Allocation views.

## 0.5.1 — 2026-12-17
- **Interactive Map Zoom/Pan Restored (`index.html`, `app.js`)**:
  Re-enabled drag-panning (`dragmode: "pan"`), scroll-wheel zoom (`scrollZoom: true`),
  and explicit `+` / `−` / `Reset View` zoom controls on Explorer, Spatial 2SFCA,
  and Allocation maps.
- **Unified UI Chrome Palette (`styles.css`)**:
  Removed multi-color rainbow KPI card top borders, gradient brand text, and
  multi-hue chrome accents so the workspace shell uses one clean unified accent
  while keeping all Plotly visualizations vivid.
- **PHI Local-Only Policy Highlight & Official Links Hub (`index.html`, `app.js`)**:
  Added a prominent public-vs-PHI local privacy banner with live host detection
  (`LOCAL SESSION` vs. `REMOTE HOST`) in CSV & Risk Lab and Guide & Glossary, plus
  clickable official repository, PyPI, documentation, schema, and install links.

## 0.5.0 — 2026-12-17
- **Collision-Free Package Namespace (`src/accesskit_health/`)**:
  Renamed the importable Python package from `accesskit` to `accesskit_health`
  (`import accesskit_health`) to eliminate top-level module collision with the
  unrelated PyPI `accesskit` Rust UI accessibility bindings while keeping the
  PyPI distribution name `accesskit-health`.
- **One-Command Local Launch & Install Options**:
  Added `accesskit-health web` (plus `--no-browser`, `--host`, `--port`,
  `--cache-dir` and `server.py --open`), a lightweight `[web]` optional extra,
  a repo `Dockerfile`, and full option-by-option local install & launch guides
  in `README.md`, `docs/usage.md`, and `docs/faq.md`.
- **Global County Search, Cascading Picker & Cross-Tab Sync (`accesskit_health.server` UI)**:
  Replaced the single-state filter input with a cascading **State + County**
  dropdown pair, a live nationwide **County / FIPS autocomplete search** with an
  explicit **Search** button, a persistent **Focused County** quick-action strip,
  cross-tab county & state synchronization (including auto-switching single-state
  scope and Spatial 2SFCA border state), and clickable county inspection across
  all maps, scatter/bar charts, and new interactive tables in Uncertainty, Spatial,
  and Allocation tabs.

## 0.4.3 — 2026-12-17
- Added a publication-grade **A4 Editorial Print Report** builder
  (`src/accesskit/static/report.js` + `@media print` A4 stylesheet) accessible
  via the top-bar **Print A4** control across every analytical workspace as well
  as a combined **Executive Dossier** mode.
- Supports both **Monochrome B&W** (default grayscale + distinct line/hatch
  encodings for laser printing) and **Editorial Color** on crisp white A4 paper,
  rendering 2x-resolution vector snapshots (`Plotly.toImage`) of every live
  chart, map, KPI grid, action playbook, and top priority county table.

## 0.4.2 — 2026-12-17
- Standalone web observatory UX improvements (`accesskit.server` static UI):
  disabled accidental scroll-wheel zoom on Plotly county choropleths and added
  explicit **Reset View** buttons across Explorer, Spatial 2SFCA, and Allocation
  maps; added a synced searchable dropdown **County Picker**; restored crisp
  X/Y axis labels across all charts and contextual explanations on single-state
  Access Burden Distribution histograms; added a delayed hover-explanation
  engine with a **Hints: ON/OFF** toggle; built a searchable 20-term **Guide &
  Glossary** tab; removed the top-left SVG emblem; and added clear author /
  MIT / PyPI package attribution.

## 0.4.1 — 2026-12-16
- One-click multi-agency federal data loaders (`accesskit.public_data`):
  added `fetch_places_panel` (6-wave CDC PLACES longitudinal panel, 2020–2025),
  `fetch_hrsa_multidiscipline` (Primary Care, Mental Health, Dental HPSAs + MUA/P),
  `fetch_chrr` (County Health Rankings & Roadmaps 2024–2025 20 indicators + YoY deltas),
  and `fetch_all_public_data` (unified all-in-one loader), plus `accesskit fetch all|panel|hrsa-multi|chrr`
  CLI commands and automatic download integration in both `accesskit.server` and `app.py`.

## 0.4.0 — 2026-12-16
- Statistical rigor & deterministic ranking (`accesskit.public_data`):
  `county_access_table` and `national_access_table` default to
  `scoring_mode="strict"` (unrounded `access_burden_score_raw` sorting,
  explicit `tie_policy` options `fips`/`min`/`average`/`dense`,
  `missing_policy` controls, `duplicate_fips="error"`, `NaN` for
  non-positive population, `hrsa_matched` separation, and `national_rank`
  populated only for `state="all"`), while preserving `scoring_mode="legacy"`
  for v0.3.0 reproduction. Added `select_top_k` boundary policies and
  NaN-safe `state_summary`.
- Public-data loaders & CLI (`accesskit.public_data`, `accesskit.cli`):
  Socrata `$offset` pagination, `fetch_places(..., include_ci=True)` for
  published 95% confidence limits, `fetch_hrsa_hpsa(..., detailed=True)`
  for deduplicated `HPSA ID` / type / shortage FTE counts,
  `XDG_CACHE_HOME` fallback, CLI `--cache-dir` / `--refresh` forwarding,
  and `is_synthetic` summary flag.
- Uncertainty, validation, spatial, allocation, & forecasting modules:
  added `accesskit.uncertainty` (Empirical Bayes shrinkage & Monte Carlo
  rank stability), `accesskit.validation` (external capture, BH-FDR,
  zero-leakage LOSO & spatial-block CV), `accesskit.spatial` (2SFCA,
  E2SFCA, border-effect diagnostics), `accesskit.allocation` (exact &
  uncertainty-penalized MILP scenarios), and `accesskit.forecast`
  (1/2/5/10-year damped Empirical-Bayes trajectory forecasting,
  walk-forward backtesting, exact additive driver attribution, hold-out
  `HistGradientBoosting` permutation XAI, and action playbooks).
- Standalone web observatory & refreshed Streamlit workbench:
  added `accesskit.server` (`python -m accesskit.server`) with a
  custom Starlette + Plotly.js Bento interface and expanded `app.py` to
  seven workspaces.
- Calibration & validation fixes (`models`, `metrics`, `io`, `fairness`):
  unbiased default `class_weight=None` + `CalibratedClassifierCV` & ECE,
  zero-population guards in `provider_ratios`/`shortage_score`, stricter
  CSV validation, and preserved `"(missing)"` subgroup evaluation.
- Aligned package version to `0.4.0`, fixed `accesskit-health[...]`
  extra references across docs/CLI/app, and harmonized CDC PLACES 2025
  county count (`2,956` counties excluding national `US` row).

## 0.3.0 — 2026-12-16
- National scale: `accesskit national` (alias `county --state all`)
  ranks all 2,956 counties in CDC PLACES 2025 (48 states + DC;
  KY/PA absent from source) joined with HRSA HPSA, with national
  percentiles/ranks, population-weighted state summary, distribution
  stats, CSVs, and a full Markdown report. Downloads cached in
  `~/.cache/accesskit`; cached run takes seconds.
- Map visualizations (`accesskit.maps`): dark-mode national hero map
  (glowing population-sized county centroids, custom perceptual
  colormap, AK/HI insets, annotated extremes), equal-area state
  tile-grid cartogram, measure small multiples, and an interactive
  plotly county choropleth HTML (`[maps]` extra).
- `fetch_places` / `fetch_hrsa_hpsa` accept `--state all`;
  `national_access_table()` and `state_summary()` Python API.
- PyPI distribution name is `accesskit-health`.

## 0.2.0 — 2026-12-16
- Real public-data loaders: CDC PLACES and HRSA HPSA (no API key),
  Census ACS (free API key), bundled offline California sample.
- `accesskit county --state XX` end-to-end real county report;
  `accesskit fetch places|hrsa|acs` raw public tables.
- Streamlit web app (`app.py`, `accesskit[app]` extra): synthetic,
  CSV upload, and real county modes for non-coders.
- Matplotlib charts in all reports (travel burden, shortage,
  care gaps, calibration, county rankings).
- Docs: usage guide, data schema, methods note, FAQ.

## 0.1.0 — 2026-12-16
- Initial release: synthetic community generator, provider ratios,
  travel burden, shortage scoring, care-gap rates, calibrated
  missed-care models, subgroup fairness, one-command demo/analyze.
