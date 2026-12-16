# Changelog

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
