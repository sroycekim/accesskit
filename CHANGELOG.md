# Changelog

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
