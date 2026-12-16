# GitHub repository metadata (prep — apply after creating the repo)

## Repository name

`accesskit` (check availability under the owner account at creation;
fallbacks: `accesskit-health`, `careaccesskit` — both were available
on PyPI as of 2026-12-16, while plain `accesskit` was already taken
on PyPI, so the PyPI distribution name will likely need a fallback
even if the GitHub repo keeps `accesskit`.)

## Description (About box, ≤350 chars)

Open-source healthcare-access analytics: provider shortages, travel
burden, and preventive-care gaps for any U.S. state — CDC PLACES +
HRSA shortage areas to a charted report in one command. No API key,
no data prep. Synthetic data, calibrated models, fairness checks.

## Website

Link to the README docs section, or a future docs site / Streamlit
demo URL once deployed.

## Topics

healthcare, public-health, health-equity, access-to-care,
healthcare-access, shortage-areas, preventive-care, care-gaps,
predictive-modeling, synthetic-data, cdc-places, hrsa, census-acs,
streamlit, python

## Social preview text (for the 1280×640 preview image)

accesskit
Healthcare-access analytics for public benefit
Provider shortages · travel burden · preventive-care gaps
One command. Real public data. No API key.

Suggested image: `assets/county_access_burden.png` chart on a clean
background with the title text above (Settings → General → Social
preview).

## Other settings checklist

- [ ] Enable Issues; add labels: bug, enhancement, data-source,
      documentation, good first issue
- [ ] Enable Discussions (Q&A for public-health users)
- [ ] About → check "Releases" and "Packages" once published
- [ ] Replace `REPLACE-ME` in README badges and `pyproject.toml`
      Homepage with the real owner/repo
- [ ] Add CI workflow (pytest on push) so the CI badge goes live
- [ ] Verify CITATION.cff renders the "Cite this repository" button
- [ ] Pin the repo on the owner profile; add ORCID work entry after
      first release
