# Contributing to accesskit

Contributions welcome — bug reports, documentation, new access
measures, model baselines, and fairness checks especially.

## Development setup

```bash
git clone <repo-url>
cd accesskit
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
accesskit demo
```

## Guidelines

- **No real patient or provider data, ever.** Examples and tests must
  use the synthetic generator or clearly simulated fixtures.
- Keep dependencies minimal (numpy, pandas, scikit-learn).
- New measures should document their definition and weights openly.
- Add tests; keep the suite fast (< 1 minute).
