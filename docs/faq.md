# FAQ

**Do I need an API key?**
For CDC PLACES and HRSA, no. For Census ACS, yes — the Census API
now requires a free key (https://api.census.gov/data/key_signup.html);
set it as `CENSUS_API_KEY`.

**Do I need my own data to start?**
No. `accesskit county --state CA` analyzes real public county data,
and `accesskit demo` runs the full pipeline on synthetic data.

**Where does my data go?**
Nowhere. accesskit runs locally, downloads only the public datasets
you ask for, and caches them in `~/.cache/accesskit`. Uploaded CSVs
in the web app stay on your machine.

**Why is the first HRSA fetch slow?**
HRSA publishes one national CSV (~50 MB). It is downloaded once,
cached, and filtered to your state; later runs reuse the cache.
Delete `~/.cache/accesskit` or pass `refresh=True` in Python to
update it.

**What is the access burden score? Is it official?**
A transparent within-state percentile composite for prioritizing
where to look first (see [methods.md](methods.md)). It is not an
official designation; HRSA HPSA is the federal designation system,
and accesskit reports it alongside.

**Can I use this for my county / health department / nonprofit?**
Yes — that is the point. MIT license, no fees, no account. Please
cite it (see `CITATION.cff`) and validate locally before decisions.

**Can I analyze census tracts or ZIP codes instead of counties?**
The public loaders are county-level. The synthetic/CSV pipeline
works for any small areas you define in `areas.csv` — tracts, ZIPs,
neighborhoods — as long as residents join to them by `area_id`.

**My CSVs are missing some columns. Will it still run?**
Only a few columns are required; the rest get documented neutral
defaults (see [data-schema.md](data-schema.md)). Defaults can bias
results, so supply real values where you can.

**Is the synthetic data real people?**
No. It is simulated from documented assumptions with a fixed seed,
for teaching and testing. The bundled California sample *is* real
public CDC PLACES data, included for offline exploration.

**Does accesskit work outside the U.S.?**
The public loaders are U.S.-specific (CDC, HRSA, Census). The
metrics, models, and CSV pipeline are geography-agnostic.

**How do I launch the interactive web observatory locally?**
Install with `pip install "accesskit-health[web]"` and run `accesskit-health web` (or `uvx --from "accesskit-health[web]" accesskit-health web` with zero setup). It starts locally on `http://127.0.0.1:8509` and opens your browser automatically.

**Why is the Python package imported as `import accesskit_health`?**
Starting in `v0.5.0`, the internal Python package matches the PyPI distribution name `accesskit-health` (`import accesskit_health`) to guarantee zero import collision with the unrelated Rust/UI screen-reader project `AccessKit` (`pip install accesskit`).

**How do I cite accesskit-health?**
See `CITATION.cff`, or use GitHub's "Cite this repository" button
once published.
