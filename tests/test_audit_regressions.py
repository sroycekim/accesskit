"""Regression tests for audit findings (cache paths, CLI forwarding, and scoring rigor)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def test_default_cache_dir_priority(monkeypatch, tmp_path):
    from accesskit.public_data import default_cache_dir

    acc = tmp_path / "acc_cache"
    xdg = tmp_path / "xdg_cache"

    monkeypatch.setenv("ACCESSKIT_CACHE", str(acc))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    assert default_cache_dir() == acc

    monkeypatch.delenv("ACCESSKIT_CACHE", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    assert default_cache_dir() == xdg / "accesskit"

    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    assert default_cache_dir() == Path.home() / ".cache" / "accesskit"


def test_cli_forwards_cache_dir_and_refresh(monkeypatch, tmp_path):
    import accesskit.public_data as pdmod
    from accesskit.cli import main

    calls: list[tuple[str, tuple, dict]] = []

    sample_places = pd.DataFrame([
        {
            "county_fips": "06001",
            "county": "Alpha",
            "state": "CA",
            "population": 100_000,
            "population_18plus": 80_000,
            "latitude": 37.5,
            "longitude": -121.9,
            "access2_pct": 8.0,
            "lacktrpt_pct": 5.0,
            "foodinsecu_pct": 10.0,
            "ghlth_pct": 12.0,
            "checkup_pct": 74.0,
        },
        {
            "county_fips": "06003",
            "county": "Beta",
            "state": "CA",
            "population": 50_000,
            "population_18plus": 40_000,
            "latitude": 38.5,
            "longitude": -120.0,
            "access2_pct": 12.0,
            "lacktrpt_pct": 8.0,
            "foodinsecu_pct": 14.0,
            "ghlth_pct": 16.0,
            "checkup_pct": 70.0,
        },
    ])
    sample_hrsa = pd.DataFrame([
        {
            "county_fips": "06001",
            "county": "Alpha",
            "n_hpsa_designations": 1,
            "max_hpsa_score": 14.0,
            "mean_hpsa_score": 14.0,
            "hpsa_designation_population": 10_000.0,
        },
    ])

    def fake_fetch_places(state="all", *args, **kwargs):
        calls.append(("fetch_places", (state,), kwargs))
        return sample_places.copy()

    def fake_fetch_hrsa(state="all", *args, **kwargs):
        calls.append(("fetch_hrsa_hpsa", (state,), kwargs))
        return sample_hrsa.copy()

    monkeypatch.setattr(pdmod, "fetch_places", fake_fetch_places)
    monkeypatch.setattr(pdmod, "fetch_hrsa_hpsa", fake_fetch_hrsa)

    cache_dir = tmp_path / "ext_cache"

    assert main([
        "fetch", "places", "--state", "CA",
        "--cache-dir", str(cache_dir), "--refresh",
        "--out", str(tmp_path / "places.csv"),
    ]) == 0
    assert calls[-1] == ("fetch_places", ("CA",), {"cache_dir": str(cache_dir), "refresh": True})

    assert main([
        "fetch", "hrsa", "--state", "CA",
        "--cache-dir", str(cache_dir), "--refresh",
        "--out", str(tmp_path / "hrsa.csv"),
    ]) == 0
    assert calls[-1] == ("fetch_hrsa_hpsa", ("CA",), {"cache_dir": str(cache_dir), "refresh": True})

    assert main([
        "county", "--state", "CA",
        "--cache-dir", str(cache_dir), "--refresh",
        "--out", str(tmp_path / "county_ca"),
    ]) == 0
    assert calls[-2] == ("fetch_places", ("CA",), {"cache_dir": str(cache_dir), "refresh": True})
    assert calls[-1] == ("fetch_hrsa_hpsa", ("CA",), {"cache_dir": str(cache_dir), "refresh": True})

    assert main([
        "national",
        "--cache-dir", str(cache_dir), "--refresh",
        "--out", str(tmp_path / "nat"),
    ]) == 0
    assert calls[-2] == ("fetch_places", ("all",), {"cache_dir": str(cache_dir), "refresh": True})
    assert calls[-1] == ("fetch_hrsa_hpsa", ("all",), {"cache_dir": str(cache_dir), "refresh": True})
