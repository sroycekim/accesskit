"""Mocked tests for one-click federal public-data loaders and CLI integration."""

from __future__ import annotations

import pandas as pd

import accesskit_health.public_data as pdmod
from accesskit_health import (
    cli,
    fetch_all_public_data,
    fetch_chrr,
    fetch_hrsa_multidiscipline,
    fetch_places_panel,
)


def _write_mock_downloads(dest_map: dict[str, str]):
    def _fake_download(url: str, dest, timeout: int = 300):
        for key, csv_text in dest_map.items():
            if key in url or key in str(dest):
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(csv_text, encoding="utf-8")
                return dest
        raise AssertionError(f"Unexpected download URL: {url}")

    return _fake_download


def test_fetch_places_panel_and_cache_hit(monkeypatch, tmp_path):
    gis_csv = (
        "countyfips,stateabbr,countyname,totalpopulation,access2_crudeprev,access2_crude95ci,checkup_crudeprev,diabetes_crudeprev,ghlth_crudeprev\n"
        '06001,CA,Alameda,1600000,8.2,"(7.1, 9.4)",72.0,9.1,13.5\n'
        '06000,CA,California State,39000000,9.0,"(8.5, 9.5)",70.0,10.0,14.0\n'
    )
    gis_2020 = (
        "countyfips,stateabbr,countyname,totalpopulation,access2_crudeprev,access2_crude95ci,checkup_crudeprev,diabetes_crudeprev\n"
        '06001,CA,Alameda,1590000,8.9,"(7.5, 10.3)",71.0,9.0\n'
    )
    monkeypatch.setattr(
        pdmod,
        "_download_file",
        _write_mock_downloads({
            "mssc-ksj7": gis_2020,
            "kmvs-jkvx": gis_csv,
            "xyst-f73f": gis_csv,
            "7cmc-7y5g": gis_csv,
        }),
    )

    sample_ci = pd.DataFrame({
        "county_fips": ["06001"],
        "county": ["Alameda"],
        "state": ["CA"],
        "population": [1650000],
        "access2_pct": [7.5],
        "access2_ci_low": [6.5],
        "access2_ci_high": [8.6],
        "checkup_pct": [74.0],
        "diabetes_pct": [9.4],
        "ghlth_pct": [12.8],
        "lacktrpt_pct": [4.2],
        "foodinsecu_pct": [8.1],
        "housinsecu_pct": [7.0],
        "disability_pct": [19.0],
    })
    monkeypatch.setattr(pdmod, "fetch_places", lambda *a, **k: sample_ci.copy())

    panel = fetch_places_panel(cache_dir=tmp_path)
    assert sorted(panel["brfss_year"].unique().tolist()) == [2018, 2019, 2020, 2021, 2022, 2023]
    assert len(panel) == 6
    assert abs(float(panel.iloc[0]["access2_ci_low"]) - 7.5) < 1e-6

    # Second call hits cached CSV without re-downloading
    monkeypatch.setattr(pdmod, "_download_file", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should hit cache")))
    cached = fetch_places_panel(cache_dir=tmp_path)
    assert len(cached) == 6


def test_fetch_hrsa_multidiscipline_and_chrr_and_all(monkeypatch, tmp_path):
    hpsa_csv = (
        "HPSA Status,HPSA Score,State and County Federal Information Processing Standard Code\n"
        "Designated,18,06001\n"
        "Withdrawn,22,06001\n"
    )
    mua_csv = (
        "MUA/P Status Description,IMU Score,State and County Federal Information Processing Standard Code\n"
        "Designated,51.2,06001\n"
    )
    chrr_25 = (
        "fipscode,v001_rawvalue,v004_rawvalue,v005_rawvalue,v023_rawvalue,v024_rawvalue,v050_rawvalue,v051_rawvalue,v058_rawvalue,v060_rawvalue,v062_rawvalue,v063_rawvalue,v067_rawvalue,v085_rawvalue,v088_rawvalue,v131_rawvalue,v133_rawvalue,v136_rawvalue,v147_rawvalue,v155_rawvalue,v166_rawvalue\n"
        "fipscode,v001_rawvalue,v004_rawvalue,v005_rawvalue,v023_rawvalue,v024_rawvalue,v050_rawvalue,v051_rawvalue,v058_rawvalue,v060_rawvalue,v062_rawvalue,v063_rawvalue,v067_rawvalue,v085_rawvalue,v088_rawvalue,v131_rawvalue,v133_rawvalue,v136_rawvalue,v147_rawvalue,v155_rawvalue,v166_rawvalue\n"
        "06001,6200,0.0008,2400,0.04,0.12,0.45,1650000,0.05,0.09,0.002,112000,0.65,0.06,0.0007,0.001,8.5,0.22,82.1,0.55,0.92\n"
        "06000,5900,0.0007,2600,0.05,0.14,0.43,39000000,0.06,0.10,0.002,95000,0.70,0.07,0.0006,0.001,8.2,0.24,80.5,0.51,0.90\n"
    )
    chrr_24 = (
        "fipscode,v001_rawvalue,v005_rawvalue,v085_rawvalue,v166_rawvalue\n"
        "fipscode,v001_rawvalue,v005_rawvalue,v085_rawvalue,v166_rawvalue\n"
        "06001,6400,2550,0.07,0.90\n"
    )

    monkeypatch.setattr(
        pdmod,
        "_download_file",
        _write_mock_downloads({
            "BCD_HPSA_FCT_DET_PC": hpsa_csv,
            "BCD_HPSA_FCT_DET_MH": hpsa_csv,
            "BCD_HPSA_FCT_DET_DH": hpsa_csv,
            "MUA_DET": mua_csv,
            "analytic_data2025": chrr_25,
            "analytic_data2024": chrr_24,
        }),
    )

    hm = fetch_hrsa_multidiscipline(cache_dir=tmp_path)
    assert len(hm) == 1
    assert hm.iloc[0]["compound_shortage_disciplines"] == 4
    assert hm.iloc[0]["mua_designated"] == 1
    assert hm.iloc[0]["compound_shortage_index"] > 0

    chrr = fetch_chrr(cache_dir=tmp_path)
    assert len(chrr) == 1
    assert abs(float(chrr.iloc[0]["broadband_pct"]) - 92.0) < 1e-6
    assert abs(float(chrr.iloc[0]["pcp_rate_per100k"]) - 80.0) < 1e-6
    assert abs(float(chrr.iloc[0]["delta_preventable_hosp"]) - (-150.0)) < 1e-6

    # Verify fetch_all_public_data & CLI `accesskit fetch all`
    sample_ci = pd.DataFrame({"county_fips": ["06001"], "county": ["Alameda"], "state": ["CA"]})
    monkeypatch.setattr(pdmod, "fetch_places", lambda *a, **k: sample_ci)
    monkeypatch.setattr(pdmod, "fetch_hrsa_hpsa", lambda *a, **k: pd.DataFrame({"county_fips": ["06001"]}))
    monkeypatch.setattr(pdmod, "fetch_places_panel", lambda *a, **k: pd.DataFrame({"county_fips": ["06001"]}))

    bundle = fetch_all_public_data(cache_dir=tmp_path)
    assert set(bundle.keys()) == {"places", "hrsa", "places_panel", "hrsa_multi", "chrr"}

    assert cli.main(["fetch", "all", "--cache-dir", str(tmp_path)]) == 0
    assert cli.main(["fetch", "chrr", "--cache-dir", str(tmp_path), "--out", str(tmp_path / "out_chrr.csv")]) == 0
