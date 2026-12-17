"""ASGI contract tests for accesskit_health.server standalone web backend."""

from __future__ import annotations

import asyncio
import json

import pandas as pd

import accesskit_health.public_data as pdmod
from accesskit_health.server import DataStore, _clean, create_app


async def _asgi_call(app, method: str, path: str, *, query: str = "", body: bytes = b"", headers: list[tuple[bytes, bytes]] | None = None):
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query.encode("ascii"),
        "headers": headers or [],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8509),
    }
    sent_body = False
    disconnect_ev = asyncio.Event()
    chunks: list[bytes] = []
    status = 500
    resp_headers: dict[str, str] = {}

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnect_ev.wait()
        return {"type": "http.disconnect"}

    async def send(msg):
        nonlocal status, resp_headers
        if msg["type"] == "http.response.start":
            status = msg["status"]
            resp_headers = {k.decode("latin1").lower(): v.decode("latin1") for k, v in msg.get("headers", [])}
        elif msg["type"] == "http.response.body":
            chunks.append(msg.get("body", b""))
            if not msg.get("more_body", False):
                disconnect_ev.set()

    await app(scope, receive, send)
    disconnect_ev.set()
    return status, resp_headers, b"".join(chunks)


def test_clean_json_sanitizer():
    obj = {"a": float("nan"), "b": float("inf"), "c": pd.Series([1, 2, float("nan")])}
    cleaned = _clean(obj)
    assert cleaned == {"a": None, "b": None, "c": [1, 2, None]}


def test_server_endpoints_end_to_end(monkeypatch, tmp_path):
    sample = pdmod.load_sample_counties().copy()
    sample["access2_ci_low"] = (sample["access2_pct"] - 1.2).clip(0, 100)
    sample["access2_ci_high"] = (sample["access2_pct"] + 1.2).clip(0, 100)
    sample["lacktrpt_ci_low"] = (sample["lacktrpt_pct"] - 1.0).clip(0, 100)
    sample["lacktrpt_ci_high"] = (sample["lacktrpt_pct"] + 1.0).clip(0, 100)
    sample["foodinsecu_ci_low"] = (sample["foodinsecu_pct"] - 1.0).clip(0, 100)
    sample["foodinsecu_ci_high"] = (sample["foodinsecu_pct"] + 1.0).clip(0, 100)
    sample["ghlth_ci_low"] = (sample["ghlth_pct"] - 1.0).clip(0, 100)
    sample["ghlth_ci_high"] = (sample["ghlth_pct"] + 1.0).clip(0, 100)
    sample["diabetes_pct"] = 10.5
    sample["checkup_pct"] = 74.0

    hrsa_stub = pd.DataFrame(
        {
            "county_fips": sample["county_fips"].iloc[:5],
            "county": sample["county"].iloc[:5],
            "n_hpsa_designations": [2, 1, 3, 1, 2],
            "max_hpsa_score": [18.0, 14.0, 20.0, 12.0, 16.0],
            "mean_hpsa_score": [15.0, 14.0, 18.0, 12.0, 15.0],
            "hpsa_designation_population": [50000, 30000, 60000, 25000, 40000],
            "n_unique_hpsa_ids": [2, 1, 2, 1, 1],
            "n_geographic_hpsa": [1, 1, 1, 0, 1],
            "n_population_hpsa": [1, 0, 1, 1, 0],
            "n_facility_hpsa": [0, 0, 0, 0, 0],
            "total_hpsa_shortage_fte": [3.0, 1.5, 4.0, 1.0, 2.0],
            "total_underserved_population": [25000, 15000, 30000, 12000, 20000],
        }
    )

    monkeypatch.setattr(pdmod, "fetch_places", lambda *a, **k: sample.copy())
    monkeypatch.setattr(pdmod, "fetch_hrsa_hpsa", lambda *a, **k: hrsa_stub.copy())
    monkeypatch.setattr(DataStore, "load_bundle", lambda self, refresh=False: {
        "places": sample.assign(county_fips=sample["county_fips"].astype(str).str.zfill(5)),
        "hrsa": hrsa_stub.assign(county_fips=hrsa_stub["county_fips"].astype(str).str.zfill(5)),
        "places_panel": None,
        "hrsa_multi": None,
        "chrr": None,
        "source_note": "Mocked CA sample",
        "is_offline": False,
    })

    app = create_app(cache_dir=tmp_path)

    async def _run():
        st_idx, _, body_idx = await _asgi_call(app, "GET", "/")
        assert st_idx == 200
        assert b"Plus+Jakarta+Sans" in body_idx
        assert b"accesskit-health" in body_idx
        assert b"toggle-hints" in body_idx
        assert b"county-select" in body_idx
        assert b"glossary-search" in body_idx
        assert b"Do Hyung Kim" in body_idx
        assert b"btn-a4-report" in body_idx
        assert b"a4-report-modal" in body_idx
        assert b"picker-state" in body_idx
        assert b"county-search" in body_idx
        assert b"btn-county-search" in body_idx
        assert b"focus-county-bar" in body_idx
        assert b"btn-zin-exp-map" in body_idx
        assert b"privacy-host-badge" in body_idx
        assert b"docs/usage.md" in body_idx

        st_rep, _, body_rep = await _asgi_call(app, "GET", "/static/report.js")
        assert st_rep == 200
        assert b"initReportController" in body_rep

        st_css, _, body_css = await _asgi_call(app, "GET", "/static/styles.css")
        assert st_css == 200
        assert b"Plus Jakarta Sans" in body_css

        st_pj, _, _ = await _asgi_call(app, "GET", "/api/plotly.js")
        assert st_pj in (200, 307)

        st_b, _, body_b = await _asgi_call(app, "GET", "/api/bootstrap")
        assert st_b == 200
        boot = json.loads(body_b)
        assert boot["fusion"]["n_counties"] == len(sample)
        assert len(boot["all_counties"]) == len(sample)
        assert {"fips", "county", "state", "label", "score", "rank"} <= set(boot["all_counties"][0])

        st_e, _, body_e = await _asgi_call(app, "GET", "/api/explore", query="state=ALL&mode=strict&budget_k=10")
        assert st_e == 200
        exp = json.loads(body_e)
        assert exp["kpis"]["n_counties"] == len(sample)
        first_fips = exp["county_index"][0]["fips"]

        st_c, _, body_c = await _asgi_call(app, "GET", f"/api/county/{first_fips}", query="state=ALL")
        assert st_c == 200
        assert json.loads(body_c)["county_fips"] == first_fips

        st_c404, _, _ = await _asgi_call(app, "GET", "/api/county/99999", query="state=ALL")
        assert st_c404 == 404

        st_f, _, body_f = await _asgi_call(app, "GET", "/api/forecast", query=f"fips={first_fips}&state=ALL")
        assert st_f == 200
        fc = json.loads(body_f)
        assert len(fc["trajectory"]) == 5
        assert fc["waterfall"]["sum_check_error"] < 1e-9
        assert len(fc["actions"]) >= 2
        assert "available_levers" in fc and fc["available_levers"]["access2_pct"] is True

        st_u, _, body_u = await _asgi_call(app, "GET", "/api/uncertainty", query="state=ALL&n_sim=50&budget_k=10")
        assert st_u == 200
        unc_json = json.loads(body_u)
        assert unc_json["summary"]["n_counties"] == len(sample)
        assert "county_fips" in unc_json["eb_scatter"][0]

        st_s, _, body_s = await _asgi_call(app, "GET", "/api/spatial", query="catchment_km=80&border_state=CA")
        assert st_s == 200
        assert len(json.loads(body_s)["map"]["county_fips"]) > 0

        st_a, _, body_a = await _asgi_call(app, "GET", "/api/allocation", query="state=ALL&budget=15")
        assert st_a == 200
        al_json = json.loads(body_a)
        assert len(al_json["methods"]) == 4
        assert len(al_json["selected_table"]) > 0
        assert "county_fips" in al_json["selected_table"][0]

        st_t, _, body_t = await _asgi_call(app, "GET", "/api/lab/template/residents")
        assert st_t == 200
        assert b"resident_id" in body_t

        st_syn, _, body_syn = await _asgi_call(
            app, "POST", "/api/lab/synthetic",
            body=json.dumps({"n_residents": 500, "seed": 7}).encode(),
            headers=[(b"content-type", b"application/json")],
        )
        assert st_syn == 200
        assert json.loads(body_syn)["kpis"]["n_residents"] == 500

    asyncio.run(_run())
