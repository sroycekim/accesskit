"""accesskit web app — healthcare-access analytics for non-coders.

Run:
    pip install "accesskit-health[app]"
    streamlit run app.py

Three modes: synthetic demo data, your own CSVs, or real county data
for any U.S. state (CDC PLACES + HRSA shortage areas, no API key).
Everything runs locally; uploaded files never leave your machine.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

try:
    import streamlit as st
except ImportError:  # pragma: no cover - friendly guard
    sys.exit(
        "Streamlit is not installed. Install the app extra first:\n"
        '    pip install "accesskit-health[app]"\n'
        "then run:  streamlit run app.py")

import pandas as pd

# Allow running from a source checkout (e.g. Streamlit Cloud) where the
# package itself is not pip-installed: add src/ to the import path.
_src = Path(__file__).resolve().parent / "src"
if _src.is_dir() and str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from accesskit import (CommunityConfig, build_feature_matrix, care_gap_rates,
                       county_access_table, generate_community,
                       load_community_csv, shortage_score, subgroup_metrics,
                       train_baseline, travel_burden)
from accesskit.models import calibration_table
from accesskit.public_data import STATE_FIPS


def _community_view(community: dict, label: str) -> None:
    residents, areas = community["residents"], community["areas"]
    shortage = shortage_score(areas, residents)
    burden = travel_burden(residents)
    st.subheader(label)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Residents", f"{len(residents):,}")
    c2.metric("Preventive-care uptake",
              f"{residents['preventive_care_uptake'].mean():.1%}")
    c3.metric("Median travel to provider",
              f"{burden['median_minutes']:.0f} min")
    c4.metric("Areas in severe shortage",
              f"{int((shortage['shortage_band'] == 'severe shortage').sum())}"
              f" / {len(areas)}")

    st.markdown("### Highest-shortage areas")
    st.bar_chart(shortage.head(20).set_index("area_id")["shortage_score"])
    st.dataframe(shortage.head(20), use_container_width=True)
    if {"latitude", "longitude"} <= set(areas.columns):
        st.map(areas.dropna(subset=["latitude", "longitude"]))

    st.markdown("### Care gaps by subgroup")
    for by in ("insurance", "sex"):
        if by in residents:
            gaps = care_gap_rates(residents, by)
            st.write(f"**By {by}**")
            st.bar_chart(gaps["care_gap_rate"] * 100)
            st.dataframe(gaps, use_container_width=True)

    st.markdown("### Missed-care risk model (hold-out)")
    X, y = build_feature_matrix(community)
    model_type = st.selectbox("Model", ["gradient_boosting", "logistic"])
    result = train_baseline(X, y, model_type=model_type)
    m = result["metrics"]
    c1, c2, c3 = st.columns(3)
    c1.metric("ROC-AUC", f"{m['roc_auc']:.3f}")
    c2.metric("Brier score", f"{m['brier_score']:.3f}")
    c3.metric("Precision @ top decile",
              f"{m['precision_at_top_decile']:.1%}")
    st.write("**Calibration by risk decile**")
    st.dataframe(calibration_table(result["y_test"], result["y_prob"]),
                 use_container_width=True)
    test_residents = residents.set_index("resident_id").loc[
        result["X_test"].index]
    for by in ("insurance", "sex"):
        if by in test_residents:
            st.write(f"**Subgroup performance by {by}**")
            st.dataframe(subgroup_metrics(test_residents[by],
                                          result["y_test"],
                                          result["y_prob"]),
                         use_container_width=True)


def _county_view() -> None:
    st.subheader("Real county data — CDC PLACES + HRSA shortage areas")
    st.caption("Public data, no API key, no data preparation. "
               "First HRSA download (~50 MB) is cached locally.")
    state = st.selectbox("State", sorted(STATE_FIPS),
                         index=sorted(STATE_FIPS).index("CA"))
    if st.button("Load county data"):
        with st.spinner(f"Fetching {state} county data..."):
            st.session_state["county_df"] = county_access_table(state)
            st.session_state["county_state"] = state
    df = st.session_state.get("county_df")
    if df is None:
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Counties", len(df))
    c2.metric("Median uninsured (18-64)", f"{df['access2_pct'].median():.1f}%")
    c3.metric("Median transportation barriers",
              f"{df['lacktrpt_pct'].median():.1f}%")
    if {"latitude", "longitude"} <= set(df.columns):
        st.map(df.dropna(subset=["latitude", "longitude"]))
    st.markdown("### Highest access burden")
    st.bar_chart(df.head(20).set_index("county")["access_burden_score"])
    st.dataframe(df, use_container_width=True)
    st.download_button(
        "Download county table (CSV)",
        df.to_csv(index=False).encode(),
        file_name=f"county_access_{st.session_state['county_state'].lower()}.csv",
        mime="text/csv")
    st.caption("access_burden_score is a transparent within-state "
               "percentile composite, not an official designation. "
               "PLACES values are modeled estimates with uncertainty.")


def main() -> None:
    st.set_page_config(page_title="accesskit", layout="wide")
    st.title("accesskit — healthcare-access analytics")
    st.caption("Provider shortages, travel burden, and preventive-care "
               "gaps. Open source, runs locally, public benefit.")
    mode = st.sidebar.radio(
        "Data source",
        ["Synthetic demo", "Upload my CSVs", "Real county data (public)"])
    if mode == "Synthetic demo":
        n = st.sidebar.slider("Residents", 1000, 30000, 8000, step=1000)
        seed = st.sidebar.number_input("Seed", value=42, step=1)
        community = generate_community(
            CommunityConfig(n_residents=int(n), seed=int(seed)))
        _community_view(community,
                        "Synthetic community (simulated, no real people)")
    elif mode == "Upload my CSVs":
        st.markdown(
            "Upload `residents.csv` and `areas.csv` (schema in "
            "`docs/data-schema.md`). Files stay on your machine.")
        residents_file = st.file_uploader("residents.csv", type="csv")
        areas_file = st.file_uploader("areas.csv", type="csv")
        providers_file = st.file_uploader("providers.csv (optional)",
                                          type="csv")
        if residents_file and areas_file:
            with tempfile.TemporaryDirectory() as tmp:
                paths = {}
                for name, uploaded in [("residents", residents_file),
                                       ("areas", areas_file),
                                       ("providers", providers_file)]:
                    if uploaded is not None:
                        p = Path(tmp) / f"{name}.csv"
                        p.write_bytes(uploaded.getvalue())
                        paths[name] = str(p)
                community = load_community_csv(
                    paths["residents"], paths["areas"],
                    paths.get("providers"))
            _community_view(community, "Your uploaded data")
    else:
        _county_view()


if __name__ == "__main__":
    main()
