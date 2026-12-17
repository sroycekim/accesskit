// accesskit Standalone Frontend Controller (Zero Streamlit, Native Plotly.js)

const AURORA_SCALE = [
  [0.0, "#0b1e44"],
  [0.22, "#0e7490"],
  [0.45, "#14b8a6"],
  [0.68, "#eab308"],
  [0.85, "#f97316"],
  [1.0, "#f43f5e"],
];

const EMERALD_SCALE = [
  [0.0, "#2e1065"],
  [0.28, "#6366f1"],
  [0.58, "#06b6d4"],
  [1.0, "#10b981"],
];

const REGIME_COLORS = {
  "Accelerating Crisis": "#f43f5e",
  "Chronic High Burden": "#f97316",
  "Emerging Watchlist": "#a855f7",
  "Stabilizing / Lower Burden": "#10b981",
};

const state = {
  tab: "explore",
  scope: "ALL",
  mode: "strict",
  budgetK: 100,
  mapLayer: "access_burden_score",
  selectedFips: "",
  geojson: null,
  bootstrap: null,
  exploreData: null,
  forecastData: null,
  allocData: null,
  loadedTabs: new Set(),
};

const $ = (id) => document.getElementById(id);
const fmtPop = (v) => {
  if (v == null || Number.isNaN(v)) return "N/A";
  if (v >= 1e6) return `${(v / 1e6).toFixed(1)}M`;
  if (v >= 1e3) return `${(v / 1e3).toFixed(1)}K`;
  return `${Math.round(v)}`;
};
const fmtNum = (v, d = 1) => (v == null || Number.isNaN(Number(v)) ? "—" : Number(v).toFixed(d));
const esc = (s) =>
  String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");

function baseLayout(opts = {}) {
  return {
    autosize: true,
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(15, 23, 42, 0.45)",
    font: { family: "'Plus Jakarta Sans', sans-serif", color: "#e2e8f0", size: 12 },
    margin: opts.margin || { l: 52, r: 24, t: 28, b: opts.legendBottom ? 66 : 42 },
    hoverlabel: { bgcolor: "#070c18", bordercolor: "#38bdf8", font: { family: "'Plus Jakarta Sans', sans-serif", color: "#f8fafc", size: 12 } },
    xaxis: { gridcolor: "rgba(148,163,184,0.10)", zerolinecolor: "rgba(148,163,184,0.22)", ...(opts.xaxis || {}) },
    yaxis: { gridcolor: "rgba(148,163,184,0.10)", zerolinecolor: "rgba(148,163,184,0.22)", ...(opts.yaxis || {}) },
    ...(opts.legendBottom
      ? {
          legend: {
            orientation: "h",
            yanchor: "top",
            y: -0.18,
            xanchor: "center",
            x: 0.5,
            bgcolor: "rgba(0,0,0,0)",
            font: { size: 11 },
          },
        }
      : {}),
    ...(opts.extra || {}),
  };
}

const PLOT_CFG = { responsive: true, displayModeBar: false };

async function fetchJson(url, opts) {
  const r = await fetch(url, opts);
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
  return data;
}

async function ensureGeojson() {
  if (!state.geojson) {
    state.geojson = await fetchJson("/api/geojson");
  }
  return state.geojson;
}

function downloadBlob(text, filename, mime) {
  const blob = new Blob([text], { type: mime });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
}

function renderKpis(containerId, cards) {
  $(containerId).innerHTML = cards
    .map(
      (c) => `
      <div class="kpi-card ${c.accent || ""}">
        <div class="kpi-lbl">${esc(c.label)}</div>
        <div class="kpi-val">${esc(c.value)}</div>
        <div class="kpi-sub">${esc(c.sub || "")}</div>
      </div>`
    )
    .join("");
}

function renderTable(containerId, cols, rows, onRowClick) {
  if (!rows || !rows.length) {
    $(containerId).innerHTML = `<div class="card-sub" style="padding:1rem;">No rows available.</div>`;
    return;
  }
  const thead = cols.map((c) => `<th>${esc(c.label)}</th>`).join("");
  const tbody = rows
    .map((r, idx) => {
      const tds = cols.map((c) => `<td>${esc(c.fmt ? c.fmt(r[c.key], r) : r[c.key] ?? "—")}</td>`).join("");
      return `<tr class="${onRowClick ? "clickable" : ""}" data-idx="${idx}">${tds}</tr>`;
    })
    .join("");
  $(containerId).innerHTML = `<table class="ak-table"><thead><tr>${thead}</tr></thead><tbody>${tbody}</tbody></table>`;
  if (onRowClick) {
    $(containerId)
      .querySelectorAll("tbody tr")
      .forEach((tr) => tr.addEventListener("click", () => onRowClick(rows[Number(tr.dataset.idx)])));
  }
}

// ---------------------------------------------------------------------------
// Bootstrap & Global State
// ---------------------------------------------------------------------------
async function initBootstrap() {
  const boot = await fetchJson("/api/bootstrap");
  state.bootstrap = boot;
  $("version-badge").textContent = `v${boot.version}`;

  const sel = $("global-scope");
  sel.innerHTML = `<option value="ALL">National (All)</option>` + boot.states.map((s) => `<option value="${esc(s)}">${esc(s)}</option>`).join("");

  const f = boot.fusion;
  const pills = [
    { txt: `${f.n_counties.toLocaleString()} Counties · ${f.n_states} States/DC`, cls: "accent" },
    ...(f.n_panel_rows ? [{ txt: `PLACES Panel 2018–2023 (${f.n_panel_rows.toLocaleString()} rows)`, cls: "accent" }] : []),
    ...(f.n_hrsa_multi ? [{ txt: `HRSA PC+MH+DH+MUA (${f.n_hrsa_multi.toLocaleString()} counties)`, cls: "accent" }] : []),
    ...(f.n_chrr ? [{ txt: `CHR&R 2024–2025 (${f.n_chrr.toLocaleString()} counties)`, cls: "accent" }] : []),
    { txt: `KY & PA absent in PLACES 2025 · ${f.n_missing_hrsn} missing HRSN`, cls: "warn" },
  ];
  $("fusion-pills").innerHTML = pills.map((p) => `<span class="mono-pill ${p.cls}">${esc(p.txt)}</span>`).join("");

  renderTable(
    "methods-ledger-table",
    [
      { key: "dataset", label: "Federal Dataset" },
      { key: "agency", label: "Agency" },
      { key: "coverage", label: "Coverage & Scope" },
      { key: "role", label: "Role in AccessKit" },
    ],
    boot.ledger
  );
}

// ---------------------------------------------------------------------------
// Tab 1: Explorer
// ---------------------------------------------------------------------------
async function loadExplorer() {
  const url = `/api/explore?state=${encodeURIComponent(state.scope)}&mode=${state.mode}&budget_k=${state.budgetK}`;
  const data = await fetchJson(url);
  state.exploreData = data;

  const dl = $("county-datalist");
  dl.innerHTML = data.county_index.map((c) => `<option value="${esc(c.label)}"></option>`).join("");
  if (!state.selectedFips || !data.county_index.some((c) => c.fips === state.selectedFips)) {
    state.selectedFips = data.county_index[0]?.fips || "";
  }

  const k = data.kpis;
  renderKpis("exp-kpis", [
    { label: "Counties Analyzed", value: k.n_counties.toLocaleString(), sub: state.scope === "ALL" ? "48 States + DC" : `State: ${state.scope}`, accent: "" },
    { label: "Population Covered", value: fmtPop(k.population), sub: `${k.population.toLocaleString()} residents`, accent: "violet" },
    { label: `Selected Top-${k.selected_count}`, value: `K=${k.budget_k}`, sub: k.cutoff_score != null ? `Score cutoff ${k.cutoff_score.toFixed(1)}/100` : "", accent: "amber" },
    { label: "Tri-Discipline HPSAs", value: k.tri_shortage_counties.toLocaleString(), sub: ">=3 of PC / MH / DH / MUA", accent: "crimson" },
    {
      label: k.median_prev_hosp != null ? "Median Prev. Hosp." : "Median Uninsured",
      value: k.median_prev_hosp != null ? Math.round(k.median_prev_hosp).toLocaleString() : `${fmtNum(k.median_uninsured)}%`,
      sub: k.median_prev_hosp != null ? "CHR&R stays / 100k Medicare" : "Adults 18–64 crude prevalence",
      accent: "emerald",
    },
  ]);

  const d = data.audit_diff;
  $("audit-diff-cards").innerHTML = [
    { lbl: `Top-${k.budget_k} Jaccard (Strict vs Legacy)`, val: d.jaccard.toFixed(3), sub: `${d.overlap} overlapping counties` },
    { lbl: "Rank-Shifted Counties", val: d.rank_shifted.toLocaleString(), sub: "Pre-rounding & tie policy impact" },
    { lbl: "HRSA Zero-Coerced", val: d.zero_coerced.toLocaleString(), sub: "Missing HPSA scores coerced to 0 in v0.3" },
  ]
    .map(
      (x) => `<div class="mini-chip"><div class="mini-chip-lbl">${esc(x.lbl)}</div><div class="mini-chip-val">${esc(x.val)}</div><div class="card-sub">${esc(x.sub)}</div></div>`
    )
    .join("");

  renderTable(
    "exp-ranked-table",
    [
      { key: "county", label: "County" },
      { key: "state", label: "State" },
      { key: "access_burden_score", label: "Burden", fmt: (v) => fmtNum(v, 1) },
      { key: "access2_pct", label: "Unins %", fmt: (v) => fmtNum(v, 1) },
      { key: "lacktrpt_pct", label: "Trpt %", fmt: (v) => fmtNum(v, 1) },
      { key: "compound_shortage_index", label: "HRSA Multi", fmt: (v) => fmtNum(v, 1) },
      { key: "preventable_hosp", label: "Prev Hosp", fmt: (v) => (v == null ? "—" : Math.round(v).toLocaleString()) },
      { key: "broadband_pct", label: "Broadband %", fmt: (v) => fmtNum(v, 1) },
    ],
    data.ranked_table,
    (row) => {
      state.selectedFips = row.county_fips;
      $("county-search").value = `${row.county}, ${row.state} (${row.county_fips})`;
      loadCountySpotlight(row.county_fips);
    }
  );

  await Promise.all([renderExplorerMap(), renderExplorerRight(), loadCountySpotlight(state.selectedFips)]);
  state.loadedTabs.add("explore");
}

async function renderExplorerMap() {
  if (!state.exploreData) return;
  const geo = await ensureGeojson();
  const m = state.exploreData.map;
  const layer = state.mapLayer;
  const vals = m[layer] || m.access_burden_score;
  const labels = (m.county || []).map((c, i) => `${c}, ${m.state[i]} (${m.county_fips[i]})`);

  const trace = {
    type: "choropleth",
    geojson: geo,
    locations: m.county_fips,
    z: vals,
    text: labels,
    colorscale: AURORA_SCALE,
    zmin: layer === "access_burden_score" || layer === "compound_shortage_index" ? 0 : undefined,
    zmax: layer === "access_burden_score" || layer === "compound_shortage_index" ? 100 : undefined,
    marker: { line: { color: "rgba(15,23,42,0.75)", width: 0.35 } },
    colorbar: { title: { text: layer === "access_burden_score" ? "Burden" : "Value", font: { size: 11 } }, thickness: 12, len: 0.78 },
    hovertemplate: "<b>%{text}</b><br>Value: %{z:.1f}<extra></extra>",
  };

  const geoLayout =
    state.scope === "ALL"
      ? { scope: "usa", bgcolor: "rgba(0,0,0,0)", landcolor: "#0b1326", lakecolor: "#03050a", subunitcolor: "rgba(148,163,184,0.28)" }
      : { scope: "usa", fitbounds: "locations", visible: false, bgcolor: "rgba(0,0,0,0)" };

  await Plotly.react(
    "chart-exp-map",
    [trace],
    baseLayout({ margin: { l: 8, r: 8, t: 8, b: 8 }, extra: { geo: geoLayout } }),
    PLOT_CFG
  );

  const el = $("chart-exp-map");
  el.removeAllListeners?.("plotly_click");
  el.on("plotly_click", (ev) => {
    const fips = ev?.points?.[0]?.location;
    if (fips) {
      state.selectedFips = fips;
      loadCountySpotlight(fips);
    }
  });
}

function renderExplorerRight() {
  if (!state.exploreData) return;
  if (state.scope === "ALL") {
    $("exp-right-title").textContent = "State Burden & Population Landscape (Top 30)";
    const tr = state.exploreData.treemap;
    const trace = {
      type: "treemap",
      labels: tr.map((r) => r.state),
      parents: tr.map(() => ""),
      values: tr.map((r) => r.population),
      text: tr.map((r) => `Score ${r.burden_pop_weighted.toFixed(1)}`),
      customdata: tr.map((r) => [r.n_counties, r.highest_burden_county]),
      texttemplate: "<b>%{label}</b><br>%{text}",
      hovertemplate: "<b>%{label}</b><br>Pop: %{value:,}<br>%{text}<br>Counties: %{customdata[0]}<br>Peak: %{customdata[1]}<extra></extra>",
      marker: {
        colors: tr.map((r) => r.burden_pop_weighted),
        colorscale: AURORA_SCALE,
        cmin: 20,
        cmax: 85,
        line: { color: "#03050a", width: 1.5 },
      },
    };
    return Plotly.react("chart-exp-treemap", [trace], baseLayout({ margin: { l: 8, r: 8, t: 8, b: 8 } }), PLOT_CFG);
  }
  $("exp-right-title").textContent = `${state.scope} Access Burden Distribution`;
  const scores = state.exploreData.map.access_burden_score_raw || state.exploreData.map.access_burden_score;
  const trace = { type: "histogram", x: scores, nbinsx: 18, marker: { color: "#38bdf8" }, opacity: 0.88 };
  return Plotly.react(
    "chart-exp-treemap",
    [trace],
    baseLayout({ xaxis: { title: "Access Burden Score" }, yaxis: { title: "Counties" } }),
    PLOT_CFG
  );
}

async function loadCountySpotlight(fips) {
  if (!fips) return;
  const d = await fetchJson(`/api/county/${encodeURIComponent(fips)}?state=${state.scope}&mode=${state.mode}`);
  $("radar-county-title").textContent = `${d.county}, ${d.state} (${d.county_fips}) — 360° Fingerprint`;

  if (d.radar.length >= 3) {
    const theta = [...d.radar.map((r) => r.axis), d.radar[0].axis];
    const rCounty = [...d.radar.map((r) => r.county_pct), d.radar[0].county_pct];
    const rMed = [...d.radar.map((r) => r.median_pct), d.radar[0].median_pct];
    await Plotly.react(
      "chart-exp-radar",
      [
        {
          type: "scatterpolar",
          r: rMed,
          theta,
          fill: "toself",
          fillcolor: "rgba(20,184,166,0.12)",
          line: { color: "#14b8a6", width: 2, dash: "dot" },
          name: "Scope Median",
        },
        {
          type: "scatterpolar",
          r: rCounty,
          theta,
          fill: "toself",
          fillcolor: "rgba(244,63,94,0.26)",
          line: { color: "#f43f5e", width: 2.8 },
          name: `${d.county}, ${d.state}`,
        },
      ],
      baseLayout({
        margin: { l: 84, r: 84, t: 28, b: 64 },
        legendBottom: true,
        extra: {
          polar: {
            bgcolor: "rgba(15,23,42,0.65)",
            radialaxis: { visible: true, range: [0, 100], gridcolor: "rgba(148,163,184,0.18)", tickfont: { size: 10 } },
            angularaxis: { gridcolor: "rgba(148,163,184,0.18)", tickfont: { size: 11 } },
          },
        },
      }),
      PLOT_CFG
    );
  }

  await Plotly.react(
    "chart-exp-ci",
    [
      {
        type: "bar",
        name: `${d.county}, ${d.state}`,
        x: d.ci_profile.map((x) => x.measure),
        y: d.ci_profile.map((x) => x.value),
        error_y: {
          type: "data",
          symmetric: false,
          array: d.ci_profile.map((x) => Math.max(0, x.ci_high - x.value)),
          arrayminus: d.ci_profile.map((x) => Math.max(0, x.value - x.ci_low)),
          color: "#f97316",
        },
        marker: { color: "#38bdf8" },
      },
      {
        type: "bar",
        name: "Scope Median",
        x: d.ci_profile.map((x) => x.measure),
        y: d.ci_profile.map((x) => x.scope_median),
        marker: { color: "#475569" },
      },
    ],
    baseLayout({
      margin: { l: 48, r: 20, t: 18, b: 62 },
      legendBottom: true,
      yaxis: { title: "Prevalence (%)" },
      extra: { barmode: "group" },
    }),
    PLOT_CFG
  );

  const t = d.telemetry;
  $("county-telemetry-strip").innerHTML = [
    { lbl: "PC HPSA Max", val: t.pc_hpsa_max != null ? `${t.pc_hpsa_max.toFixed(0)}/25` : "None" },
    { lbl: "MH HPSA Max", val: t.mh_hpsa_max != null ? `${t.mh_hpsa_max.toFixed(0)}/25` : "None" },
    { lbl: "Dental HPSA", val: t.dh_hpsa_max != null ? `${t.dh_hpsa_max.toFixed(0)}/26` : "None" },
    { lbl: "HRSA MUA/P", val: t.mua_designated ? `Yes (${fmtNum(t.mua_min_imu)})` : "No" },
    { lbl: "Broadband / Rural", val: `${fmtNum(t.broadband_pct)}% / ${fmtNum(t.rural_pct)}%` },
  ]
    .map((x) => `<div class="mini-chip"><div class="mini-chip-lbl">${esc(x.lbl)}</div><div class="mini-chip-val">${esc(x.val)}</div></div>`)
    .join("");
}

// ---------------------------------------------------------------------------
// Tab 2: Forecasting & XAI
// ---------------------------------------------------------------------------
async function loadForecast() {
  const qs = new URLSearchParams({
    fips: state.selectedFips || "",
    state: state.scope,
    damping: $("fc-damping").value,
    d_unins: $("fc-dunins").value,
    d_trpt: $("fc-dtrpt").value,
    d_food: $("fc-dfood").value,
    hpsa_red: $("fc-hpsared").value,
    outcome: $("fc-outcome").value,
  });
  const data = await fetchJson(`/api/forecast?${qs.toString()}`);
  state.forecastData = data;
  const f = data.focus;
  state.selectedFips = f.county_fips;

  const regAccent = { "Accelerating Crisis": "crimson", "Chronic High Burden": "amber", "Emerging Watchlist": "violet" }[f.regime] || "emerald";
  renderKpis("fc-kpis", [
    { label: "Baseline (2025)", value: f.current_score.toFixed(1), sub: `EB trend ${f.annual_slope_eb >= 0 ? "+" : ""}${f.annual_slope_eb.toFixed(2)}/yr (${f.n_history_waves} waves)` },
    { label: "Short-Term (+1Y → +2Y)", value: `${f.proj_1y.toFixed(1)} → ${f.proj_2y.toFixed(1)}`, sub: "Calendar 2026–2027", accent: "violet" },
    { label: "Long-Term (+5Y → +10Y)", value: `${f.proj_5y.toFixed(1)} → ${f.proj_10y.toFixed(1)}`, sub: `95% PI width: ${f.ci95_width_10y.toFixed(1)} pts`, accent: "amber" },
    { label: "Counterfactual (10Y)", value: f.counterfactual_10y.toFixed(1), sub: `Policy gain: ${f.policy_gain_10y >= 0 ? "+" : ""}${f.policy_gain_10y.toFixed(1)} pts`, accent: "emerald" },
    {
      label: f.regime,
      value: data.backtest ? `MAE ${data.backtest.mae.toFixed(2)}` : f.regime,
      sub: data.backtest ? `2023 hold-out 95% cov: ${(data.backtest.coverage_95 * 100).toFixed(1)}%` : "Single-wave prior",
      accent: regAccent,
    },
  ]);

  // 1. Multi-Horizon Fan Chart
  $("fc-fan-title").textContent = `Multi-Horizon Fan Forecast — ${f.county}, ${f.state}`;
  const yrs = data.trajectory.map((t) => t.year);
  const fanTraces = [];
  if (data.history?.length) {
    fanTraces.push({
      type: "scatter",
      x: data.history.map((h) => h.year),
      y: data.history.map((h) => h.score),
      mode: "lines+markers",
      name: "Historical PLACES (2020–2025)",
      line: { color: "#c084fc", width: 2.6 },
      marker: { size: 7, color: "#c084fc" },
    });
  }
  fanTraces.push(
    {
      type: "scatter",
      x: [...yrs, ...yrs.slice().reverse()],
      y: [...data.trajectory.map((t) => t.ci95_high), ...data.trajectory.map((t) => t.ci95_low).reverse()],
      fill: "toself",
      fillcolor: "rgba(56,189,248,0.12)",
      line: { color: "rgba(0,0,0,0)" },
      hoverinfo: "skip",
      name: "95% Prediction Cone",
    },
    {
      type: "scatter",
      x: [...yrs, ...yrs.slice().reverse()],
      y: [...data.trajectory.map((t) => t.ci80_high), ...data.trajectory.map((t) => t.ci80_low).reverse()],
      fill: "toself",
      fillcolor: "rgba(56,189,248,0.24)",
      line: { color: "rgba(0,0,0,0)" },
      hoverinfo: "skip",
      name: "80% Prediction Cone",
    },
    {
      type: "scatter",
      x: yrs,
      y: data.trajectory.map((t) => t.projected_score),
      mode: "lines+markers",
      name: "Baseline Damped Projection",
      line: { color: "#38bdf8", width: 3.2 },
      marker: { size: 9, color: "#38bdf8" },
    },
    {
      type: "scatter",
      x: yrs,
      y: data.trajectory.map((t) => t.counterfactual_score),
      mode: "lines+markers",
      name: "Policy Counterfactual",
      line: { color: "#10b981", width: 3, dash: "dash" },
      marker: { size: 8, symbol: "diamond", color: "#10b981" },
    }
  );
  await Plotly.react(
    "chart-fc-fan",
    fanTraces,
    baseLayout({
      margin: { l: 52, r: 22, t: 20, b: 74 },
      legendBottom: true,
      xaxis: { title: "Calendar Release Year (Observed 2020–2025 · Forecast 2026–2035)" },
      yaxis: { title: "Burden Score (0–100)", range: [0, 105] },
      extra: {
        hovermode: "x unified",
        shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 65, y1: 65, line: { color: "rgba(244,63,94,0.5)", dash: "dot", width: 1.5 } }],
      },
    }),
    PLOT_CFG
  );

  // 2. Additive Driver Waterfall
  const wf = data.waterfall;
  $("fc-wf-err").textContent = `Err ${wf.sum_check_error.toExponential(1)}`;
  const wfX = ["Benchmark", ...wf.drivers.map((d) => d.label.replace(" (18-64)", "")), "County Score"];
  const wfM = ["absolute", ...wf.drivers.map(() => "relative"), "total"];
  const wfY = [wf.base_score, ...wf.drivers.map((d) => d.contribution), wf.county_score];
  const wfText = [wf.base_score.toFixed(1), ...wf.drivers.map((d) => `${d.contribution >= 0 ? "+" : ""}${d.contribution.toFixed(1)}`), wf.county_score.toFixed(1)];
  await Plotly.react(
    "chart-fc-waterfall",
    [
      {
        type: "waterfall",
        x: wfX,
        y: wfY,
        measure: wfM,
        text: wfText,
        textposition: "outside",
        increasing: { marker: { color: "#f43f5e" } },
        decreasing: { marker: { color: "#10b981" } },
        totals: { marker: { color: "#38bdf8" } },
        connector: { line: { color: "rgba(148,163,184,0.35)", width: 1.2 } },
      },
    ],
    baseLayout({
      margin: { l: 48, r: 20, t: 24, b: 78 },
      yaxis: { title: "Burden Points", range: [0, Math.max(112, wf.county_score + 16)] },
    }),
    PLOT_CFG
  );

  // 3. 4-Quadrant Regime Matrix
  const regimes = [...new Set(data.quadrant.map((r) => r.regime))];
  const qTraces = regimes.map((reg) => {
    const sub = data.quadrant.filter((r) => r.regime === reg);
    return {
      type: "scatter",
      mode: "markers",
      name: reg,
      x: sub.map((r) => r.current_score),
      y: sub.map((r) => r.delta_5y),
      text: sub.map((r) => `${r.county}, ${r.state}`),
      marker: {
        color: REGIME_COLORS[reg] || "#38bdf8",
        size: sub.map((r) => Math.max(5, Math.min(18, Math.sqrt(r.population || 25000) / 30))),
        opacity: 0.72,
      },
      hovertemplate: "<b>%{text}</b><br>2025: %{x:.1f} | +5Y Δ: %{y:+.2f}<extra></extra>",
    };
  });
  const fPt = data.quadrant.find((r) => r.county_fips === f.county_fips);
  if (fPt) {
    qTraces.push({
      type: "scatter",
      mode: "markers",
      name: `${f.county} (Focus)`,
      x: [fPt.current_score],
      y: [fPt.delta_5y],
      marker: { size: 16, symbol: "star", color: "#facc15", line: { color: "#03050a", width: 1.5 } },
    });
  }
  await Plotly.react(
    "chart-fc-quadrant",
    qTraces,
    baseLayout({
      margin: { l: 54, r: 20, t: 18, b: 74 },
      legendBottom: true,
      xaxis: { title: "Current Burden Score (2025)" },
      yaxis: { title: "Projected 5-Year Change (pts)" },
      extra: {
        shapes: [{ type: "line", yref: "paper", y0: 0, y1: 1, x0: 65, x1: 65, line: { color: "rgba(248,250,252,0.4)", dash: "dash" } }],
      },
    }),
    PLOT_CFG
  );

  // 4. Outcome XAI (Global Permutation + Local Perturbation + PDP)
  if (data.xai) {
    const xai = data.xai;
    $("fc-xai-title").textContent = `Hold-Out XAI -> ${xai.target_label}`;
    $("fc-xai-sub").textContent = `HistGradientBoosting Hold-Out R² = ${xai.metrics.r2.toFixed(2)} · Spearman ρ = ${xai.metrics.spearman_rho.toFixed(2)} · ${xai.caveat}`;

    const imps = xai.importances.slice().reverse();
    await Plotly.react(
      "chart-fc-xai",
      [
        {
          type: "bar",
          orientation: "h",
          x: imps.map((r) => r.importance_mean),
          y: imps.map((r) => r.label),
          error_x: { type: "data", array: imps.map((r) => r.importance_std), color: "#94a3b8" },
          marker: { color: imps.map((r) => r.importance_mean), colorscale: AURORA_SCALE },
        },
      ],
      baseLayout({ margin: { l: 185, r: 24, t: 18, b: 48 }, xaxis: { title: "Permutation R² Drop (Hold-Out)" }, yaxis: { ticksuffix: "  " } }),
      PLOT_CFG
    );

    const locs = (xai.local_explanations || []).slice().reverse();
    await Plotly.react(
      "chart-fc-local",
      [
        {
          type: "bar",
          orientation: "h",
          x: locs.map((r) => r.local_effect),
          y: locs.map((r) => r.label),
          marker: { color: locs.map((r) => (r.local_effect >= 0 ? "#f43f5e" : "#10b981")) },
        },
      ],
      baseLayout({ margin: { l: 185, r: 24, t: 16, b: 44 }, xaxis: { title: `Local Shift vs Median (${f.county})` }, yaxis: { ticksuffix: "  " } }),
      PLOT_CFG
    );

    const pdp = xai.pdp || [];
    await Plotly.react(
      "chart-fc-pdp",
      [
        {
          type: "scatter",
          mode: "lines+markers",
          x: pdp.map((p) => p.x),
          y: pdp.map((p) => p.y_mean),
          line: { color: "#a855f7", width: 3 },
          marker: { size: 6 },
        },
      ],
      baseLayout({
        margin: { l: 64, r: 24, t: 16, b: 46 },
        xaxis: { title: pdp[0]?.label ? `1D Partial Dependence: ${pdp[0].label}` : "Top Predictor" },
        yaxis: { title: "Mean Predicted" },
      }),
      PLOT_CFG
    );
  }

  // 5. Horizon Action Playbook Cards
  const clsMap = { "0–1 yr Immediate": "imm", "1–2 yr Near-Term": "near", "5–10 yr Structural": "long" };
  $("fc-playbook").innerHTML = data.actions
    .map(
      (a) => `
      <div class="action-card ${clsMap[a.horizon] || ""}">
        <div class="action-top">
          <span class="action-title">${esc(a.action_title)}</span>
          <div class="action-tags">
            <span class="mono-pill accent">${esc(a.horizon)}</span>
            <span class="mono-pill">${esc(a.priority)} · ${esc(a.domain)}</span>
          </div>
        </div>
        <div class="action-meta">
          <strong>Trigger:</strong> ${esc(a.trigger_driver)}<br />
          <strong>Evidence &amp; Lever:</strong> ${esc(a.evidence)} <code>${esc(a.target_lever)}</code>
        </div>
        <div class="action-guardrail"><strong>Readiness Guardrail:</strong> ${esc(a.readiness_guardrail)}</div>
      </div>`
    )
    .join("");

  state.loadedTabs.add("forecast");
}

// ---------------------------------------------------------------------------
// Tab 3: Uncertainty
// ---------------------------------------------------------------------------
async function loadUncertainty() {
  const url = `/api/uncertainty?state=${state.scope}&n_sim=${$("unc-nsim").value}&corr=${$("unc-corr").value}&weight=${$("unc-weight").value}&budget_k=${state.budgetK}`;
  const data = await fetchJson(url);
  const s = data.summary;
  renderKpis("unc-kpis", [
    { label: "Median Rank IQR", value: s.median_rank_iqr.toFixed(1), sub: `Across ${s.n_counties.toLocaleString()} counties` },
    { label: "Mean Top-10% MCSE", value: s.mean_mc_se_top10pct.toFixed(4), sub: `Max: ${s.max_mc_se_top10pct.toFixed(4)}`, accent: "violet" },
    { label: "Smoke vs Full Diff", value: s.convergence_mean_abs_diff.toFixed(4), sub: "Mean absolute freq drift", accent: "amber" },
    { label: "High-Confidence Core", value: s.high_conf_core.toLocaleString(), sub: `Selected >=80% at K=${s.budget_k}`, accent: "emerald" },
  ]);

  const cat = data.caterpillar;
  const fc = data.freq_col;
  await Plotly.react(
    "chart-unc-caterpillar",
    [
      {
        type: "scatter",
        mode: "markers",
        x: cat.map((r) => r.rank_median),
        y: cat.map((r) => `${r.county}, ${r.state}`),
        error_x: {
          type: "data",
          symmetric: false,
          array: cat.map((r) => Math.max(0, r.rank_ci_high - r.rank_median)),
          arrayminus: cat.map((r) => Math.max(0, r.rank_median - r.rank_ci_low)),
          color: "rgba(148,163,184,0.48)",
        },
        marker: { size: 9, color: cat.map((r) => r[fc]), colorscale: EMERALD_SCALE, showscale: true, colorbar: { title: "Freq", thickness: 11 } },
      },
    ],
    baseLayout({ margin: { l: 145, r: 24, t: 18, b: 48 }, xaxis: { title: "Simulated Rank (1 = Highest Burden, 95% CI)" } }),
    PLOT_CFG
  );

  await Plotly.react(
    "chart-unc-drivers",
    [
      {
        type: "bar",
        orientation: "h",
        x: data.drivers.map((d) => d.counties),
        y: data.drivers.map((d) => d.driver),
        marker: { color: ["#38bdf8", "#a855f7", "#f59e0b", "#10b981", "#f43f5e"] },
      },
    ],
    baseLayout({ margin: { l: 172, r: 24, t: 14, b: 42 }, xaxis: { title: "Counties" }, yaxis: { ticksuffix: "  " } }),
    PLOT_CFG
  );

  const eb = data.eb_scatter;
  const lo = Math.min(...eb.map((r) => Math.min(r.raw, r.eb_mean)));
  const hi = Math.max(...eb.map((r) => Math.max(r.raw, r.eb_mean)));
  await Plotly.react(
    "chart-unc-eb",
    [
      {
        type: "scatter",
        mode: "markers",
        x: eb.map((r) => r.raw),
        y: eb.map((r) => r.eb_mean),
        text: eb.map((r) => `${r.county}, ${r.state}`),
        marker: { size: 6, color: eb.map((r) => r.se), colorscale: AURORA_SCALE, opacity: 0.8 },
        showlegend: false,
      },
      { type: "scatter", mode: "lines", x: [lo, hi], y: [lo, hi], line: { dash: "dash", color: "#94a3b8" }, showlegend: false },
    ],
    baseLayout({ margin: { l: 52, r: 20, t: 14, b: 44 }, xaxis: { title: "Raw Uninsured (%)" }, yaxis: { title: "EB Shrunk (%)" } }),
    PLOT_CFG
  );
  state.loadedTabs.add("uncertainty");
}

// ---------------------------------------------------------------------------
// Tab 4: Spatial 2SFCA
// ---------------------------------------------------------------------------
async function loadSpatial() {
  const bs = $("sp-state").value || "IL";
  const url = `/api/spatial?catchment_km=${$("sp-catch").value}&decay=${$("sp-decay").value}&sigma=${$("sp-sigma").value}&border_state=${bs}`;
  const data = await fetchJson(url);

  if ($("sp-state").options.length <= 1 && data.conus_states.length) {
    $("sp-state").innerHTML = data.conus_states.map((s) => `<option value="${esc(s)}" ${s === bs ? "selected" : ""}>${esc(s)}</option>`).join("");
  }

  $("sp-supply-note").textContent = `Workforce source: ${data.supply_source}`;
  $("sp-bar-title").textContent = `${data.kpis.border_state} Border Truncation — Top 15 Shifted`;
  renderKpis("sp-kpis", [
    { label: `${data.kpis.border_state} Counties`, value: data.kpis.n_counties.toLocaleString(), sub: "CONUS centroid model" },
    { label: "Affected > 1%", value: data.kpis.affected_gt1pct.toLocaleString(), sub: "Cross-border provider gain", accent: "violet" },
    { label: "Median |% Change|", value: `${data.kpis.median_abs_chg.toFixed(2)}%`, sub: "Within-state vs open border", accent: "amber" },
    { label: "Max |% Change|", value: `${data.kpis.max_abs_chg.toFixed(1)}%`, sub: "Peak boundary distortion", accent: "crimson" },
  ]);

  const geo = await ensureGeojson();
  await Plotly.react(
    "chart-sp-map",
    [
      {
        type: "choropleth",
        geojson: geo,
        locations: data.map.county_fips,
        z: data.map.spatial_access_pcp_per_10k,
        text: data.map.county.map((c, i) => `${c}, ${data.map.state[i]}`),
        colorscale: AURORA_SCALE.slice().reverse(),
        marker: { line: { color: "rgba(15,23,42,0.7)", width: 0.25 } },
        colorbar: { title: { text: "PCP/10k" }, thickness: 12 },
      },
    ],
    baseLayout({
      margin: { l: 8, r: 8, t: 8, b: 8 },
      extra: { geo: { scope: "usa", bgcolor: "rgba(0,0,0,0)", landcolor: "#0b1326", lakecolor: "#03050a", subunitcolor: "rgba(148,163,184,0.28)" } },
    }),
    PLOT_CFG
  );

  const b15 = data.border_top15;
  await Plotly.react(
    "chart-sp-border",
    [
      { type: "bar", orientation: "h", name: "Within-State Only", y: b15.map((r) => r.county), x: b15.map((r) => r.access_within_10k), marker: { color: "#f97316" } },
      { type: "bar", orientation: "h", name: "Cross-Border Included", y: b15.map((r) => r.county), x: b15.map((r) => r.access_cross_10k), marker: { color: "#10b981" } },
    ],
    baseLayout({ margin: { l: 120, r: 20, t: 18, b: 68 }, legendBottom: true, xaxis: { title: "Effective PCPs per 10k" }, extra: { barmode: "group" } }),
    PLOT_CFG
  );
  state.loadedTabs.add("spatial");
}

// ---------------------------------------------------------------------------
// Tab 5: Allocation
// ---------------------------------------------------------------------------
async function loadAllocation() {
  const url = `/api/allocation?state=${state.scope}&budget=${$("al-budget").value}&cost_mode=${$("al-cost").value}&lam=${$("al-lam").value}&floor_pct=${$("al-floor").value}`;
  const data = await fetchJson(url);
  state.allocData = data;
  $("al-budget").max = data.max_budget;

  renderTable(
    "al-methods-table",
    [
      { key: "method", label: "Method" },
      { key: "status", label: "Status" },
      { key: "selected", label: "Counties" },
      { key: "raw_need_sum", label: "Need Sum" },
      { key: "total_cost", label: "Total Cost" },
      { key: "budget_used_pct", label: "Budget %", fmt: (v) => `${fmtNum(v)}%` },
      { key: "violations", label: "Violations" },
      { key: "group_share_pct", label: `${data.target_group} %`, fmt: (v) => `${fmtNum(v)}%` },
      { key: "mean_uncertainty", label: "Mean Unc.", fmt: (v) => fmtNum(v, 2) },
    ],
    data.methods
  );

  const valid = data.methods.filter((m) => m.status !== "infeasible" && m.mean_uncertainty != null);
  const colors = ["#38bdf8", "#a855f7", "#f59e0b", "#10b981"];
  await Plotly.react(
    "chart-al-tradeoff",
    valid.map((m, i) => ({
      type: "scatter",
      mode: "markers",
      name: m.method,
      x: [m.mean_uncertainty],
      y: [m.raw_need_sum],
      marker: { size: Math.max(12, Math.min(28, m.selected / 3)), color: colors[i % colors.length] },
      hovertemplate: `<b>${m.method}</b><br>Uncertainty: %{x:.2f}<br>Need Sum: %{y:.1f}<br>Selected: ${m.selected}<extra></extra>`,
    })),
    baseLayout({ margin: { l: 58, r: 24, t: 18, b: 68 }, legendBottom: true, xaxis: { title: "Mean Uncertainty Proxy" }, yaxis: { title: "Captured Need Sum" } }),
    PLOT_CFG
  );

  const geo = await ensureGeojson();
  const sm = data.selected_map;
  await Plotly.react(
    "chart-al-map",
    [
      {
        type: "choropleth",
        geojson: geo,
        locations: sm.county_fips,
        z: sm.access_burden_score_raw,
        text: sm.county.map((c, i) => `${c}, ${sm.state[i]}`),
        colorscale: AURORA_SCALE,
        marker: { line: { color: "#03050a", width: 0.4 } },
        colorbar: { title: { text: "Need" }, thickness: 11 },
      },
    ],
    baseLayout({
      margin: { l: 8, r: 8, t: 8, b: 8 },
      extra: {
        geo:
          state.scope === "ALL"
            ? { scope: "usa", bgcolor: "rgba(0,0,0,0)", landcolor: "#0b1326", lakecolor: "#03050a", subunitcolor: "rgba(148,163,184,0.28)" }
            : { scope: "usa", fitbounds: "locations", visible: false, bgcolor: "rgba(0,0,0,0)" },
      },
    }),
    PLOT_CFG
  );
  state.loadedTabs.add("allocation");
}

// ---------------------------------------------------------------------------
// Tab 6: Custom CSV & Risk Lab
// ---------------------------------------------------------------------------
async function renderLabOutput(data, label) {
  $("lab-result-label").textContent = label;
  const k = data.kpis;
  const m = data.model_metrics;
  renderKpis("lab-kpis", [
    { label: "Residents", value: k.n_residents.toLocaleString(), sub: k.source_label },
    { label: "Preventive Uptake", value: `${(k.preventive_uptake * 100).toFixed(1)}%`, sub: `Median travel ${k.median_travel_min.toFixed(0)}m`, accent: "emerald" },
    { label: "Hold-Out ROC-AUC", value: m.roc_auc.toFixed(3), sub: `ECE ${m.ece.toFixed(4)} (slope ${m.slope.toFixed(2)})`, accent: "violet" },
    { label: "Severe Shortage Areas", value: `${k.severe_shortage_areas} / ${k.n_areas}`, sub: `Top-10% Prec ${(m.precision_at_top_decile * 100).toFixed(1)}%`, accent: "crimson" },
  ]);

  await Plotly.react(
    "chart-lab-hist",
    [{ type: "bar", x: data.travel_histogram.map((b) => b.x), y: data.travel_histogram.map((b) => b.count), marker: { color: "#38bdf8" } }],
    baseLayout({ margin: { l: 48, r: 16, t: 18, b: 44 }, xaxis: { title: "Travel Minutes" }, yaxis: { title: "Residents" } }),
    PLOT_CFG
  );

  const cal = data.calibration;
  const mx = Math.max(0.1, ...cal.map((c) => Math.max(c.mean_predicted, c.observed_rate))) * 1.08;
  await Plotly.react(
    "chart-lab-cal",
    [
      { type: "scatter", mode: "lines", x: [0, mx], y: [0, mx], line: { dash: "dash", color: "#94a3b8" }, name: "Perfect" },
      { type: "scatter", mode: "lines+markers", x: cal.map((c) => c.mean_predicted), y: cal.map((c) => c.observed_rate), line: { color: "#10b981", width: 2.8 }, name: "Model Deciles" },
    ],
    baseLayout({ margin: { l: 50, r: 16, t: 18, b: 62 }, legendBottom: true, xaxis: { title: "Predicted Risk" }, yaxis: { title: "Observed Rate" } }),
    PLOT_CFG
  );

  const fairRows = data.fairness.insurance || data.fairness.sex || [];
  renderTable(
    "lab-fairness-table",
    Object.keys(fairRows[0] || { group: "" }).map((col) => ({ key: col, label: col })),
    fairRows
  );
}

async function runLabSynthetic() {
  const data = await fetchJson("/api/lab/synthetic", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      n_residents: 4000,
      seed: 42,
      model_type: $("lab-model").value,
      class_weight: $("lab-cw").value,
      calibrate: $("lab-cal").value,
    }),
  });
  await renderLabOutput(data, "Seeded Synthetic Teaching Benchmark (4,000 residents)");
  state.loadedTabs.add("lab");
}

// ---------------------------------------------------------------------------
// Tab Navigation & Event Wiring
// ---------------------------------------------------------------------------
async function switchTab(tabId) {
  state.tab = tabId;
  document.querySelectorAll(".nav-pill").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabId}`));

  if (tabId === "explore" && !state.loadedTabs.has("explore")) await loadExplorer();
  else if (tabId === "forecast" && !state.loadedTabs.has("forecast")) await loadForecast();
  else if (tabId === "uncertainty" && !state.loadedTabs.has("uncertainty")) await loadUncertainty();
  else if (tabId === "spatial" && !state.loadedTabs.has("spatial")) await loadSpatial();
  else if (tabId === "allocation" && !state.loadedTabs.has("allocation")) await loadAllocation();
  else if (tabId === "lab" && !state.loadedTabs.has("lab")) await runLabSynthetic();

  requestAnimationFrame(() => {
    document.querySelectorAll(`#tab-${tabId} .plot-box`).forEach((el) => {
      if (el.data) Plotly.Plots.resize(el);
    });
  });
}

function wireEvents() {
  document.querySelectorAll(".nav-pill").forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));

  $("global-scope").addEventListener("change", () => {
    state.scope = $("global-scope").value;
    state.loadedTabs.clear();
    switchTab(state.tab);
  });

  document.querySelectorAll(".seg-btn").forEach((btn) =>
    btn.addEventListener("click", () => {
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      state.mode = btn.dataset.mode;
      state.loadedTabs.clear();
      switchTab(state.tab);
    })
  );

  $("global-budget-k").addEventListener("change", () => {
    state.budgetK = Number($("global-budget-k").value);
    state.loadedTabs.delete("explore");
    state.loadedTabs.delete("uncertainty");
    switchTab(state.tab);
  });

  $("exp-map-layer").addEventListener("change", () => {
    state.mapLayer = $("exp-map-layer").value;
    renderExplorerMap();
  });

  $("county-search").addEventListener("change", () => {
    const m = $("county-search").value.match(/\((\d{5})\)\s*$/);
    if (m) {
      state.selectedFips = m[1];
      loadCountySpotlight(m[1]);
      if (state.tab === "forecast") loadForecast();
    }
  });

  $("btn-jump-forecast").addEventListener("click", () => {
    state.loadedTabs.delete("forecast");
    switchTab("forecast");
  });

  $("btn-dl-ranked").addEventListener("click", () => {
    if (!state.exploreData?.ranked_table?.length) return;
    const cols = Object.keys(state.exploreData.ranked_table[0]);
    const csv = [cols.join(","), ...state.exploreData.ranked_table.map((r) => cols.map((c) => JSON.stringify(r[c] ?? "")).join(","))].join("\n");
    downloadBlob(csv, `accesskit_ranked_${state.scope.toLowerCase()}.csv`, "text/csv");
  });

  // Forecast controls
  let fcTimer = null;
  const syncFc = () => {
    $("val-damping").textContent = Number($("fc-damping").value).toFixed(2);
    $("val-dunins").textContent = `${Number($("fc-dunins").value).toFixed(1)} pp`;
    $("val-dtrpt").textContent = `${Number($("fc-dtrpt").value).toFixed(1)} pp`;
    $("val-dfood").textContent = `${Number($("fc-dfood").value).toFixed(1)} pp`;
    $("val-hpsared").textContent = `${$("fc-hpsared").value}%`;
    clearTimeout(fcTimer);
    fcTimer = setTimeout(loadForecast, 180);
  };
  ["fc-damping", "fc-dunins", "fc-dtrpt", "fc-dfood", "fc-hpsared", "fc-outcome"].forEach((id) =>
    $(id).addEventListener("input", syncFc)
  );

  $("btn-dl-brief").addEventListener("click", () => {
    if (state.forecastData) downloadBlob(state.forecastData.brief_md, `accesskit_brief_${state.forecastData.focus.county_fips}.md`, "text/markdown");
  });
  $("btn-dl-forecasts").addEventListener("click", () => {
    if (state.forecastData) downloadBlob(state.forecastData.forecasts_csv, `accesskit_forecasts_${state.scope.toLowerCase()}.csv`, "text/csv");
  });

  // Uncertainty, Spatial, Allocation controls
  ["unc-nsim", "unc-corr", "unc-weight"].forEach((id) => $(id).addEventListener("change", loadUncertainty));

  ["sp-catch", "sp-decay", "sp-sigma", "sp-state"].forEach((id) =>
    $(id).addEventListener("input", () => {
      $("val-sp-catch").textContent = `${$("sp-catch").value} km`;
      $("val-sp-sigma").textContent = `${$("sp-sigma").value} km`;
      loadSpatial();
    })
  );

  ["al-budget", "al-cost", "al-lam", "al-floor"].forEach((id) =>
    $(id).addEventListener("input", () => {
      $("val-al-budget").textContent = $("al-budget").value;
      $("val-al-lam").textContent = Number($("al-lam").value).toFixed(2);
      $("val-al-floor").textContent = `${$("al-floor").value}%`;
      loadAllocation();
    })
  );
  $("btn-dl-alloc").addEventListener("click", () => {
    if (state.allocData?.selected_csv) downloadBlob(state.allocData.selected_csv, "accesskit_robust_milp.csv", "text/csv");
  });

  // Custom CSV Lab
  $("btn-run-synthetic").addEventListener("click", runLabSynthetic);
  $("lab-upload-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const resFile = $("up-res").files[0];
    const areaFile = $("up-area").files[0];
    if (!resFile || !areaFile) {
      $("lab-status").textContent = "Please attach both residents.csv and areas.csv.";
      return;
    }
    const fd = new FormData();
    fd.append("residents", resFile);
    fd.append("areas", areaFile);
    if ($("up-prov").files[0]) fd.append("providers", $("up-prov").files[0]);
    fd.append("model_type", $("lab-model").value);
    fd.append("class_weight", $("lab-cw").value);
    fd.append("calibrate", $("lab-cal").value);
    try {
      $("lab-status").textContent = "Validating and scoring uploaded CSVs locally...";
      const data = await fetchJson("/api/lab/upload", { method: "POST", body: fd });
      $("lab-status").textContent = "Upload validated and scored cleanly.";
      await renderLabOutput(data, "User-Uploaded CSV Dataset (100% Local)");
    } catch (err) {
      $("lab-status").textContent = err.message;
    }
  });
}

(async () => {
  wireEvents();
  await initBootstrap();
  await loadExplorer();
})();
