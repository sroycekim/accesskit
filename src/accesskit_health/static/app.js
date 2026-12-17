// accesskit-health Standalone Frontend Controller
import { initReportController } from "./report.js?v=0.5.2-hl2";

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

const GLOSSARY_ITEMS = [
  { term: "Access Burden Score (0–100)", cat: "Scoring", def: "Equal-weight mean of available component percentile ranks across uninsured adults (ACCESS2), transport barriers (LACKTRPT), food insecurity (FOODINSECU), fair/poor health (GHLTH), and HRSA HPSA density per 100k. Higher = greater priority need." },
  { term: "Access Burden Distribution", cat: "Scoring", def: "Histogram shown on the Explorer right panel when viewing a single state. The X-axis is the Access Burden Score bin (0–100) and the Y-axis is the number of counties in each bin, with a dashed rose line marking the Top-K priority cutoff." },
  { term: "Strict v0.4 vs. Legacy v0.3", cat: "Scoring", def: "Strict v0.4 ranks counties using unrounded floating-point scores, breaks ties deterministically by county FIPS, preserves missing HRSA scores as NaN, and masks missing population in state averages. Legacy v0.3 reproduces pre-rounding ties and zero-coerced HRSA scores for auditing." },
  { term: "Top-K & Boundary Tie Policy", cat: "Scoring", def: "Top-K sets the fixed priority county budget (e.g., Top 50, 100, or 250). Explicit boundary tie policies prevent arbitrary row-order selection when multiple counties tie right at the K-th score cutoff." },
  { term: "County 360° Polar Fingerprint", cat: "Scoring", def: "Eight-axis percentile radar comparing the selected county (crimson) against the active scope median (teal dotted ring) across PLACES survey barriers, HRSA HPSA scores, and household broadband deficit." },
  { term: "CDC PLACES & Missing HRSN (657 Counties)", cat: "Data", def: "CDC modeled county estimates (2025 release covers 2,956 counties across 48 states + DC; KY and PA absent). About 657 counties omit optional Health-Related Social Needs (food/transport/housing), creating tail-selection distortion if un-audited." },
  { term: "HRSA Tri-Discipline HPSAs & MUA/P", cat: "Data", def: "Federal Health Professional Shortage Area designations across Primary Care, Mental Health, and Dental plus Medically Underserved Areas/Populations (IMU < 62). Absence of designation reflects application history, not guaranteed adequate care." },
  { term: "CHR&R Clinical & Workforce Matrix", cat: "Data", def: "County Health Rankings & Roadmaps 2024–2025 external dataset contributing Medicare Preventable Hospital Stays (/100k), Life Expectancy, Premature Death YPLL, AMA PCP/NP supply, household broadband %, and % rurality." },
  { term: "Empirical Bayes (EB) Shrinkage", cat: "Uncertainty", def: "DerSimonian-Laird normal-normal shrinkage pooling noisy low-population county estimates or historical slopes toward the state/national prior mean according to inverse variance weights." },
  { term: "Monte Carlo Rank IQR & MCSE", cat: "Uncertainty", def: "Propagates CDC PLACES 95% confidence bounds and weight perturbations across N simulated draws. Rank IQR measures how many rank positions a county swings; MCSE checks Monte Carlo convergence." },
  { term: "6-Wave Longitudinal Panel (2018–2023)", cat: "Forecast", def: "Harmonized panel combining 2020–2025 CDC PLACES releases (BRFSS 2018–2023) to fit Empirical-Bayes county trend slopes and run walk-forward 2023 hold-out backtests." },
  { term: "Geometric Trend Damping (φ)", cat: "Forecast", def: "Damping factor in (0, 1] attenuating historical slopes over 1, 2, 5, and 10 years via cumulative factor sum_{k=1..h} φ^k so 10-year projections remain conservative with properly widening confidence cones." },
  { term: "Counterfactual Policy Levers", cat: "Forecast", def: "Scenario sliders recomputing shifted component percentile ranks against the empirical baseline CDF with phased implementation lag (1Y 45%, 2Y 75%, 5Y/10Y 100%). Represents screening sensitivity, not causal efficacy." },
  { term: "Exact Additive Driver Attribution", cat: "Forecast", def: "Decomposes a county's score vs. scope median benchmark into signed feature contributions with zero residual error (|Base + ΣΔ − Score| < 10⁻⁹), displayed on the Forecast Waterfall." },
  { term: "Hold-Out Clinical XAI & PDP", cat: "Forecast", def: "HistGradientBoostingRegressor trained on clean training splits predicting external CHR&R outcomes, explained via hold-out Permutation Importance, county local perturbation shifts, and 1D Partial Dependence curves." },
  { term: "Readiness-Checked Action Playbook", cat: "Forecast", def: "Translates top positive drivers, trajectory regime, HRSA multi-discipline shortages, and CHR&R broadband/rural readiness (e.g., <75% broadband guardrail) into 0–1 yr, 1–2 yr, and 5–10 yr actions." },
  { term: "2SFCA & E2SFCA Spatial Access", cat: "Spatial", def: "Two-Step Floating Catchment Area models computing effective primary-care physicians per 10,000 residents within geodesic catchment radii under Gaussian, stepped zone, or uniform distance decay." },
  { term: "Administrative Border Truncation", cat: "Spatial", def: "Bias quantified by compare_border_effect() when state boundaries artificially block cross-border physicians or patient demand—causing artificial shortage deserts along state lines." },
  { term: "Exact MILP & Robust MILP (λ)", cat: "Spatial", def: "Mixed-integer linear knapsack optimization maximizing captured county need subject to budget and rural/small-county equity floors, minus λ times measurement uncertainty proxy." },
  { term: "Calibrated Risk, Brier & ECE", cat: "Uncertainty", def: "Missed preventive-care probabilities audited via ROC-AUC, Brier score, Expected Calibration Error (ECE), calibration slope/intercept, and subgroup fairness tables across insurance/sex." },
];

const state = {
  tab: "explore",
  scope: "ALL",
  mode: "strict",
  budgetK: 100,
  mapLayer: "access_burden_score",
  selectedFips: "",
  pickerState: "ALL",
  desiredBorderState: "",
  allCounties: [],
  countyByFips: new Map(),
  centroidCache: new Map(),
  mapResetSeq: { exp: 0, sp: 0, al: 0 },
  suggestMatches: [],
  suggestIdx: -1,
  hintsEnabled: localStorage.getItem("ak_hints") !== "0",
  glossaryCat: "All",
  geojson: null,
  bootstrap: null,
  exploreData: null,
  countySpotlight: null,
  forecastData: null,
  uncertaintyData: null,
  spatialData: null,
  allocData: null,
  labData: null,
  labLabel: "",
  glossaryItems: GLOSSARY_ITEMS,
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

function axTitle(text) {
  return { title: { text, standoff: 10, font: { size: 12, color: "#cbd5e1" } } };
}

function baseLayout(opts = {}) {
  return {
    autosize: true,
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(15, 23, 42, 0.45)",
    font: { family: "'Plus Jakarta Sans', sans-serif", color: "#e2e8f0", size: 12 },
    margin: opts.margin || { l: 58, r: 24, t: 24, b: opts.legendBottom ? 72 : 52 },
    hoverlabel: { bgcolor: "#070c18", bordercolor: "#38bdf8", font: { family: "'Plus Jakarta Sans', sans-serif", color: "#f8fafc", size: 12 } },
    xaxis: { gridcolor: "rgba(148,163,184,0.10)", zerolinecolor: "rgba(148,163,184,0.22)", automargin: true, ...(opts.xaxis || {}) },
    yaxis: { gridcolor: "rgba(148,163,184,0.10)", zerolinecolor: "rgba(148,163,184,0.22)", automargin: true, ...(opts.yaxis || {}) },
    ...(opts.legendBottom
      ? {
          legend: {
            orientation: "h",
            yanchor: "top",
            y: -0.22,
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
const MAP_PLOT_CFG = { responsive: true, displayModeBar: false, scrollZoom: true };

function computeGeoBounds(geojson, locations, extraPadDeg = 0) {
  if (!geojson?.features?.length || !locations?.length) return null;
  const fipsSet = new Set(locations.map((f) => String(f).padStart(5, "0")));
  let minLo = Infinity, maxLo = -Infinity, minLa = Infinity, maxLa = -Infinity;
  const walk = (coords) => {
    if (!Array.isArray(coords)) return;
    if (typeof coords[0] === "number" && typeof coords[1] === "number") {
      const lo = coords[0];
      const la = coords[1];
      if (lo <= 0 && lo >= -180 && la >= 15 && la <= 75) {
        if (lo < minLo) minLo = lo;
        if (lo > maxLo) maxLo = lo;
        if (la < minLa) minLa = la;
        if (la > maxLa) maxLa = la;
      }
      return;
    }
    for (const c of coords) walk(c);
  };
  for (const feat of geojson.features) {
    const id = String(feat.id ?? feat.properties?.FIPS ?? "").padStart(5, "0");
    if (fipsSet.has(id)) walk(feat.geometry?.coordinates);
  }
  if (!Number.isFinite(minLo) || !Number.isFinite(minLa)) return null;
  const padLo = Math.max(0.25, (maxLo - minLo) * 0.12) + extraPadDeg;
  const padLa = Math.max(0.20, (maxLa - minLa) * 0.12) + extraPadDeg;
  return { lonRange: [minLo - padLo, maxLo + padLo], latRange: [minLa - padLa, maxLa + padLa] };
}

function computeCountyCentroid(geojson, fips) {
  if (!fips || !geojson?.features?.length) return null;
  const norm = String(fips).padStart(5, "0");
  if (state.centroidCache.has(norm)) return state.centroidCache.get(norm);
  const feat = geojson.features.find((f) => String(f.id ?? f.properties?.FIPS ?? "").padStart(5, "0") === norm);
  if (!feat) return null;
  let minLo = Infinity, maxLo = -Infinity, minLa = Infinity, maxLa = -Infinity;
  const walk = (coords) => {
    if (!Array.isArray(coords)) return;
    if (typeof coords[0] === "number" && typeof coords[1] === "number") {
      const lo = coords[0], la = coords[1];
      if (lo <= 0 && lo >= -180 && la >= 15 && la <= 75) {
        if (lo < minLo) minLo = lo;
        if (lo > maxLo) maxLo = lo;
        if (la < minLa) minLa = la;
        if (la > maxLa) maxLa = la;
      }
      return;
    }
    for (const c of coords) walk(c);
  };
  walk(feat.geometry?.coordinates);
  if (!Number.isFinite(minLo) || !Number.isFinite(minLa)) return null;
  const pt = { lon: (minLo + maxLo) / 2, lat: (minLa + maxLa) / 2 };
  state.centroidCache.set(norm, pt);
  return pt;
}

function buildSelectedCountyTraces(geojson, availableLocations, isSingleState) {
  const fips = state.selectedFips;
  if (!fips || !geojson || !Array.isArray(availableLocations) || !availableLocations.includes(fips)) {
    return [];
  }
  const meta = state.countyByFips.get(fips);
  const label = meta ? `${meta.county}, ${meta.state}` : fips;
  const centroid = computeCountyCentroid(geojson, fips);
  const traces = [
    {
      type: "choropleth",
      geojson,
      locations: [fips],
      z: [1],
      showscale: false,
      colorscale: [
        [0, "rgba(255,255,255,0.20)"],
        [1, "rgba(255,255,255,0.20)"],
      ],
      marker: { line: { color: "#ffffff", width: isSingleState ? 3.2 : 2.6 } },
      hoverinfo: "skip",
      showlegend: false,
      meta: { isHighlight: true, kind: "outline" },
    },
  ];
  if (centroid) {
    traces.push(
      {
        type: "scattergeo",
        lon: [centroid.lon],
        lat: [centroid.lat],
        mode: "markers",
        marker: {
          size: isSingleState ? 22 : 18,
          symbol: "circle-open",
          color: "#ffffff",
          line: { color: "#ffffff", width: 2.2 },
        },
        hoverinfo: "skip",
        showlegend: false,
        meta: { isHighlight: true, kind: "ring" },
      },
      {
        type: "scattergeo",
        lon: [centroid.lon],
        lat: [centroid.lat],
        mode: "markers+text",
        marker: {
          size: isSingleState ? 9 : 8,
          symbol: "circle",
          color: "#ffffff",
          line: { color: "#03050a", width: 2.2 },
        },
        text: [label],
        textposition: "top center",
        textfont: { family: "'Space Grotesk', sans-serif", size: 11, color: "#ffffff" },
        hoverinfo: "skip",
        showlegend: false,
        meta: { isHighlight: true, kind: "pin" },
      }
    );
  }
  return traces;
}

function preserveCurrentGeoView(divId, geoLayout) {
  const el = $(divId);
  const g = el?._fullLayout?.geo;
  if (!g) return geoLayout;
  if (g.projection?.type === "mercator" && Array.isArray(g.lonaxis?.range) && Array.isArray(g.lataxis?.range)) {
    geoLayout.lonaxis = { ...(geoLayout.lonaxis || {}), range: g.lonaxis.range.map(Number) };
    geoLayout.lataxis = { ...(geoLayout.lataxis || {}), range: g.lataxis.range.map(Number) };
  } else if (g.projection?.scale != null) {
    geoLayout.projection = { ...(geoLayout.projection || {}), scale: Number(g.projection.scale) };
    if (g.center?.lon != null && g.center?.lat != null) {
      geoLayout.center = { lon: Number(g.center.lon), lat: Number(g.center.lat) };
    }
  }
  return geoLayout;
}

function zoomGeoMap(divId, factor) {
  const el = $(divId);
  if (!el || !el._fullLayout?.geo) return;
  const geo = el._fullLayout.geo;
  if (geo.projection?.type === "mercator" && Array.isArray(geo.lonaxis?.range) && Array.isArray(geo.lataxis?.range)) {
    const [lo0, lo1] = geo.lonaxis.range.map(Number);
    const [la0, la1] = geo.lataxis.range.map(Number);
    const midLo = (lo0 + lo1) / 2;
    const midLa = (la0 + la1) / 2;
    const hLo = Math.max(0.08, Math.min(45, (lo1 - lo0) / (2 * factor)));
    const hLa = Math.max(0.06, Math.min(30, (la1 - la0) / (2 * factor)));
    Plotly.relayout(divId, {
      "geo.lonaxis.range": [midLo - hLo, midLo + hLo],
      "geo.lataxis.range": [midLa - hLa, midLa + hLa],
    });
    return;
  }
  const cur = Number(geo.projection?.scale || 1);
  const next = Math.max(1, Math.min(14, Number((cur * factor).toFixed(2))));
  Plotly.relayout(divId, { "geo.projection.scale": next });
}

function initPrivacyHostBanner() {
  const badge = $("privacy-host-badge");
  if (!badge) return;
  const host = (window.location.hostname || "").toLowerCase();
  const isLocal = host === "127.0.0.1" || host === "localhost" || host === "::1" || host === "[::1]";
  badge.classList.toggle("local", isLocal);
  badge.classList.toggle("remote", !isLocal);
  badge.textContent = isLocal
    ? `LOCAL SESSION (${host}) · FILES STAY ON THIS MACHINE`
    : `REMOTE HOST (${host || "cloud"}) · DO NOT UPLOAD SENSITIVE MEDICAL DATA HERE`;
}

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

// ---------------------------------------------------------------------------
// Hover-Delay Tooltip Engine + Glossary
// ---------------------------------------------------------------------------
function initTooltipEngine() {
  const tip = $("ak-tooltip");
  const titleEl = $("ak-tooltip-title");
  const bodyEl = $("ak-tooltip-body");
  let timer = null;
  let activeHost = null;

  const hide = () => {
    clearTimeout(timer);
    timer = null;
    activeHost = null;
    tip.classList.remove("visible");
    tip.setAttribute("aria-hidden", "true");
  };

  const syncBtn = () => {
    const btn = $("toggle-hints");
    btn.classList.toggle("active", state.hintsEnabled);
    btn.setAttribute("aria-pressed", state.hintsEnabled ? "true" : "false");
    btn.textContent = state.hintsEnabled ? "Hints: ON" : "Hints: OFF";
  };
  syncBtn();

  $("toggle-hints").addEventListener("click", () => {
    state.hintsEnabled = !state.hintsEnabled;
    localStorage.setItem("ak_hints", state.hintsEnabled ? "1" : "0");
    syncBtn();
    if (!state.hintsEnabled) hide();
  });

  document.addEventListener("pointerover", (ev) => {
    if (!state.hintsEnabled) return;
    const host = ev.target?.closest?.("[data-tip]");
    if (!host || host === activeHost) return;
    hide();
    activeHost = host;
    timer = setTimeout(() => {
      if (!state.hintsEnabled || activeHost !== host) return;
      const r = host.getBoundingClientRect();
      titleEl.textContent = host.getAttribute("data-tip-title") || "";
      bodyEl.textContent = host.getAttribute("data-tip") || "";
      tip.classList.add("visible");
      tip.setAttribute("aria-hidden", "false");
      const tw = tip.offsetWidth || 300;
      const th = tip.offsetHeight || 90;
      let left = Math.min(window.innerWidth - tw - 12, Math.max(12, r.left));
      let top = r.bottom + 8;
      if (top + th > window.innerHeight - 12) {
        top = Math.max(12, r.top - th - 8);
      }
      tip.style.left = `${left}px`;
      tip.style.top = `${top}px`;
    }, 420);
  });

  document.addEventListener("pointerout", (ev) => {
    if (activeHost && !activeHost.contains(ev.relatedTarget)) hide();
  });
  document.addEventListener("scroll", hide, true);
  document.addEventListener("mousedown", hide);
}

function renderGlossary() {
  const q = ($("glossary-search")?.value || "").trim().toLowerCase();
  const cat = state.glossaryCat;
  const items = GLOSSARY_ITEMS.filter((it) => {
    const catOk = cat === "All" || it.cat === cat;
    const qOk = !q || it.term.toLowerCase().includes(q) || it.def.toLowerCase().includes(q) || it.cat.toLowerCase().includes(q);
    return catOk && qOk;
  });
  $("glossary-grid").innerHTML = items.length
    ? items
        .map(
          (it) => `
          <div class="glossary-card">
            <div class="glossary-hdr">
              <span class="glossary-term">${esc(it.term)}</span>
              <span class="mono-pill accent">${esc(it.cat)}</span>
            </div>
            <div class="glossary-def">${esc(it.def)}</div>
          </div>`
        )
        .join("")
    : `<div class="card-sub">No glossary terms matched your filter.</div>`;
}

function renderKpis(containerId, cards) {
  $(containerId).innerHTML = cards
    .map(
      (c) => `
      <div class="kpi-card ${c.accent || ""}"
        ${c.tip ? `data-tip-title="${esc(c.label)}" data-tip="${esc(c.tip)}"` : ""}>
        <div class="kpi-lbl">${esc(c.label)}</div>
        <div class="kpi-val">${esc(c.value)}</div>
        <div class="kpi-sub">${esc(c.sub || "")}</div>
      </div>`
    )
    .join("");
}

function highlightSelectedRows() {
  const fips = state.selectedFips;
  document.querySelectorAll("table.ak-table tbody tr[data-fips]").forEach((tr) => {
    tr.classList.toggle("selected-row", Boolean(fips) && tr.dataset.fips === fips);
  });
}

function renderTable(containerId, cols, rows, onRowClick, rowKey = "county_fips") {
  if (!rows || !rows.length) {
    $(containerId).innerHTML = `<div class="card-sub" style="padding:1rem;">No rows available.</div>`;
    return;
  }
  const thead = cols.map((c) => `<th>${esc(c.label)}</th>`).join("");
  const tbody = rows
    .map((r, idx) => {
      const fips = rowKey && r[rowKey] ? String(r[rowKey]) : "";
      const isSel = Boolean(fips) && fips === state.selectedFips;
      const cls = [onRowClick ? "clickable" : "", isSel ? "selected-row" : ""].filter(Boolean).join(" ");
      const tds = cols.map((c) => `<td>${esc(c.fmt ? c.fmt(r[c.key], r) : r[c.key] ?? "—")}</td>`).join("");
      return `<tr class="${cls}" data-idx="${idx}"${fips ? ` data-fips="${esc(fips)}"` : ""}>${tds}</tr>`;
    })
    .join("");
  $(containerId).innerHTML = `<table class="ak-table"><thead><tr>${thead}</tr></thead><tbody>${tbody}</tbody></table>`;
  if (onRowClick) {
    $(containerId)
      .querySelectorAll("tbody tr")
      .forEach((tr) => tr.addEventListener("click", () => onRowClick(rows[Number(tr.dataset.idx)])));
  }
}

function wirePlotClick(divId, getFips) {
  const el = $(divId);
  if (!el) return;
  el.removeAllListeners?.("plotly_click");
  el.on("plotly_click", (ev) => {
    const fips = getFips(ev?.points?.[0]);
    if (fips) selectCountyGlobal(fips);
  });
}

// ---------------------------------------------------------------------------
// Bootstrap, Cascading State+County Picker, Search & Cross-Tab Sync
// ---------------------------------------------------------------------------
async function initBootstrap() {
  const boot = await fetchJson("/api/bootstrap");
  state.bootstrap = boot;
  $("version-badge").textContent = `v${boot.version}`;

  const sel = $("global-scope");
  sel.innerHTML = `<option value="ALL">National (All)</option>` + boot.states.map((s) => `<option value="${esc(s)}">${esc(s)}</option>`).join("");

  state.allCounties = boot.all_counties || [];
  state.countyByFips = new Map(state.allCounties.map((c) => [c.fips, c]));
  populatePickerStateOptions(boot.states || []);
  if (!state.selectedFips && state.allCounties.length) {
    state.selectedFips = state.allCounties[0].fips;
  }
  populateCountySelect(state.pickerState);
  updateFocusBar();

  const f = boot.fusion;
  const pills = [
    { txt: `${f.n_counties.toLocaleString()} Counties · ${f.n_states} States/DC`, cls: "accent", title: "PLACES 2025 Geographic Scope", tip: "Total counties and states/DC included in the active CDC PLACES 2025 release." },
    ...(f.n_panel_rows ? [{ txt: `PLACES Panel 2018–2023 (${f.n_panel_rows.toLocaleString()} rows)`, cls: "accent", title: "Longitudinal Trend Panel", tip: "6 historical CDC PLACES county waves used to estimate Empirical-Bayes trajectories and backtests." }] : []),
    ...(f.n_hrsa_multi ? [{ txt: `HRSA PC+MH+DH+MUA (${f.n_hrsa_multi.toLocaleString()} counties)`, cls: "accent", title: "HRSA Tri-Discipline & MUA", tip: "Merged Primary Care, Mental Health, and Dental HPSAs plus Medically Underserved Areas." }] : []),
    ...(f.n_chrr ? [{ txt: `CHR&R 2024–2025 (${f.n_chrr.toLocaleString()} counties)`, cls: "accent", title: "CHR&R Clinical Context", tip: "20 clinical, workforce, broadband, and rural indicators with 2024->2025 changes." }] : []),
    { txt: `KY & PA absent in PLACES 2025 · ${f.n_missing_hrsn} missing HRSN`, cls: "warn", title: "Data Coverage Caveat", tip: "CDC PLACES 2025 omits Kentucky and Pennsylvania, and 657 counties lack optional food/transportation questions." },
  ];
  $("fusion-pills").innerHTML = pills
    .map((p) => `<span class="mono-pill ${p.cls}" data-tip-title="${esc(p.title)}" data-tip="${esc(p.tip)}">${esc(p.txt)}</span>`)
    .join("");

  renderTable(
    "methods-ledger-table",
    [
      { key: "dataset", label: "Federal Dataset" },
      { key: "agency", label: "Agency" },
      { key: "coverage", label: "Coverage & Scope" },
      { key: "role", label: "Role in Observatory" },
    ],
    boot.ledger,
    null,
    ""
  );
  renderGlossary();
}

function populatePickerStateOptions(states) {
  const el = $("picker-state");
  if (!el) return;
  el.innerHTML = `<option value="ALL">All States</option>` + states.map((s) => `<option value="${esc(s)}">${esc(s)}</option>`).join("");
  el.value = state.pickerState;
}

function populateCountySelect(stateFilter = state.pickerState) {
  const source = state.allCounties.length ? state.allCounties : state.exploreData?.county_index || [];
  if (!source.length) return;
  const filtered = stateFilter && stateFilter !== "ALL" ? source.filter((c) => c.state === stateFilter) : source;
  const sel = $("county-select");
  sel.innerHTML = filtered.length
    ? filtered
        .map((c, idx) => {
          const rank = c.rank || idx + 1;
          const label = stateFilter === "ALL" ? `${c.state} — ${c.county} (${c.fips})` : `${c.county}, ${c.state} (${c.fips})`;
          return `<option value="${esc(c.fips)}">#${rank} · ${esc(label)} [${c.score.toFixed(1)}]</option>`;
        })
        .join("")
    : `<option value="">No counties in state</option>`;
  if (filtered.some((c) => c.fips === state.selectedFips)) {
    sel.value = state.selectedFips;
  } else if (filtered.length) {
    sel.value = filtered[0].fips;
  }
}

function updateFocusBar() {
  const meta = state.countyByFips.get(state.selectedFips);
  const lblEl = $("focus-county-label");
  const metaEl = $("focus-county-meta");
  const scopeBtn = $("btn-focus-scope-state");
  if (!lblEl || !metaEl || !scopeBtn) return;
  if (!meta) {
    lblEl.textContent = state.selectedFips || "No county selected";
    metaEl.textContent = "—";
    return;
  }
  lblEl.textContent = `${meta.county}, ${meta.state} (${meta.fips})`;
  metaEl.textContent = `National #${meta.rank.toLocaleString()} · Burden ${meta.score.toFixed(1)} / 100`;
  scopeBtn.textContent = state.scope === meta.state ? "Reset Scope: National" : `Filter Scope: ${meta.state}`;
}

function closeSuggestions() {
  const pop = $("county-suggestions");
  if (!pop) return;
  pop.classList.remove("open");
  pop.setAttribute("aria-hidden", "true");
  state.suggestIdx = -1;
}

function renderSuggestions() {
  const pop = $("county-suggestions");
  if (!pop) return;
  const matches = state.suggestMatches;
  if (!matches.length) {
    pop.innerHTML = `<div class="suggest-empty">No U.S. counties match your query. Try a county name (e.g. Elmore), state code (AL), or 5-digit FIPS.</div>`;
  } else {
    pop.innerHTML = matches
      .map(
        (c, i) => `
        <div class="suggest-item ${i === state.suggestIdx ? "active" : ""}" role="option" data-fips="${esc(c.fips)}">
          <span><strong>${esc(c.county)}, ${esc(c.state)}</strong> <span class="card-sub">(${esc(c.fips)})</span></span>
          <span class="suggest-meta">#${c.rank} · ${c.score.toFixed(1)}</span>
        </div>`
      )
      .join("");
    pop.querySelectorAll(".suggest-item").forEach((item) =>
      item.addEventListener("pointerdown", (ev) => {
        ev.preventDefault();
        commitSearchSelection(item.dataset.fips);
      })
    );
  }
  pop.classList.add("open");
  pop.setAttribute("aria-hidden", "false");
}

function updateSearchSuggestions(openIfEmpty = false) {
  const inp = $("county-search");
  const q = (inp?.value || "").trim().toLowerCase();
  if (!q && !openIfEmpty) {
    state.suggestMatches = [];
    closeSuggestions();
    return;
  }
  const list = state.allCounties;
  if (!q) {
    state.suggestMatches = list.slice(0, 12);
    state.suggestIdx = 0;
    renderSuggestions();
    return;
  }
  const scored = [];
  for (const c of list) {
    const cname = c.county.toLowerCase();
    const st = c.state.toLowerCase();
    const lbl = c.label.toLowerCase();
    let tier = 9;
    if (c.fips.startsWith(q) || cname.startsWith(q)) tier = 0;
    else if (st === q || `${cname}, ${st}`.startsWith(q)) tier = 1;
    else if (lbl.includes(q)) tier = 2;
    if (tier < 9) scored.push({ tier, c });
  }
  scored.sort((a, b) => a.tier - b.tier || a.c.rank - b.c.rank);
  state.suggestMatches = scored.slice(0, 12).map((x) => x.c);
  state.suggestIdx = state.suggestMatches.length ? 0 : -1;
  renderSuggestions();
}

async function commitSearchSelection(fips) {
  const meta = state.countyByFips.get(fips);
  closeSuggestions();
  if (!meta) return;
  const inp = $("county-search");
  if (inp) inp.value = `${meta.county}, ${meta.state}`;
  await selectCountyGlobal(meta.fips, { fromSearch: true });
}

async function applyStateScope(newScope, preferredFips = "") {
  const scope = (newScope || "ALL").toUpperCase();
  state.scope = scope;
  state.pickerState = scope;
  if ($("global-scope")) $("global-scope").value = scope;
  if ($("picker-state")) $("picker-state").value = scope;
  if ($("county-search")) $("county-search").value = "";

  populateCountySelect(scope);

  let nextFips = "";
  const prefMeta = preferredFips ? state.countyByFips.get(String(preferredFips).padStart(5, "0")) : null;
  const curMeta = state.selectedFips ? state.countyByFips.get(state.selectedFips) : null;
  if (prefMeta && (scope === "ALL" || prefMeta.state === scope)) {
    nextFips = prefMeta.fips;
  } else if (curMeta && (scope === "ALL" || curMeta.state === scope)) {
    nextFips = curMeta.fips;
  } else {
    const first = scope === "ALL" ? state.allCounties[0] : state.allCounties.find((c) => c.state === scope);
    nextFips = first?.fips || "";
  }
  if (nextFips) {
    state.selectedFips = nextFips;
    if ($("county-select")) $("county-select").value = nextFips;
  }

  const borderSt = scope !== "ALL" ? scope : state.countyByFips.get(state.selectedFips)?.state || state.desiredBorderState;
  if (borderSt) {
    state.desiredBorderState = borderSt;
    const spEl = $("sp-state");
    if (spEl && [...spEl.options].some((o) => o.value === borderSt)) spEl.value = borderSt;
  }

  updateFocusBar();
  state.loadedTabs.clear();
  await switchTab(state.tab);
}

async function selectCountyGlobal(fips, opts = {}) {
  if (!fips) return;
  const norm = String(fips).padStart(5, "0");
  const meta = state.countyByFips.get(norm) || state.countyByFips.get(fips);
  if (!meta) return;

  if (!opts.fromSearch && $("county-search")) {
    $("county-search").value = "";
  }

  if (state.scope !== "ALL" && meta.state !== state.scope) {
    await applyStateScope(meta.state, meta.fips);
    return;
  }

  state.selectedFips = meta.fips;
  state.pickerState = state.scope;
  if ($("picker-state")) $("picker-state").value = state.scope;
  populateCountySelect(state.scope);
  if ($("county-select")) $("county-select").value = meta.fips;
  updateFocusBar();

  state.desiredBorderState = meta.state;
  const spEl = $("sp-state");
  let borderChanged = false;
  if (spEl && [...spEl.options].some((o) => o.value === meta.state)) {
    borderChanged = spEl.value !== meta.state;
    spEl.value = meta.state;
  } else if (state.spatialData?.kpis?.border_state !== meta.state) {
    borderChanged = true;
  }

  highlightSelectedRows();
  if (state.tab === "explore") {
    await Promise.all([loadCountySpotlight(meta.fips), renderExplorerMap(false)]);
  }
  if (state.tab === "forecast") {
    await loadForecast();
  } else {
    state.loadedTabs.delete("forecast");
  }
  if (state.tab === "spatial") {
    if (borderChanged) await loadSpatial();
    else await renderSpatialMap(false);
  } else if (borderChanged) {
    state.loadedTabs.delete("spatial");
  }
  if (state.tab === "allocation") {
    await renderAllocationMap(false);
  }
}

// ---------------------------------------------------------------------------
// Tab 1: Explorer
// ---------------------------------------------------------------------------
async function loadExplorer() {
  const url = `/api/explore?state=${encodeURIComponent(state.scope)}&mode=${state.mode}&budget_k=${state.budgetK}`;
  const data = await fetchJson(url);
  state.exploreData = data;

  if (!state.selectedFips || (state.scope !== "ALL" && !data.county_index.some((c) => c.fips === state.selectedFips))) {
    state.selectedFips = data.county_index[0]?.fips || "";
  }
  if (!state.allCounties.length && data.county_index?.length) {
    state.allCounties = data.county_index.map((c, idx) => ({ ...c, rank: idx + 1 }));
    state.countyByFips = new Map(state.allCounties.map((c) => [c.fips, c]));
  }
  const activeMeta = state.countyByFips.get(state.selectedFips);
  if (activeMeta && state.scope !== "ALL") state.pickerState = activeMeta.state;
  else if (activeMeta && state.pickerState !== "ALL") state.pickerState = activeMeta.state;
  if ($("picker-state")) $("picker-state").value = state.pickerState;
  populateCountySelect(state.pickerState);
  updateFocusBar();

  const k = data.kpis;
  renderKpis("exp-kpis", [
    { label: "Counties Analyzed", value: k.n_counties.toLocaleString(), sub: state.scope === "ALL" ? "48 States + DC" : `State: ${state.scope}`, accent: "", tip: "Total counties with valid CDC PLACES records inside the current Geography Scope." },
    { label: "Population Covered", value: fmtPop(k.population), sub: `${k.population.toLocaleString()} residents`, accent: "violet", tip: "Sum of CDC PLACES county total populations in active scope." },
    { label: `Selected Top-${k.selected_count}`, value: `K=${k.budget_k}`, sub: k.cutoff_score != null ? `Score cutoff ${k.cutoff_score.toFixed(1)}/100` : "", accent: "amber", tip: "Counties selected at your Top-K priority cutoff under the active boundary tie policy." },
    { label: "Tri-Discipline HPSAs", value: k.tri_shortage_counties.toLocaleString(), sub: ">=3 of PC / MH / DH / MUA", accent: "crimson", tip: "Counties holding 3 or 4 overlapping federal shortage designations across Primary Care, Mental Health, Dental, and MUA/P." },
    {
      label: k.median_prev_hosp != null ? "Median Prev. Hosp." : "Median Uninsured",
      value: k.median_prev_hosp != null ? Math.round(k.median_prev_hosp).toLocaleString() : `${fmtNum(k.median_uninsured)}%`,
      sub: k.median_prev_hosp != null ? "CHR&R stays / 100k Medicare" : "Adults 18–64 crude prevalence",
      accent: "emerald",
      tip: k.median_prev_hosp != null ? "Median CHR&R preventable inpatient hospital stays per 100,000 Medicare enrollees (independent non-BRFSS benchmark)." : "Median CDC PLACES adult uninsured prevalence across counties.",
    },
  ]);

  const d = data.audit_diff;
  $("audit-diff-cards").innerHTML = [
    { lbl: `Top-${k.budget_k} Jaccard (Strict vs Legacy)`, val: d.jaccard.toFixed(3), sub: `${d.overlap} overlapping counties`, tip: "Set overlap (intersection / union) between Strict v0.4 and Legacy v0.3 Top-K lists. 1.000 means identical selection." },
    { lbl: "Rank-Shifted Counties", val: d.rank_shifted.toLocaleString(), sub: "Pre-rounding & tie policy impact", tip: "Number of counties whose within-scope rank changes once rounding distortion and input-order ties are fixed." },
    { lbl: "HRSA Zero-Coerced", val: d.zero_coerced.toLocaleString(), sub: "Missing HPSA scores coerced to 0 in v0.3", tip: "Counties lacking a Primary Care HPSA score that Legacy coerced to 0 instead of preserving as missing." },
  ]
    .map(
      (x) => `<div class="mini-chip" data-tip-title="${esc(x.lbl)}" data-tip="${esc(x.tip)}"><div class="mini-chip-lbl">${esc(x.lbl)}</div><div class="mini-chip-val">${esc(x.val)}</div><div class="card-sub">${esc(x.sub)}</div></div>`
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
    (row) => selectCountyGlobal(row.county_fips),
    "county_fips"
  );

  await Promise.all([renderExplorerMap(false), renderExplorerRight(), loadCountySpotlight(state.selectedFips)]);
  state.loadedTabs.add("explore");
}

async function renderExplorerMap(forceReset = false) {
  if (!state.exploreData) return;
  const geo = await ensureGeojson();
  const m = state.exploreData.map;
  const layer = state.mapLayer;
  const vals = m[layer] || m.access_burden_score;
  const labels = (m.county || []).map((c, i) => `${c}, ${m.state[i]} (${m.county_fips[i]})`);

  const isSingleState = state.scope !== "ALL";
  const trace = {
    type: "choropleth",
    geojson: geo,
    locations: m.county_fips,
    z: vals,
    text: labels,
    colorscale: AURORA_SCALE,
    zmin: layer === "access_burden_score" || layer === "compound_shortage_index" ? 0 : undefined,
    zmax: layer === "access_burden_score" || layer === "compound_shortage_index" ? 100 : undefined,
    marker: { line: { color: "rgba(15,23,42,0.82)", width: isSingleState ? 0.9 : 0.45 } },
    colorbar: { title: { text: layer === "access_burden_score" ? "Burden" : "Value", font: { size: 11 } }, thickness: 12, len: 0.78 },
    hovertemplate: "<b>%{text}</b><br>Value: %{z:.1f}<br><i>Click to inspect county</i><extra></extra>",
  };

  if (forceReset) state.mapResetSeq.exp += 1;
  const bounds = isSingleState ? computeGeoBounds(geo, m.county_fips) : null;
  const geoLayout =
    state.scope === "ALL"
      ? { scope: "usa", bgcolor: "rgba(0,0,0,0)", landcolor: "#0b1326", lakecolor: "#03050a", subunitcolor: "rgba(148,163,184,0.28)" }
      : bounds
        ? {
            scope: "north america",
            projection: { type: "mercator" },
            lonaxis: { range: bounds.lonRange },
            lataxis: { range: bounds.latRange },
            showland: true,
            landcolor: "#0b1326",
            showlakes: true,
            lakecolor: "#03050a",
            showsubunits: true,
            subunitcolor: "rgba(148,163,184,0.20)",
            countrycolor: "rgba(148,163,184,0.20)",
            bgcolor: "rgba(0,0,0,0)",
          }
        : { scope: "usa", fitbounds: "locations", visible: false, bgcolor: "rgba(0,0,0,0)" };

  const scopeChanged = state.lastExpMapScope !== state.scope;
  state.lastExpMapScope = state.scope;
  if (!forceReset && !scopeChanged) preserveCurrentGeoView("chart-exp-map", geoLayout);
  const layout = baseLayout({
    margin: { l: 8, r: 8, t: 8, b: 8 },
    extra: { dragmode: "pan", uirevision: `${state.scope}-${state.mapResetSeq.exp}`, geo: geoLayout },
  });
  const plotFn = forceReset || scopeChanged ? Plotly.newPlot : Plotly.react;
  const traces = [trace, ...buildSelectedCountyTraces(geo, m.county_fips, isSingleState)];
  await plotFn("chart-exp-map", traces, layout, MAP_PLOT_CFG);

  wirePlotClick("chart-exp-map", (pt) => pt?.location);
}

async function renderExplorerRight() {
  if (!state.exploreData) return;
  if (state.scope === "ALL") {
    $("exp-right-title").textContent = "State Burden & Population Landscape (Top 30)";
    $("exp-right-sub").textContent = "Tile area = population; color = population-weighted Access Burden Score (higher = greater priority need).";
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
    await Plotly.react("chart-exp-treemap", [trace], baseLayout({ margin: { l: 8, r: 8, t: 8, b: 8 } }), PLOT_CFG);
    const tmEl = $("chart-exp-treemap");
    tmEl?.removeAllListeners?.("plotly_click");
    tmEl?.on("plotly_click", (ev) => {
      const st = ev?.points?.[0]?.label;
      if (st) applyStateScope(st);
    });
    return;
  }

  $("exp-right-title").textContent = `${state.scope} Access Burden Distribution`;
  $("exp-right-sub").textContent = `Histogram of how many counties in ${state.scope} fall into each Access Burden Score bin (0 = lowest burden, 100 = highest). Dashed line marks the Top-K cutoff.`;
  const scores = (state.exploreData.map.access_burden_score_raw || state.exploreData.map.access_burden_score).filter((v) => v != null);
  const cutoff = state.exploreData.kpis.cutoff_score;
  const shapes = cutoff != null ? [{ type: "line", yref: "paper", y0: 0, y1: 1, x0: cutoff, x1: cutoff, line: { color: "#f43f5e", dash: "dash", width: 2 } }] : [];
  const annotations = cutoff != null ? [{ x: cutoff, y: 0.96, yref: "paper", xanchor: "right", showarrow: false, text: `Top-${state.exploreData.kpis.selected_count} cutoff (${cutoff.toFixed(1)})`, font: { size: 11, color: "#fda4af" }, bgcolor: "rgba(3,5,10,0.75)" }] : [];

  return Plotly.react(
    "chart-exp-treemap",
    [{ type: "histogram", x: scores, nbinsx: 18, marker: { color: "#38bdf8", line: { color: "#03050a", width: 1 } }, opacity: 0.9, name: "Counties" }],
    baseLayout({
      margin: { l: 58, r: 22, t: 24, b: 56 },
      xaxis: axTitle("Access Burden Score (0 = Lowest, 100 = Highest Burden)"),
      yaxis: axTitle("Number of Counties"),
      extra: { shapes, annotations },
    }),
    PLOT_CFG
  );
}

async function loadCountySpotlight(fips) {
  if (!fips) return;
  const d = await fetchJson(`/api/county/${encodeURIComponent(fips)}?state=${state.scope}&mode=${state.mode}`);
  state.countySpotlight = d;
  $("radar-county-title").textContent = `${d.county}, ${d.state} (${d.county_fips}) — 360° Fingerprint`;

  if (d.radar.length >= 3) {
    const theta = [...d.radar.map((r) => r.axis), d.radar[0].axis];
    const rCounty = [...d.radar.map((r) => r.county_pct), d.radar[0].county_pct];
    const rMed = [...d.radar.map((r) => r.median_pct), d.radar[0].median_pct];
    await Plotly.react(
      "chart-exp-radar",
      [
        { type: "scatterpolar", r: rMed, theta, fill: "toself", fillcolor: "rgba(20,184,166,0.12)", line: { color: "#14b8a6", width: 2, dash: "dot" }, name: "Scope Median" },
        { type: "scatterpolar", r: rCounty, theta, fill: "toself", fillcolor: "rgba(244,63,94,0.26)", line: { color: "#f43f5e", width: 2.8 }, name: `${d.county}, ${d.state}` },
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
      { type: "bar", name: "Scope Median", x: d.ci_profile.map((x) => x.measure), y: d.ci_profile.map((x) => x.scope_median), marker: { color: "#475569" } },
    ],
    baseLayout({
      margin: { l: 56, r: 20, t: 18, b: 74 },
      legendBottom: true,
      xaxis: axTitle("CDC PLACES Health & Access Measure"),
      yaxis: axTitle("Crude Prevalence (%)"),
      extra: { barmode: "group" },
    }),
    PLOT_CFG
  );

  const t = d.telemetry;
  $("county-telemetry-strip").innerHTML = [
    { lbl: "PC HPSA Max", val: t.pc_hpsa_max != null ? `${t.pc_hpsa_max.toFixed(0)}/25` : "None", tip: "Highest HRSA Primary Care HPSA shortage score (0–25) inside this county." },
    { lbl: "MH HPSA Max", val: t.mh_hpsa_max != null ? `${t.mh_hpsa_max.toFixed(0)}/25` : "None", tip: "Highest HRSA Mental Health HPSA shortage score (0–25)." },
    { lbl: "Dental HPSA", val: t.dh_hpsa_max != null ? `${t.dh_hpsa_max.toFixed(0)}/26` : "None", tip: "Highest HRSA Dental Health HPSA shortage score (0–26)." },
    { lbl: "HRSA MUA/P", val: t.mua_designated ? `Yes (${fmtNum(t.mua_min_imu)})` : "No", tip: "Designated Medically Underserved Area/Population and lowest Index of Medical Underservice score (lower IMU < 62 = higher need)." },
    { lbl: "Broadband / Rural", val: `${fmtNum(t.broadband_pct)}% / ${fmtNum(t.rural_pct)}%`, tip: "CHR&R share of households with broadband internet and percentage of county population living in rural areas." },
  ]
    .map((x) => `<div class="mini-chip" data-tip-title="${esc(x.lbl)}" data-tip="${esc(x.tip)}"><div class="mini-chip-lbl">${esc(x.lbl)}</div><div class="mini-chip-val">${esc(x.val)}</div></div>`)
    .join("");
}

// ---------------------------------------------------------------------------
// Tab 2: Forecast & XAI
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
  syncCountySelectionQuiet(f.county_fips);

  const regAccent = { "Accelerating Crisis": "crimson", "Chronic High Burden": "amber", "Emerging Watchlist": "violet" }[f.regime] || "emerald";
  renderKpis("fc-kpis", [
    { label: "Baseline (2025)", value: f.current_score.toFixed(1), sub: `EB trend ${f.annual_slope_eb >= 0 ? "+" : ""}${f.annual_slope_eb.toFixed(2)}/yr (${f.n_history_waves} waves)`, tip: "Current 2025 Access Burden Score plus Empirical-Bayes shrunk historical annual slope." },
    { label: "Short-Term (+1Y → +2Y)", value: `${f.proj_1y.toFixed(1)} → ${f.proj_2y.toFixed(1)}`, sub: "Calendar 2026–2027", accent: "violet", tip: "1-year and 2-year damped trajectory forecasts under current trend momentum." },
    { label: "Long-Term (+5Y → +10Y)", value: `${f.proj_5y.toFixed(1)} → ${f.proj_10y.toFixed(1)}`, sub: `95% PI width: ${f.ci95_width_10y.toFixed(1)} pts`, accent: "amber", tip: "5-year and 10-year damped projections with combined measurement + random-walk 95% interval width." },
    { label: "Counterfactual (10Y)", value: f.counterfactual_10y.toFixed(1), sub: `Policy gain: ${f.policy_gain_10y >= 0 ? "+" : ""}${f.policy_gain_10y.toFixed(1)} pts`, accent: "emerald", tip: "10-year score under your active counterfactual policy sliders relative to the baseline projection." },
    {
      label: f.regime,
      value: data.backtest ? `MAE ${data.backtest.mae.toFixed(2)}` : f.regime,
      sub: data.backtest ? `2023 hold-out 95% cov: ${(data.backtest.coverage_95 * 100).toFixed(1)}%` : "Single-wave prior",
      accent: regAccent,
      tip: "Trajectory classification regime plus real 2018–2022 -> 2023 walk-forward hold-out MAE and 95% empirical coverage.",
    },
  ]);

  $("fc-fan-title").textContent = `Multi-Horizon Forecast Fan — ${f.county}, ${f.state}`;
  $("fc-delta-pill").textContent = `2035 Baseline ${f.proj_10y.toFixed(1)} → Policy ${f.counterfactual_10y.toFixed(1)} (${f.policy_gain_10y >= 0 ? "+" : ""}${f.policy_gain_10y.toFixed(1)} pts)`;

  // Reflect county data availability on policy sliders (e.g. 657 counties omit LACKTRPT & FOODINSECU).
  const avail = data.available_levers || {};
  const toggleLever = (inputId, boxId, valId, ok, fmtFn) => {
    const inp = $(inputId);
    const box = $(boxId);
    const vEl = $(valId);
    if (!inp || !box || !vEl) return;
    inp.disabled = !ok;
    box.classList.toggle("disabled-lever", !ok);
    vEl.textContent = ok ? fmtFn(inp.value) : "N/A in PLACES 2025";
  };
  toggleLever("fc-dunins", "box-dunins", "val-dunins", avail.access2_pct !== false, (v) => `${Number(v).toFixed(1)} pp`);
  toggleLever("fc-dtrpt", "box-dtrpt", "val-dtrpt", avail.lacktrpt_pct !== false, (v) => `${Number(v).toFixed(1)} pp`);
  toggleLever("fc-dfood", "box-dfood", "val-dfood", avail.foodinsecu_pct !== false, (v) => `${Number(v).toFixed(1)} pp`);
  toggleLever("fc-hpsared", "box-hpsared", "val-hpsared", avail.hpsa !== false, (v) => `${v}%`);

  const yrs = data.trajectory.map((t) => t.year);
  const fanTraces = [];
  if (data.history?.length) {
    fanTraces.push({
      type: "scatter",
      x: data.history.map((h) => h.year),
      y: data.history.map((h) => h.score),
      customdata: data.history.map((h) => h.raw_proxy ?? h.score),
      mode: "lines+markers",
      name: "Historical Trend (2020–2025, anchored)",
      line: { color: "#c084fc", width: 2.6 },
      marker: { size: 7, color: "#c084fc" },
      hovertemplate: "Year %{x}: <b>%{y:.1f}</b> (4-metric proxy: %{customdata:.1f})<extra></extra>",
    });
  }
  fanTraces.push(
    { type: "scatter", x: [...yrs, ...yrs.slice().reverse()], y: [...data.trajectory.map((t) => t.ci95_high), ...data.trajectory.map((t) => t.ci95_low).reverse()], fill: "toself", fillcolor: "rgba(56,189,248,0.12)", line: { color: "rgba(0,0,0,0)" }, hoverinfo: "skip", name: "95% Prediction Cone" },
    { type: "scatter", x: [...yrs, ...yrs.slice().reverse()], y: [...data.trajectory.map((t) => t.ci80_high), ...data.trajectory.map((t) => t.ci80_low).reverse()], fill: "toself", fillcolor: "rgba(56,189,248,0.24)", line: { color: "rgba(0,0,0,0)" }, hoverinfo: "skip", name: "80% Prediction Cone" },
    { type: "scatter", x: yrs, y: data.trajectory.map((t) => t.projected_score), mode: "lines+markers", name: "Baseline (Do-Nothing, Damped φ)", line: { color: "#38bdf8", width: 3.2 }, marker: { size: 9, color: "#38bdf8" } },
    { type: "scatter", x: yrs, y: data.trajectory.map((t) => t.counterfactual_score), mode: "lines+markers", fill: "tonexty", fillcolor: "rgba(16,185,129,0.16)", name: "Policy Counterfactual (Active Levers)", line: { color: "#10b981", width: 3, dash: "dash" }, marker: { size: 8, symbol: "diamond", color: "#10b981" } }
  );
  await Plotly.react(
    "chart-fc-fan",
    fanTraces,
    baseLayout({
      margin: { l: 58, r: 22, t: 20, b: 82 },
      legendBottom: true,
      xaxis: axTitle("Calendar Release Year (Observed 2020–2025 · Forecast 2026–2035)"),
      yaxis: { ...axTitle("Access Burden Score (0–100)"), range: [0, 105] },
      extra: { hovermode: "x unified", shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 65, y1: 65, line: { color: "rgba(244,63,94,0.5)", dash: "dot", width: 1.5 } }] },
    }),
    PLOT_CFG
  );

  const wf = data.waterfall;
  $("fc-wf-err").textContent = `Err ${wf.sum_check_error.toExponential(1)}`;
  const wfX = ["Benchmark", ...wf.drivers.map((d) => d.label.replace(" (18-64)", "")), "County Score"];
  const wfM = ["absolute", ...wf.drivers.map(() => "relative"), "total"];
  const wfY = [wf.base_score, ...wf.drivers.map((d) => d.contribution), wf.county_score];
  const wfText = [wf.base_score.toFixed(1), ...wf.drivers.map((d) => `${d.contribution >= 0 ? "+" : ""}${d.contribution.toFixed(1)}`), wf.county_score.toFixed(1)];
  await Plotly.react(
    "chart-fc-waterfall",
    [{ type: "waterfall", x: wfX, y: wfY, measure: wfM, text: wfText, textposition: "outside", increasing: { marker: { color: "#f43f5e" } }, decreasing: { marker: { color: "#10b981" } }, totals: { marker: { color: "#38bdf8" } }, connector: { line: { color: "rgba(148,163,184,0.35)", width: 1.2 } } }],
    baseLayout({
      margin: { l: 56, r: 20, t: 24, b: 84 },
      xaxis: axTitle("Scoring Component Contribution"),
      yaxis: { ...axTitle("Access Burden Points"), range: [0, Math.max(112, wf.county_score + 16)] },
    }),
    PLOT_CFG
  );

  const regimes = [...new Set(data.quadrant.map((r) => r.regime))];
  const qTraces = regimes.map((reg) => {
    const sub = data.quadrant.filter((r) => r.regime === reg);
    return {
      type: "scatter",
      mode: "markers",
      name: reg,
      x: sub.map((r) => r.current_score),
      y: sub.map((r) => r.delta_5y),
      customdata: sub.map((r) => r.county_fips),
      text: sub.map((r) => `${r.county}, ${r.state}`),
      marker: { color: REGIME_COLORS[reg] || "#38bdf8", size: sub.map((r) => Math.max(5, Math.min(18, Math.sqrt(r.population || 25000) / 30))), opacity: 0.72 },
      hovertemplate: "<b>%{text}</b><br>2025: %{x:.1f} | +5Y Δ: %{y:+.2f}<extra></extra>",
    };
  });
  const fPt = data.quadrant.find((r) => r.county_fips === f.county_fips);
  if (fPt) {
    qTraces.push({ type: "scatter", mode: "markers", name: `${f.county} (Focus)`, x: [fPt.current_score], y: [fPt.delta_5y], marker: { size: 16, symbol: "star", color: "#facc15", line: { color: "#03050a", width: 1.5 } } });
  }
  await Plotly.react(
    "chart-fc-quadrant",
    qTraces,
    baseLayout({
      margin: { l: 60, r: 20, t: 18, b: 82 },
      legendBottom: true,
      xaxis: axTitle("Current Access Burden Score (2025)"),
      yaxis: axTitle("Projected 5-Year Change (pts)"),
      extra: { shapes: [{ type: "line", yref: "paper", y0: 0, y1: 1, x0: 65, x1: 65, line: { color: "rgba(248,250,252,0.4)", dash: "dash" } }] },
    }),
    PLOT_CFG
  );
  wirePlotClick("chart-fc-quadrant", (pt) => pt?.customdata);

  if (data.xai) {
    const xai = data.xai;
    $("fc-xai-title").textContent = `Hold-Out XAI -> ${xai.target_label}`;
    $("fc-xai-sub").textContent = `HistGradientBoosting Hold-Out R² = ${xai.metrics.r2.toFixed(2)} · Spearman ρ = ${xai.metrics.spearman_rho.toFixed(2)} · ${xai.caveat}`;

    const imps = xai.importances.slice().reverse();
    await Plotly.react(
      "chart-fc-xai",
      [{ type: "bar", orientation: "h", x: imps.map((r) => r.importance_mean), y: imps.map((r) => r.label), error_x: { type: "data", array: imps.map((r) => r.importance_std), color: "#94a3b8" }, marker: { color: imps.map((r) => r.importance_mean), colorscale: AURORA_SCALE } }],
      baseLayout({ margin: { l: 190, r: 24, t: 18, b: 54 }, xaxis: axTitle("Hold-Out Permutation R² Drop"), yaxis: { ticksuffix: "  ", ...axTitle("") } }),
      PLOT_CFG
    );

    const locs = (xai.local_explanations || []).slice().reverse();
    await Plotly.react(
      "chart-fc-local",
      [{ type: "bar", orientation: "h", x: locs.map((r) => r.local_effect), y: locs.map((r) => r.label), marker: { color: locs.map((r) => (r.local_effect >= 0 ? "#f43f5e" : "#10b981")) } }],
      baseLayout({ margin: { l: 190, r: 24, t: 16, b: 50 }, xaxis: axTitle(`Local Outcome Shift vs. Median (${f.county})`), yaxis: { ticksuffix: "  ", ...axTitle("") } }),
      PLOT_CFG
    );

    const pdp = xai.pdp || [];
    await Plotly.react(
      "chart-fc-pdp",
      [{ type: "scatter", mode: "lines+markers", x: pdp.map((p) => p.x), y: pdp.map((p) => p.y_mean), line: { color: "#a855f7", width: 3 }, marker: { size: 6 } }],
      baseLayout({ margin: { l: 68, r: 24, t: 16, b: 52 }, xaxis: axTitle(pdp[0]?.label ? `1D Partial Dependence: ${pdp[0].label}` : "Top Predictor"), yaxis: axTitle("Mean Predicted Outcome") }),
      PLOT_CFG
    );
  }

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

function syncCountySelectionQuiet(fips) {
  if (!fips) return;
  state.selectedFips = fips;
  const meta = state.countyByFips.get(fips);
  if (meta) {
    state.pickerState = meta.state;
    if ($("picker-state")) $("picker-state").value = meta.state;
    populateCountySelect(meta.state);
    state.desiredBorderState = meta.state;
  }
  const sel = $("county-select");
  if (sel && [...sel.options].some((o) => o.value === fips)) sel.value = fips;
  updateFocusBar();
}

// ---------------------------------------------------------------------------
// Tab 3: Uncertainty
// ---------------------------------------------------------------------------
async function loadUncertainty() {
  const url = `/api/uncertainty?state=${state.scope}&n_sim=${$("unc-nsim").value}&corr=${$("unc-corr").value}&weight=${$("unc-weight").value}&budget_k=${state.budgetK}`;
  const data = await fetchJson(url);
  state.uncertaintyData = data;
  const s = data.summary;
  renderKpis("unc-kpis", [
    { label: "Median Rank IQR", value: s.median_rank_iqr.toFixed(1), sub: `Across ${s.n_counties.toLocaleString()} counties`, tip: "Median interquartile range of simulated county ranks across Monte Carlo draws." },
    { label: "Mean Top-10% MCSE", value: s.mean_mc_se_top10pct.toFixed(4), sub: `Max: ${s.max_mc_se_top10pct.toFixed(4)}`, accent: "violet", tip: "Average Monte Carlo Standard Error on Top-10% selection probabilities (lower = well-converged simulation)." },
    { label: "Smoke vs Full Diff", value: s.convergence_mean_abs_diff.toFixed(4), sub: "Mean absolute freq drift", accent: "amber", tip: "Stability difference between subset draws and full draws." },
    { label: "High-Confidence Core", value: s.high_conf_core.toLocaleString(), sub: `Selected >=80% at K=${s.budget_k}`, accent: "emerald", tip: "Counties appearing inside the Top-K priority set in at least 80% of all noisy draws." },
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
        customdata: cat.map((r) => r.county_fips),
        error_x: { type: "data", symmetric: false, array: cat.map((r) => Math.max(0, r.rank_ci_high - r.rank_median)), arrayminus: cat.map((r) => Math.max(0, r.rank_median - r.rank_ci_low)), color: "rgba(148,163,184,0.48)" },
        marker: { size: 9, color: cat.map((r) => r[fc]), colorscale: EMERALD_SCALE, showscale: true, colorbar: { title: "Freq", thickness: 11 } },
      },
    ],
    baseLayout({ margin: { l: 150, r: 24, t: 18, b: 54 }, xaxis: axTitle("Simulated Rank (1 = Highest Burden, 95% Interval)"), yaxis: axTitle("County") }),
    PLOT_CFG
  );
  wirePlotClick("chart-unc-caterpillar", (pt) => pt?.customdata);

  await Plotly.react(
    "chart-unc-drivers",
    [{ type: "bar", orientation: "h", x: data.drivers.map((d) => d.counties), y: data.drivers.map((d) => d.driver), marker: { color: ["#38bdf8", "#a855f7", "#f59e0b", "#10b981", "#f43f5e"] } }],
    baseLayout({ margin: { l: 175, r: 24, t: 14, b: 48 }, xaxis: axTitle("Number of Counties"), yaxis: { ticksuffix: "  ", ...axTitle("") } }),
    PLOT_CFG
  );

  const eb = data.eb_scatter;
  const lo = Math.min(...eb.map((r) => Math.min(r.raw, r.eb_mean)));
  const hi = Math.max(...eb.map((r) => Math.max(r.raw, r.eb_mean)));
  await Plotly.react(
    "chart-unc-eb",
    [
      { type: "scatter", mode: "markers", x: eb.map((r) => r.raw), y: eb.map((r) => r.eb_mean), customdata: eb.map((r) => r.county_fips), text: eb.map((r) => `${r.county}, ${r.state}`), marker: { size: 6, color: eb.map((r) => r.se), colorscale: AURORA_SCALE, opacity: 0.8 }, showlegend: false },
      { type: "scatter", mode: "lines", x: [lo, hi], y: [lo, hi], line: { dash: "dash", color: "#94a3b8" }, showlegend: false },
    ],
    baseLayout({ margin: { l: 58, r: 20, t: 14, b: 50 }, xaxis: axTitle("Raw PLACES Uninsured (%)"), yaxis: axTitle("Empirical-Bayes Shrunk (%)") }),
    PLOT_CFG
  );
  wirePlotClick("chart-unc-eb", (pt) => pt?.customdata);

  renderTable(
    "unc-ranked-table",
    [
      { key: "county", label: "County" },
      { key: "state", label: "State" },
      { key: "county_fips", label: "FIPS" },
      { key: "rank_median", label: "Median Rank", fmt: (v) => fmtNum(v, 0) },
      { key: "rank_iqr", label: "Rank IQR", fmt: (v) => fmtNum(v, 1) },
      { key: fc, label: `Top-${s.budget_k} Freq`, fmt: (v) => (v == null ? "—" : `${(Number(v) * 100).toFixed(1)}%`) },
      { key: "access_burden_score", label: "Burden", fmt: (v) => fmtNum(v, 1) },
      { key: "primary_instability_driver", label: "Primary Driver" },
    ],
    (data.table || []).slice(0, 100),
    (row) => selectCountyGlobal(row.county_fips),
    "county_fips"
  );
  state.loadedTabs.add("uncertainty");
}

// ---------------------------------------------------------------------------
// Tab 4: Spatial 2SFCA
// ---------------------------------------------------------------------------
async function renderSpatialMap(forceReset = false) {
  const data = state.spatialData;
  if (!data) return;
  const geo = await ensureGeojson();
  const isSingleState = state.scope !== "ALL";
  const focusStateFips =
    isSingleState
      ? state.allCounties.filter((c) => c.state === state.scope).map((c) => c.fips)
      : [];
  const bounds = focusStateFips.length ? computeGeoBounds(geo, focusStateFips, 1.2) : null;
  if (forceReset) state.mapResetSeq.sp += 1;
  const scopeChanged = state.lastSpMapScope !== state.scope;
  state.lastSpMapScope = state.scope;
  const geoLayout = bounds
    ? {
        scope: "north america",
        projection: { type: "mercator" },
        lonaxis: { range: bounds.lonRange },
        lataxis: { range: bounds.latRange },
        showland: true,
        landcolor: "#0b1326",
        showsubunits: true,
        subunitcolor: "rgba(148,163,184,0.24)",
        bgcolor: "rgba(0,0,0,0)",
      }
    : { scope: "usa", bgcolor: "rgba(0,0,0,0)", landcolor: "#0b1326", lakecolor: "#03050a", subunitcolor: "rgba(148,163,184,0.28)" };
  if (!forceReset && !scopeChanged) preserveCurrentGeoView("chart-sp-map", geoLayout);
  const plotFn = forceReset || scopeChanged ? Plotly.newPlot : Plotly.react;
  const baseTrace = {
    type: "choropleth",
    geojson: geo,
    locations: data.map.county_fips,
    z: data.map.spatial_access_pcp_per_10k,
    text: data.map.county.map((c, i) => `${c}, ${data.map.state[i]}`),
    colorscale: AURORA_SCALE.slice().reverse(),
    marker: { line: { color: "rgba(15,23,42,0.82)", width: isSingleState ? 0.75 : 0.4 } },
    colorbar: { title: { text: "PCP/10k" }, thickness: 12 },
  };
  await plotFn(
    "chart-sp-map",
    [baseTrace, ...buildSelectedCountyTraces(geo, data.map.county_fips, isSingleState)],
    baseLayout({
      margin: { l: 8, r: 8, t: 8, b: 8 },
      extra: {
        dragmode: "pan",
        uirevision: `${state.scope}-${state.mapResetSeq.sp}`,
        geo: geoLayout,
      },
    }),
    MAP_PLOT_CFG
  );
  wirePlotClick("chart-sp-map", (pt) => pt?.location);
}

async function loadSpatial() {
  if (state.desiredBorderState && $("sp-state") && [...$("sp-state").options].some((o) => o.value === state.desiredBorderState)) {
    $("sp-state").value = state.desiredBorderState;
  }
  const bs = state.desiredBorderState || $("sp-state").value || "IL";
  const url = `/api/spatial?catchment_km=${$("sp-catch").value}&decay=${$("sp-decay").value}&sigma=${$("sp-sigma").value}&border_state=${bs}`;
  const data = await fetchJson(url);
  state.spatialData = data;

  if ($("sp-state").options.length <= 1 && data.conus_states.length) {
    $("sp-state").innerHTML = data.conus_states.map((s) => `<option value="${esc(s)}" ${s === bs ? "selected" : ""}>${esc(s)}</option>`).join("");
  }
  if ([...$("sp-state").options].some((o) => o.value === data.kpis.border_state)) {
    $("sp-state").value = data.kpis.border_state;
  }

  $("sp-supply-note").textContent = `Workforce source: ${data.supply_source} · Drag to pan, scroll or click + / − to zoom, click any county to inspect.`;
  $("sp-bar-title").textContent = `${data.kpis.border_state} Border Truncation — Top 15 Shifted`;
  renderKpis("sp-kpis", [
    { label: `${data.kpis.border_state} Counties`, value: data.kpis.n_counties.toLocaleString(), sub: "CONUS centroid model", tip: "Counties inside the selected border-effect state." },
    { label: "Affected > 1%", value: data.kpis.affected_gt1pct.toLocaleString(), sub: "Cross-border provider gain", accent: "violet", tip: "Counties whose effective primary-care supply shifts >1% when state-line truncation is removed." },
    { label: "Median |% Change|", value: `${data.kpis.median_abs_chg.toFixed(2)}%`, sub: "Within-state vs open border", accent: "amber", tip: "Median magnitude of administrative boundary distortion across counties in this state." },
    { label: "Max |% Change|", value: `${data.kpis.max_abs_chg.toFixed(1)}%`, sub: "Peak boundary distortion", accent: "crimson", tip: "Peak percentage change observed near the state border." },
  ]);

  await renderSpatialMap(false);
  const b15 = data.border_top15;
  await Plotly.react(
    "chart-sp-border",
    [
      { type: "bar", orientation: "h", name: "Within-State Only", y: b15.map((r) => r.county), x: b15.map((r) => r.access_within_10k), customdata: b15.map((r) => r.county_fips), marker: { color: "#f97316" } },
      { type: "bar", orientation: "h", name: "Cross-Border Included", y: b15.map((r) => r.county), x: b15.map((r) => r.access_cross_10k), customdata: b15.map((r) => r.county_fips), marker: { color: "#10b981" } },
    ],
    baseLayout({ margin: { l: 120, r: 20, t: 18, b: 78 }, legendBottom: true, xaxis: axTitle("Effective PCPs per 10,000 Residents"), yaxis: { ticksuffix: "  ", ...axTitle("County") }, extra: { barmode: "group" } }),
    PLOT_CFG
  );
  wirePlotClick("chart-sp-border", (pt) => pt?.customdata);

  renderTable(
    "sp-border-table",
    [
      { key: "county", label: "County" },
      { key: "county_fips", label: "FIPS" },
      { key: "population", label: "Population", fmt: (v) => (v == null ? "—" : Math.round(v).toLocaleString()) },
      { key: "access_within_10k", label: "Within-State PCP / 10k", fmt: (v) => fmtNum(v, 2) },
      { key: "access_cross_10k", label: "Cross-Border PCP / 10k", fmt: (v) => fmtNum(v, 2) },
      { key: "border_pct_change", label: "Border Shift (%)", fmt: (v) => (v == null ? "—" : `${Number(v) >= 0 ? "+" : ""}${Number(v).toFixed(1)}%`) },
    ],
    (data.border_table || []).slice(0, 100),
    (row) => selectCountyGlobal(row.county_fips),
    "county_fips"
  );
  state.loadedTabs.add("spatial");
}

// ---------------------------------------------------------------------------
// Tab 5: Allocation
// ---------------------------------------------------------------------------
async function renderAllocationMap(forceReset = false) {
  const data = state.allocData;
  if (!data) return;
  const geo = await ensureGeojson();
  const sm = data.selected_map;
  const isSingleState = state.scope !== "ALL";
  const bounds = isSingleState ? computeGeoBounds(geo, sm.county_fips) : null;
  if (forceReset) state.mapResetSeq.al += 1;
  const scopeChanged = state.lastAlMapScope !== state.scope;
  state.lastAlMapScope = state.scope;
  const geoLayout =
    state.scope === "ALL"
      ? { scope: "usa", bgcolor: "rgba(0,0,0,0)", landcolor: "#0b1326", lakecolor: "#03050a", subunitcolor: "rgba(148,163,184,0.28)" }
      : bounds
        ? {
            scope: "north america",
            projection: { type: "mercator" },
            lonaxis: { range: bounds.lonRange },
            lataxis: { range: bounds.latRange },
            showland: true,
            landcolor: "#0b1326",
            showsubunits: true,
            subunitcolor: "rgba(148,163,184,0.20)",
            bgcolor: "rgba(0,0,0,0)",
          }
        : { scope: "usa", fitbounds: "locations", visible: false, bgcolor: "rgba(0,0,0,0)" };
  if (!forceReset && !scopeChanged) preserveCurrentGeoView("chart-al-map", geoLayout);
  const plotFn = forceReset || scopeChanged ? Plotly.newPlot : Plotly.react;
  const baseTrace = {
    type: "choropleth",
    geojson: geo,
    locations: sm.county_fips,
    z: sm.access_burden_score_raw,
    text: sm.county.map((c, i) => `${c}, ${sm.state[i]}`),
    colorscale: AURORA_SCALE,
    marker: { line: { color: "#03050a", width: isSingleState ? 0.85 : 0.45 } },
    colorbar: { title: { text: "Need" }, thickness: 11 },
  };
  await plotFn(
    "chart-al-map",
    [baseTrace, ...buildSelectedCountyTraces(geo, sm.county_fips, isSingleState)],
    baseLayout({
      margin: { l: 8, r: 8, t: 8, b: 8 },
      extra: {
        dragmode: "pan",
        uirevision: `${state.scope}-${state.mapResetSeq.al}`,
        geo: geoLayout,
      },
    }),
    MAP_PLOT_CFG
  );
  wirePlotClick("chart-al-map", (pt) => pt?.location);
}

async function loadAllocation() {
  const url = `/api/allocation?state=${state.scope}&budget=${$("al-budget").value}&cost_mode=${$("al-cost").value}&lam=${$("al-lam").value}&floor_pct=${$("al-floor").value}`;
  const data = await fetchJson(url);
  state.allocData = data;
  $("al-budget").max = data.max_budget;
  $("val-al-budget").textContent = $("al-budget").value;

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
    baseLayout({ margin: { l: 64, r: 24, t: 18, b: 78 }, legendBottom: true, xaxis: axTitle("Mean Uncertainty Proxy (Lower = More Certain)"), yaxis: axTitle("Captured Need Score Sum") }),
    PLOT_CFG
  );

  await renderAllocationMap(false);
  renderTable(
    "al-selected-table",
    [
      { key: "county", label: "County" },
      { key: "state", label: "State" },
      { key: "county_fips", label: "FIPS" },
      { key: "access_burden_score_raw", label: "Burden", fmt: (v) => fmtNum(v, 1) },
      { key: "stylized_cost", label: "Cost", fmt: (v) => fmtNum(v, 2) },
      { key: "uncertainty_proxy", label: "Unc. Proxy", fmt: (v) => fmtNum(v, 2) },
      { key: "equity_group", label: "Equity Group" },
    ],
    data.selected_table || [],
    (row) => selectCountyGlobal(row.county_fips),
    "county_fips"
  );
  state.loadedTabs.add("allocation");
}

// ---------------------------------------------------------------------------
// Tab 6: Custom CSV & Risk Lab
// ---------------------------------------------------------------------------
async function renderLabOutput(data, label) {
  state.labData = data;
  state.labLabel = label;
  $("lab-result-label").textContent = label;
  const k = data.kpis;
  const m = data.model_metrics;
  renderKpis("lab-kpis", [
    { label: "Residents", value: k.n_residents.toLocaleString(), sub: k.source_label, tip: "Number of individual resident records evaluated locally." },
    { label: "Preventive Uptake", value: `${(k.preventive_uptake * 100).toFixed(1)}%`, sub: `Median travel ${k.median_travel_min.toFixed(0)}m`, accent: "emerald", tip: "Share of residents receiving preventive care and median travel time in minutes." },
    { label: "Hold-Out ROC-AUC", value: m.roc_auc.toFixed(3), sub: `ECE ${m.ece.toFixed(4)} (slope ${m.slope.toFixed(2)})`, accent: "violet", tip: "Discrimination and calibration error (ECE) on the held-out test split." },
    { label: "Severe Shortage Areas", value: `${k.severe_shortage_areas} / ${k.n_areas}`, sub: `Top-10% Prec ${(m.precision_at_top_decile * 100).toFixed(1)}%`, accent: "crimson", tip: "Small areas scoring above 65/100 shortage threshold and top-decile risk targeting precision." },
  ]);

  await Plotly.react(
    "chart-lab-hist",
    [{ type: "bar", x: data.travel_histogram.map((b) => b.x), y: data.travel_histogram.map((b) => b.count), marker: { color: "#38bdf8" } }],
    baseLayout({ margin: { l: 56, r: 16, t: 18, b: 50 }, xaxis: axTitle("Travel Time to Provider (Minutes)"), yaxis: axTitle("Residents") }),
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
    baseLayout({ margin: { l: 58, r: 16, t: 18, b: 74 }, legendBottom: true, xaxis: axTitle("Predicted Missed-Care Probability"), yaxis: axTitle("Observed Missed-Care Rate") }),
    PLOT_CFG
  );

  const fairRows = data.fairness.insurance || data.fairness.sex || [];
  renderTable("lab-fairness-table", Object.keys(fairRows[0] || { group: "" }).map((col) => ({ key: col, label: col })), fairRows);
}

async function runLabSynthetic() {
  const data = await fetchJson("/api/lab/synthetic", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ n_residents: 4000, seed: 42, model_type: $("lab-model").value, class_weight: $("lab-cw").value, calibrate: $("lab-cal").value }),
  });
  await renderLabOutput(data, "Seeded Synthetic Teaching Benchmark (4,000 residents)");
  state.loadedTabs.add("lab");
}

// ---------------------------------------------------------------------------
// Tab Navigation & Event Wiring
// ---------------------------------------------------------------------------
async function ensureTabLoaded(tabId) {
  if (tabId === "explore" && !state.loadedTabs.has("explore")) await loadExplorer();
  else if (tabId === "forecast" && !state.loadedTabs.has("forecast")) await loadForecast();
  else if (tabId === "uncertainty" && !state.loadedTabs.has("uncertainty")) await loadUncertainty();
  else if (tabId === "spatial" && !state.loadedTabs.has("spatial")) await loadSpatial();
  else if (tabId === "allocation" && !state.loadedTabs.has("allocation")) await loadAllocation();
  else if (tabId === "lab" && !state.loadedTabs.has("lab")) await runLabSynthetic();
}

async function switchTab(tabId) {
  state.tab = tabId;
  document.querySelectorAll(".nav-pill").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabId}`));

  await ensureTabLoaded(tabId);
  if (tabId === "explore" && state.selectedFips) {
    if (state.countySpotlight?.county_fips !== state.selectedFips) {
      await loadCountySpotlight(state.selectedFips);
    }
    await renderExplorerMap(false);
  } else if (tabId === "spatial") {
    if (state.desiredBorderState && state.spatialData?.kpis?.border_state !== state.desiredBorderState) {
      await loadSpatial();
    } else if (state.spatialData) {
      await renderSpatialMap(false);
    }
  } else if (tabId === "allocation" && state.allocData) {
    await renderAllocationMap(false);
  }
  highlightSelectedRows();
  updateFocusBar();

  requestAnimationFrame(() => {
    document.querySelectorAll(`#tab-${tabId} .plot-box`).forEach((el) => {
      if (el.data) Plotly.Plots.resize(el);
    });
  });
}

function wireEvents() {
  document.querySelectorAll(".nav-pill").forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));
  $("btn-open-glossary").addEventListener("click", () => switchTab("methods"));

  $("global-scope").addEventListener("change", () => {
    applyStateScope($("global-scope").value);
  });

  document.querySelectorAll(".global-controls .seg-btn").forEach((btn) =>
    btn.addEventListener("click", () => {
      document.querySelectorAll(".global-controls .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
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
    renderExplorerMap(false);
  });

  $("btn-reset-exp-map").addEventListener("click", () => renderExplorerMap(true));
  $("btn-zin-exp-map").addEventListener("click", () => zoomGeoMap("chart-exp-map", 1.45));
  $("btn-zout-exp-map").addEventListener("click", () => zoomGeoMap("chart-exp-map", 1 / 1.45));

  $("btn-reset-sp-map").addEventListener("click", () => renderSpatialMap(true));
  $("btn-zin-sp-map").addEventListener("click", () => zoomGeoMap("chart-sp-map", 1.45));
  $("btn-zout-sp-map").addEventListener("click", () => zoomGeoMap("chart-sp-map", 1 / 1.45));

  $("btn-reset-al-map").addEventListener("click", () => renderAllocationMap(true));
  $("btn-zin-al-map").addEventListener("click", () => zoomGeoMap("chart-al-map", 1.45));
  $("btn-zout-al-map").addEventListener("click", () => zoomGeoMap("chart-al-map", 1 / 1.45));

  $("picker-state").addEventListener("change", () => {
    applyStateScope($("picker-state").value);
  });

  $("county-select").addEventListener("change", () => {
    const val = $("county-select").value;
    if (val) selectCountyGlobal(val);
  });

  const searchInp = $("county-search");
  searchInp.addEventListener("input", () => updateSearchSuggestions(false));
  searchInp.addEventListener("focus", () => {
    searchInp.select();
    updateSearchSuggestions(true);
  });
  searchInp.addEventListener("keydown", (ev) => {
    if (ev.key === "ArrowDown" && state.suggestMatches.length) {
      ev.preventDefault();
      state.suggestIdx = (state.suggestIdx + 1) % state.suggestMatches.length;
      renderSuggestions();
    } else if (ev.key === "ArrowUp" && state.suggestMatches.length) {
      ev.preventDefault();
      state.suggestIdx = (state.suggestIdx - 1 + state.suggestMatches.length) % state.suggestMatches.length;
      renderSuggestions();
    } else if (ev.key === "Enter") {
      ev.preventDefault();
      if (state.suggestMatches.length) {
        const pick = state.suggestMatches[Math.max(0, state.suggestIdx)];
        if (pick) commitSearchSelection(pick.fips);
      } else {
        updateSearchSuggestions(true);
      }
    } else if (ev.key === "Escape") {
      closeSuggestions();
    }
  });

  $("btn-county-search").addEventListener("click", () => {
    const q = searchInp.value.trim();
    if (!q) {
      searchInp.focus();
      updateSearchSuggestions(true);
      return;
    }
    updateSearchSuggestions(false);
    if (state.suggestMatches.length) {
      const pick = state.suggestMatches[Math.max(0, state.suggestIdx)];
      if (pick) commitSearchSelection(pick.fips);
    }
  });

  document.addEventListener("pointerdown", (ev) => {
    if (!ev.target?.closest?.(".county-search-wrap")) closeSuggestions();
  });

  $("btn-focus-scope-state").addEventListener("click", () => {
    const meta = state.countyByFips.get(state.selectedFips);
    if (!meta) return;
    applyStateScope(state.scope === meta.state ? "ALL" : meta.state, meta.fips);
  });

  $("btn-focus-explorer").addEventListener("click", async () => {
    await switchTab("explore");
    $("radar-county-title")?.scrollIntoView({ behavior: "smooth", block: "center" });
  });

  $("btn-focus-forecast").addEventListener("click", () => {
    state.loadedTabs.delete("forecast");
    switchTab("forecast");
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
  ["fc-damping", "fc-dunins", "fc-dtrpt", "fc-dfood", "fc-hpsared", "fc-outcome"].forEach((id) => {
    $(id).addEventListener("input", syncFc);
    $(id).addEventListener("change", syncFc);
  });

  $("btn-reset-levers").addEventListener("click", () => {
    $("fc-dunins").value = "0";
    $("fc-dtrpt").value = "0";
    $("fc-dfood").value = "0";
    $("fc-hpsared").value = "0";
    syncFc();
  });

  $("btn-dl-brief").addEventListener("click", () => {
    if (state.forecastData) downloadBlob(state.forecastData.brief_md, `accesskit_brief_${state.forecastData.focus.county_fips}.md`, "text/markdown");
  });
  $("btn-dl-forecasts").addEventListener("click", () => {
    if (state.forecastData) downloadBlob(state.forecastData.forecasts_csv, `accesskit_forecasts_${state.scope.toLowerCase()}.csv`, "text/csv");
  });

  ["unc-nsim", "unc-corr", "unc-weight"].forEach((id) => $(id).addEventListener("change", loadUncertainty));
  ["sp-catch", "sp-decay", "sp-sigma", "sp-state"].forEach((id) =>
    $(id).addEventListener("input", () => {
      $("val-sp-catch").textContent = `${$("sp-catch").value} km`;
      $("val-sp-sigma").textContent = `${$("sp-sigma").value} km`;
      if (id === "sp-state") {
        const st = $("sp-state").value;
        state.desiredBorderState = st;
        if (state.scope !== "ALL" && state.scope !== st) {
          applyStateScope(st);
          return;
        }
        const curMeta = state.countyByFips.get(state.selectedFips);
        if (!curMeta || curMeta.state !== st) {
          const topSt = state.allCounties.find((c) => c.state === st);
          if (topSt) {
            state.selectedFips = topSt.fips;
            if ($("county-select") && state.scope === "ALL") $("county-select").value = topSt.fips;
            updateFocusBar();
            state.loadedTabs.delete("forecast");
          }
        }
      }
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

  // Glossary Search & Category Filter
  $("glossary-search").addEventListener("input", renderGlossary);
  document.querySelectorAll("#glossary-cats .seg-btn").forEach((btn) =>
    btn.addEventListener("click", () => {
      document.querySelectorAll("#glossary-cats .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      state.glossaryCat = btn.dataset.cat;
      renderGlossary();
    })
  );
}

(async () => {
  initTooltipEngine();
  initPrivacyHostBanner();
  wireEvents();
  initReportController({ state, ensureTabLoaded });
  await initBootstrap();
  await loadExplorer();
})();
