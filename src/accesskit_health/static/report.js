// accesskit-health A4 Editorial Print Report Generator

const MONO_SCALE = [
  [0.0, "#f8fafc"],
  [0.25, "#cbd5e1"],
  [0.55, "#94a3b8"],
  [0.8, "#475569"],
  [1.0, "#0f172a"],
];

const PRINT_COLOR_SCALE = [
  [0.0, "#f8fafc"],
  [0.3, "#fde68a"],
  [0.65, "#f97316"],
  [0.88, "#b91c1c"],
  [1.0, "#450a0a"],
];

const PRINT_TEAL_SCALE = [
  [0.0, "#ecfeff"],
  [0.35, "#67e8f9"],
  [0.7, "#0284c7"],
  [1.0, "#0f172a"],
];

const MONO_INKS = ["#0f172a", "#475569", "#1e293b", "#64748b", "#334155"];
const MONO_DASHES = ["solid", "dash", "dot", "dashdot"];
const EDITORIAL_COLORS = ["#0f172a", "#0369a1", "#047857", "#b91c1c", "#b45309", "#6d28d9"];

const esc = (s) =>
  String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");

const fmtNum = (v, d = 1) => (v == null || Number.isNaN(Number(v)) ? "—" : Number(v).toFixed(d));
const fmtInt = (v) => (v == null || Number.isNaN(Number(v)) ? "—" : Math.round(Number(v)).toLocaleString());

function cloneSafe(obj) {
  return JSON.parse(JSON.stringify(obj ?? {}));
}

function rethemeAxis(ax) {
  if (!ax) return undefined;
  const copy = cloneSafe(ax);
  copy.gridcolor = "#e5e7eb";
  copy.linecolor = "#111827";
  copy.zerolinecolor = "#9ca3af";
  copy.tickfont = { ...(copy.tickfont || {}), color: "#1f2937", size: 10 };
  if (copy.title) {
    if (typeof copy.title === "string") {
      copy.title = { text: copy.title, font: { color: "#111827", size: 11 } };
    } else {
      copy.title = { ...copy.title, font: { ...(copy.title.font || {}), color: "#111827", size: 11 } };
    }
  }
  return copy;
}

function rethemeTrace(rawTrace, idx, styleMode, geojson, divId) {
  const isMono = styleMode === "mono";
  const { geojson: existingGeo, ...rest } = rawTrace;
  const t = cloneSafe(rest);
  const reverseForSupply = divId === "chart-sp-map" || divId === "chart-unc-caterpillar";
  const monoScale = reverseForSupply ? MONO_SCALE.slice().reverse() : MONO_SCALE;
  const colorScale = reverseForSupply ? PRINT_TEAL_SCALE : PRINT_COLOR_SCALE;
  const activeScale = isMono ? monoScale : colorScale;

  if (rawTrace.meta?.isHighlight) {
    const ink = isMono ? "#0f172a" : "#b91c1c";
    if (t.type === "choropleth") {
      t.geojson = existingGeo || geojson;
      t.showscale = false;
      t.colorscale = [
        [0, isMono ? "rgba(15,23,42,0.14)" : "rgba(185,28,28,0.14)"],
        [1, isMono ? "rgba(15,23,42,0.14)" : "rgba(185,28,28,0.14)"],
      ];
      t.marker = { ...(t.marker || {}), line: { color: ink, width: 2.6 } };
      return t;
    }
    if (t.type === "scattergeo") {
      if (rawTrace.meta.kind === "ring") {
        t.marker = { ...(t.marker || {}), color: ink, line: { color: ink, width: 2.2 } };
      } else {
        t.marker = { ...(t.marker || {}), color: ink, line: { color: "#ffffff", width: 2.0 } };
        t.textfont = { ...(t.textfont || {}), color: ink };
      }
      return t;
    }
  }

  if (t.type === "choropleth") {
    t.geojson = existingGeo || geojson;
    t.colorscale = activeScale;
    t.marker = { ...(t.marker || {}), line: { color: isMono ? "#334155" : "#475569", width: 0.35 } };
    t.colorbar = {
      ...(t.colorbar || {}),
      thickness: 10,
      tickfont: { color: "#111827", size: 9 },
      title: {
        text: t.colorbar?.title?.text || t.colorbar?.title || "",
        font: { color: "#111827", size: 10 },
      },
    };
    return t;
  }

  if (t.type === "treemap") {
    t.marker = {
      ...(t.marker || {}),
      colorscale: activeScale,
      line: { color: "#ffffff", width: 1.4 },
    };
    return t;
  }

  if (t.type === "waterfall") {
    if (isMono) {
      t.increasing = { marker: { color: "#111827", line: { color: "#111827", width: 1 } } };
      t.decreasing = { marker: { color: "#cbd5e1", line: { color: "#111827", width: 1 } } };
      t.totals = { marker: { color: "#475569", line: { color: "#111827", width: 1 } } };
    } else {
      t.increasing = { marker: { color: "#b91c1c" } };
      t.decreasing = { marker: { color: "#047857" } };
      t.totals = { marker: { color: "#0369a1" } };
    }
    t.connector = { line: { color: "#6b7280", width: 1.1 } };
    t.textfont = { color: "#111827", size: 10 };
    return t;
  }

  if (t.fill === "toself" && (!t.mode || t.mode === "lines" || t.hoverinfo === "skip")) {
    // Prediction cones or polar polygons
    if (t.type === "scatterpolar") {
      const col = isMono ? (idx === 0 ? "#475569" : "#0f172a") : idx === 0 ? "#047857" : "#b91c1c";
      t.fillcolor = isMono
        ? idx === 0
          ? "rgba(71,85,105,0.10)"
          : "rgba(15,23,42,0.16)"
        : idx === 0
          ? "rgba(4,120,87,0.10)"
          : "rgba(185,28,28,0.18)";
      t.line = { ...(t.line || {}), color: col, width: idx === 0 ? 1.8 : 2.5, dash: idx === 0 ? "dot" : "solid" };
      return t;
    }
    const isOuter = (t.name || "").includes("95");
    t.fillcolor = isMono
      ? isOuter
        ? "rgba(15,23,42,0.08)"
        : "rgba(15,23,42,0.16)"
      : isOuter
        ? "rgba(3,105,161,0.10)"
        : "rgba(3,105,161,0.20)";
    t.line = { color: "rgba(0,0,0,0)" };
    return t;
  }

  if (t.fill === "tonexty") {
    t.fillcolor = isMono ? "rgba(15,23,42,0.11)" : "rgba(4,120,87,0.14)";
  }

  const ink = isMono ? MONO_INKS[idx % MONO_INKS.length] : EDITORIAL_COLORS[idx % EDITORIAL_COLORS.length];
  if (t.line) {
    t.line = {
      ...t.line,
      color: ink,
      dash: isMono ? MONO_DASHES[idx % MONO_DASHES.length] : t.line.dash || "solid",
    };
  }
  if (t.marker) {
    if (Array.isArray(t.marker.color) || t.marker.colorscale) {
      if (t.marker.colorscale) {
        t.marker.colorscale = activeScale;
      } else if (isMono) {
        t.marker.color = t.marker.color.map((_, j) => MONO_INKS[j % MONO_INKS.length]);
      } else {
        t.marker.color = t.marker.color.map((c) => {
          if (c === "#f43f5e") return "#b91c1c";
          if (c === "#10b981") return "#047857";
          if (c === "#38bdf8") return "#0369a1";
          if (c === "#a855f7") return "#6d28d9";
          if (c === "#f59e0b") return "#b45309";
          return c;
        });
      }
      if (t.marker.colorbar) {
        t.marker.colorbar = {
          ...t.marker.colorbar,
          tickfont: { color: "#111827", size: 9 },
          title: {
            text: t.marker.colorbar.title?.text || t.marker.colorbar.title || "",
            font: { color: "#111827", size: 10 },
          },
        };
      }
    } else {
      t.marker = {
        ...t.marker,
        color: t.marker.symbol === "star" && !isMono ? "#b45309" : ink,
        line: t.marker.line ? { ...t.marker.line, color: "#ffffff" } : undefined,
      };
    }
  }
  if (t.error_y) t.error_y = { ...t.error_y, color: isMono ? "#334155" : "#475569" };
  if (t.error_x) t.error_x = { ...t.error_x, color: isMono ? "#334155" : "#475569" };
  return t;
}

async function snapshotPlot(divId, styleMode, width, height, geojson) {
  const el = document.getElementById(divId);
  if (!el || !el.data || !el.data.length) return null;

  const traces = el.data.map((tr, i) => rethemeTrace(tr, i, styleMode, geojson, divId));
  const layout = cloneSafe(el.layout || {});
  layout.autosize = false;
  layout.width = width;
  layout.height = height;
  layout.paper_bgcolor = "#ffffff";
  layout.plot_bgcolor = "#ffffff";
  layout.font = { family: "'Plus Jakarta Sans', -apple-system, sans-serif", color: "#111827", size: 11 };

  if (layout.xaxis) layout.xaxis = rethemeAxis(layout.xaxis);
  if (layout.yaxis) layout.yaxis = rethemeAxis(layout.yaxis);
  if (layout.legend) {
    layout.legend = { ...layout.legend, font: { color: "#111827", size: 10 }, bgcolor: "rgba(255,255,255,0)" };
  }
  if (layout.geo) {
    layout.geo = {
      ...layout.geo,
      bgcolor: "#ffffff",
      landcolor: "#f3f4f6",
      lakecolor: "#ffffff",
      subunitcolor: "#6b7280",
      countrycolor: "#374151",
    };
  }
  if (layout.polar) {
    layout.polar = {
      ...layout.polar,
      bgcolor: "#ffffff",
      radialaxis: { ...(layout.polar.radialaxis || {}), gridcolor: "#d1d5db", linecolor: "#6b7280", tickfont: { color: "#1f2937", size: 9 } },
      angularaxis: { ...(layout.polar.angularaxis || {}), gridcolor: "#d1d5db", linecolor: "#6b7280", tickfont: { color: "#111827", size: 10 } },
    };
  }
  if (Array.isArray(layout.shapes)) {
    layout.shapes = layout.shapes.map((s) => ({
      ...s,
      line: s.line ? { ...s.line, color: styleMode === "mono" ? "#111827" : "#b91c1c" } : undefined,
    }));
  }
  if (Array.isArray(layout.annotations)) {
    layout.annotations = layout.annotations.map((a) => ({
      ...a,
      bgcolor: "rgba(255,255,255,0.92)",
      font: { ...(a.font || {}), color: styleMode === "mono" ? "#111827" : "#991b1b", size: 10 },
    }));
  }

  const host = document.createElement("div");
  host.style.cssText = `position:fixed;left:-14000px;top:0;width:${width}px;height:${height}px;background:#ffffff;pointer-events:none;z-index:-1;`;
  document.body.appendChild(host);
  try {
    await Plotly.newPlot(host, traces, layout, { staticPlot: true, displayModeBar: false });
    return await Plotly.toImage(host, { format: "png", width, height, scale: 2 });
  } finally {
    try {
      Plotly.purge(host);
    } catch {
      /* ignore purge failures */
    }
    host.remove();
  }
}

function buildMasthead({ kicker, title, subtitle, metaPairs, styleMode, version }) {
  const metaHtml = metaPairs
    .map(([k, v]) => `<div class="a4-meta-cell"><span class="a4-meta-k">${esc(k)}</span><span class="a4-meta-v">${esc(v)}</span></div>`)
    .join("");
  return `
    <header class="a4-masthead">
      <div class="a4-mast-top">
        <span class="a4-kicker">${esc(kicker)}</span>
        <span class="a4-badge">accesskit-health v${esc(version)} · ${styleMode === "mono" ? "Monochrome Editorial" : "Editorial Color"}</span>
      </div>
      <h1 class="a4-title">${esc(title)}</h1>
      <p class="a4-subtitle">${esc(subtitle)}</p>
      <div class="a4-meta-grid">${metaHtml}</div>
    </header>`;
}

function buildKpiSection(heading, cards) {
  if (!cards?.length) return "";
  return `
    <section class="a4-sec">
      <h2 class="a4-h2">${esc(heading)}</h2>
      <div class="a4-kpi-grid">${cards
        .map(
          ([lbl, val, sub]) => `
        <div class="a4-kpi-card">
          <div class="a4-kpi-lbl">${esc(lbl)}</div>
          <div class="a4-kpi-val">${esc(val)}</div>
          ${sub ? `<div class="a4-kpi-sub">${esc(sub)}</div>` : ""}
        </div>`
        )
        .join("")}</div>
    </section>`;
}

function buildFigureGrid(heading, figs) {
  const valid = figs.filter((f) => f && f.img);
  if (!valid.length) return "";
  return `
    <section class="a4-sec">
      <h2 class="a4-h2">${esc(heading)}</h2>
      <div class="a4-fig-grid">
        ${valid
          .map(
            (f) => `
          <figure class="a4-figure ${f.full ? "full" : ""}">
            <div class="a4-fig-frame"><img src="${f.img}" alt="${esc(f.caption)}" /></div>
            <figcaption class="a4-figcaption"><strong>${esc(f.num)}.</strong> ${esc(f.caption)}${f.note ? ` <span>— ${esc(f.note)}</span>` : ""}</figcaption>
          </figure>`
          )
          .join("")}
      </div>
    </section>`;
}

function buildTableSection(heading, cols, rows, note = "") {
  if (!rows?.length) return "";
  return `
    <section class="a4-sec">
      <h2 class="a4-h2">${esc(heading)}</h2>
      ${note ? `<p class="a4-note">${esc(note)}</p>` : ""}
      <table class="a4-table">
        <thead><tr>${cols.map((c) => `<th class="${c.num ? "num" : ""}">${esc(c.label)}</th>`).join("")}</tr></thead>
        <tbody>
          ${rows
            .map(
              (r) =>
                `<tr>${cols
                  .map((c) => `<td class="${c.num ? "num" : ""}">${esc(c.fmt ? c.fmt(r[c.key], r) : r[c.key] ?? "—")}</td>`)
                  .join("")}</tr>`
            )
            .join("")}
        </tbody>
      </table>
    </section>`;
}

function buildPlaybookSection(heading, actions) {
  if (!actions?.length) return "";
  return `
    <section class="a4-sec">
      <h2 class="a4-h2">${esc(heading)}</h2>
      <div class="a4-actions">
        ${actions
          .map(
            (a) => `
          <div class="a4-action-item">
            <div class="a4-action-head">
              <strong>${esc(a.action_title)}</strong>
              <span class="a4-tag">${esc(a.horizon)} · ${esc(a.priority)}</span>
            </div>
            <div class="a4-action-body">
              <div><strong>Trigger:</strong> ${esc(a.trigger_driver)}</div>
              <div><strong>Evidence &amp; Lever:</strong> ${esc(a.evidence)} (<code>${esc(a.target_lever)}</code>)</div>
              <div><strong>Readiness Guardrail:</strong> ${esc(a.readiness_guardrail)}</div>
            </div>
          </div>`
          )
          .join("")}
      </div>
    </section>`;
}

function buildFooter() {
  return `
    <footer class="a4-footer">
      <div><strong>accesskit-health</strong> · Author: Do Hyung Kim (ORCID 0009-0009-2727-6545) · MIT License · Repository: github.com/sroycekim/accesskit</div>
      <div>Prepared for public-health screening, methodological auditing, and decision support. Not a medical device or official HRSA designation. Local CSV inputs are processed strictly on host memory/temporary storage.</div>
    </footer>`;
}

async function buildTabOrDossierHtml(scopeMode, styleMode, state, ensureTabLoaded) {
  const geo = state.geojson;
  const version = state.bootstrap?.version || "0.5.3";
  const nowStr = new Date().toISOString().replace("T", " ").slice(0, 16) + " UTC";
  const scopeLabel = state.scope === "ALL" ? "National (48 States + DC)" : `State: ${state.scope}`;
  const engineLabel = state.mode === "strict" ? "Strict v0.4 (Unrounded + NaN-Preserved)" : "Legacy v0.3 (Baseline Audit)";

  if (scopeMode === "executive") {
    await ensureTabLoaded("explore");
    await ensureTabLoaded("forecast");
    const ex = state.exploreData;
    const fc = state.forecastData;
    const f = fc.focus;
    const spot = state.countySpotlight;
    const [imgMap, imgRadar, imgFan, imgWf] = await Promise.all([
      snapshotPlot("chart-exp-map", styleMode, 920, 440, geo),
      snapshotPlot("chart-exp-radar", styleMode, 520, 380, geo),
      snapshotPlot("chart-fc-fan", styleMode, 680, 390, geo),
      snapshotPlot("chart-fc-waterfall", styleMode, 520, 390, geo),
    ]);

    const kpis = [
      ["Counties Screened", ex.kpis.n_counties.toLocaleString(), scopeLabel],
      ["Focus County Burden", `${f.current_score.toFixed(1)} / 100`, `${f.county}, ${f.state} (${f.county_fips})`],
      ["1Y → 10Y Baseline", `${f.proj_1y.toFixed(1)} → ${f.proj_10y.toFixed(1)}`, `EB slope ${f.annual_slope_eb >= 0 ? "+" : ""}${f.annual_slope_eb.toFixed(2)}/yr`],
      ["2035 Counterfactual", f.counterfactual_10y.toFixed(1), `Policy Δ ${f.policy_gain_10y >= 0 ? "+" : ""}${f.policy_gain_10y.toFixed(1)} pts`],
      ["Trajectory Regime", f.regime, spot?.telemetry?.mua_designated ? `MUA/P IMU ${fmtNum(spot.telemetry.mua_min_imu)}` : "Non-MUA or Missing"],
    ];

    const topRows = (ex.ranked_table || []).slice(0, 15).map((r, i) => ({ rank: i + 1, ...r }));

    return [
      buildMasthead({
        kicker: "Executive Screening & Forecasting Dossier",
        title: `Healthcare Access Assessment — ${f.county}, ${f.state} (${f.county_fips})`,
        subtitle: "Multi-agency federal screening synthesis fusing CDC PLACES 2020–2025, HRSA Tri-Discipline HPSAs & MUA/P, and CHR&R clinical outcomes.",
        styleMode,
        version,
        metaPairs: [
          ["Geography Scope", scopeLabel],
          ["Scoring Engine", engineLabel],
          ["Priority Budget", `Top-${state.budgetK} (Cutoff ${fmtNum(ex.kpis.cutoff_score)})`],
          ["Generated", nowStr],
        ],
      }),
      buildKpiSection("1. Executive Indicators", kpis),
      buildFigureGrid("2. Geographic Atlas, County Fingerprint & 10-Year Trajectory", [
        { num: "Figure 1", caption: "County Access Burden Atlas", note: `${scopeLabel}, active layer`, img: imgMap, full: false },
        { num: "Figure 2", caption: `${f.county}, ${f.state} 360° Percentile Profile`, note: "vs. scope median", img: imgRadar, full: false },
        { num: "Figure 3", caption: "Damped 2020–2035 Forecast Fan & Policy Counterfactual", note: `80% / 95% intervals, Policy Δ ${f.policy_gain_10y >= 0 ? "+" : ""}${f.policy_gain_10y.toFixed(1)} pts`, img: imgFan, full: false },
        { num: "Figure 4", caption: "Exact Additive Driver Attribution", note: `residual ${fc.waterfall.sum_check_error.toExponential(1)}`, img: imgWf, full: false },
      ]),
      buildPlaybookSection("3. Readiness-Checked Action Playbook", fc.actions),
      buildTableSection(
        "4. Top 15 Priority Counties in Active Scope",
        [
          { key: "rank", label: "#", num: true },
          { key: "county", label: "County" },
          { key: "state", label: "State" },
          { key: "county_fips", label: "FIPS", num: true },
          { key: "access_burden_score", label: "Burden", num: true, fmt: (v) => fmtNum(v, 1) },
          { key: "access2_pct", label: "Unins %", num: true, fmt: (v) => fmtNum(v, 1) },
          { key: "lacktrpt_pct", label: "Trpt %", num: true, fmt: (v) => fmtNum(v, 1) },
          { key: "compound_shortage_index", label: "HRSA Multi", num: true, fmt: (v) => fmtNum(v, 1) },
          { key: "preventable_hosp", label: "Prev Hosp", num: true, fmt: fmtInt },
        ],
        topRows,
        "Showing top 15 highest-burden counties under active scoring engine for concise A4 layout; export CSV for full list."
      ),
      buildFooter(),
    ].join("");
  }

  // Active tab report
  await ensureTabLoaded(state.tab);
  const tab = state.tab;

  if (tab === "explore") {
    const ex = state.exploreData;
    const spot = state.countySpotlight;
    const k = ex.kpis;
    const d = ex.audit_diff;
    const [imgMap, imgRight, imgRadar, imgCi] = await Promise.all([
      snapshotPlot("chart-exp-map", styleMode, 920, 440, geo),
      snapshotPlot("chart-exp-treemap", styleMode, 640, 430, geo),
      snapshotPlot("chart-exp-radar", styleMode, 520, 380, geo),
      snapshotPlot("chart-exp-ci", styleMode, 680, 360, geo),
    ]);
    return [
      buildMasthead({
        kicker: "Workspace 1 · Geographic Screening Report",
        title: `Access Burden Explorer — ${scopeLabel}`,
        subtitle: `Multi-agency screening overview with focus profile for ${spot ? `${spot.county}, ${spot.state} (${spot.county_fips})` : state.selectedFips} and Strict v0.4 vs. Legacy v0.3 audit.`,
        styleMode,
        version,
        metaPairs: [
          ["Geography Scope", scopeLabel],
          ["Scoring Engine", engineLabel],
          ["Top-K Priority", `K=${k.budget_k} (Cutoff ${fmtNum(k.cutoff_score)})`],
          ["Strict vs Legacy Jaccard", `${d.jaccard.toFixed(3)} (${d.rank_shifted} shifted)`],
        ],
      }),
      buildKpiSection("1. Scope Summary & Audit KPIs", [
        ["Counties Analyzed", k.n_counties.toLocaleString(), scopeLabel],
        ["Population Covered", fmtInt(k.population), "CDC PLACES denominator"],
        [`Top-${k.selected_count} Cutoff`, fmtNum(k.cutoff_score, 1), "Score 0–100 scale"],
        ["Tri-Discipline HPSAs", k.tri_shortage_counties.toLocaleString(), ">=3 of PC / MH / DH / MUA"],
        ["HRSA Zero-Coerced", d.zero_coerced.toLocaleString(), "Missing HPSA scores fixed in v0.4"],
      ]),
      buildFigureGrid("2. Atlas, Burden Distribution & County Fingerprint", [
        { num: "Figure 1", caption: "Geographic Access Burden Atlas", img: imgMap },
        { num: "Figure 2", caption: state.scope === "ALL" ? "State Burden & Population Treemap" : `${state.scope} Access Burden Distribution`, img: imgRight },
        { num: "Figure 3", caption: `${spot?.county || "Focus County"} 360° Percentile Fingerprint`, img: imgRadar },
        { num: "Figure 4", caption: "CDC PLACES 95% CI Profile vs. Scope Median", img: imgCi },
      ]),
      buildTableSection(
        "3. Top 20 Priority Ranked Counties",
        [
          { key: "rank", label: "#", num: true },
          { key: "county", label: "County" },
          { key: "state", label: "State" },
          { key: "county_fips", label: "FIPS", num: true },
          { key: "access_burden_score", label: "Burden", num: true, fmt: (v) => fmtNum(v, 1) },
          { key: "access2_pct", label: "Unins %", num: true, fmt: (v) => fmtNum(v, 1) },
          { key: "lacktrpt_pct", label: "Trpt %", num: true, fmt: (v) => fmtNum(v, 1) },
          { key: "compound_shortage_index", label: "HRSA Multi", num: true, fmt: (v) => fmtNum(v, 1) },
          { key: "broadband_pct", label: "Broadband %", num: true, fmt: (v) => fmtNum(v, 1) },
        ],
        (ex.ranked_table || []).slice(0, 20).map((r, i) => ({ rank: i + 1, ...r }))
      ),
      buildFooter(),
    ].join("");
  }

  if (tab === "forecast") {
    const fc = state.forecastData;
    const f = fc.focus;
    const [imgFan, imgWf, imgQuad, imgXai, imgLoc, imgPdp] = await Promise.all([
      snapshotPlot("chart-fc-fan", styleMode, 760, 400, geo),
      snapshotPlot("chart-fc-waterfall", styleMode, 560, 400, geo),
      snapshotPlot("chart-fc-quadrant", styleMode, 640, 390, geo),
      snapshotPlot("chart-fc-xai", styleMode, 640, 390, geo),
      snapshotPlot("chart-fc-local", styleMode, 560, 340, geo),
      snapshotPlot("chart-fc-pdp", styleMode, 560, 340, geo),
    ]);
    return [
      buildMasthead({
        kicker: "Workspace 2 · Multi-Horizon Forecast & Clinical XAI Report",
        title: `1–10 Year Forecast & Action Playbook — ${f.county}, ${f.state}`,
        subtitle: "Damped Empirical-Bayes trajectory (2020–2035), exact additive driver decomposition, hold-out clinical outcome explainability, and readiness-checked interventions.",
        styleMode,
        version,
        metaPairs: [
          ["Focus County", `${f.county}, ${f.state} (${f.county_fips})`],
          ["Trajectory Regime", f.regime],
          ["Baseline 2035 Score", `${f.proj_10y.toFixed(1)} (95% PI ${f.ci95_width_10y.toFixed(1)})`],
          ["Policy Counterfactual", `${f.counterfactual_10y.toFixed(1)} (${f.policy_gain_10y >= 0 ? "+" : ""}${f.policy_gain_10y.toFixed(1)} pts)`],
        ],
      }),
      buildKpiSection("1. Trajectory & Hold-Out Validation Summary", [
        ["Baseline (2025)", f.current_score.toFixed(1), `EB slope ${f.annual_slope_eb >= 0 ? "+" : ""}${f.annual_slope_eb.toFixed(2)}/yr`],
        ["+1Y → +2Y", `${f.proj_1y.toFixed(1)} → ${f.proj_2y.toFixed(1)}`, "2026–2027 damped horizon"],
        ["+5Y → +10Y", `${f.proj_5y.toFixed(1)} → ${f.proj_10y.toFixed(1)}`, "2030–2035 damped horizon"],
        ["2035 Counterfactual", f.counterfactual_10y.toFixed(1), `Gain ${f.policy_gain_10y >= 0 ? "+" : ""}${f.policy_gain_10y.toFixed(1)} pts`],
        ["2023 Backtest MAE", fc.backtest ? fc.backtest.mae.toFixed(2) : "N/A", fc.backtest ? `95% cov ${(fc.backtest.coverage_95 * 100).toFixed(1)}%` : "Single wave"],
      ]),
      buildFigureGrid("2. Forecast Fan, Attribution Waterfall & Clinical XAI", [
        { num: "Figure 1", caption: "Multi-Horizon Forecast Fan (2020–2035)", img: imgFan },
        { num: "Figure 2", caption: "Exact Additive Driver Attribution", note: `Err ${fc.waterfall.sum_check_error.toExponential(1)}`, img: imgWf },
        { num: "Figure 3", caption: "4-Quadrant Trajectory Regime Matrix", img: imgQuad },
        { num: "Figure 4", caption: `Hold-Out Permutation Importance (${fc.xai?.target_label || "CHR&R Outcome"})`, img: imgXai },
        { num: "Figure 5", caption: "Local Perturbation Outcome Shifts", img: imgLoc },
        { num: "Figure 6", caption: "1D Partial Dependence Profile", img: imgPdp },
      ]),
      buildPlaybookSection("3. Explainability-Driven Action Playbook", fc.actions),
      buildFooter(),
    ].join("");
  }

  if (tab === "uncertainty") {
    const unc = state.uncertaintyData;
    const s = unc.summary;
    const [imgCat, imgDrv, imgEb] = await Promise.all([
      snapshotPlot("chart-unc-caterpillar", styleMode, 760, 480, geo),
      snapshotPlot("chart-unc-drivers", styleMode, 600, 350, geo),
      snapshotPlot("chart-unc-eb", styleMode, 600, 350, geo),
    ]);
    return [
      buildMasthead({
        kicker: "Workspace 3 · Monte Carlo Uncertainty Audit",
        title: `Rank Stability & Empirical Bayes Shrinkage — ${scopeLabel}`,
        subtitle: "Propagates CDC PLACES 95% confidence bounds and weighting perturbations across Top-K priority thresholds.",
        styleMode,
        version,
        metaPairs: [
          ["Geography Scope", scopeLabel],
          ["Simulated Draws", `${document.getElementById("unc-nsim")?.value || 100} draws`],
          ["Error / Weight Model", `${document.getElementById("unc-corr")?.value} / ${document.getElementById("unc-weight")?.value}`],
          ["Generated", nowStr],
        ],
      }),
      buildKpiSection("1. Rank Stability Metrics", [
        ["Median Rank IQR", s.median_rank_iqr.toFixed(1), `${s.n_counties.toLocaleString()} counties`],
        ["Mean Top-10% MCSE", s.mean_mc_se_top10pct.toFixed(4), `Max ${s.max_mc_se_top10pct.toFixed(4)}`],
        ["Smoke vs Full Drift", s.convergence_mean_abs_diff.toFixed(4), "Mean abs frequency diff"],
        [`High-Conf Core (K=${s.budget_k})`, s.high_conf_core.toLocaleString(), ">=80% selection frequency"],
      ]),
      buildFigureGrid("2. Rank Intervals, Variance Attribution & EB Shrinkage", [
        { num: "Figure 1", caption: "Caterpillar 95% Rank Intervals (Top 25 Counties)", img: imgCat, full: true },
        { num: "Figure 2", caption: "Dominant Instability Variance Source", img: imgDrv },
        { num: "Figure 3", caption: "Raw vs. DerSimonian-Laird Empirical-Bayes Uninsured Rate", img: imgEb },
      ]),
      buildFooter(),
    ].join("");
  }

  if (tab === "spatial") {
    const sp = state.spatialData;
    const k = sp.kpis;
    const [imgMap, imgBar] = await Promise.all([
      snapshotPlot("chart-sp-map", styleMode, 880, 460, geo),
      snapshotPlot("chart-sp-border", styleMode, 640, 460, geo),
    ]);
    return [
      buildMasthead({
        kicker: "Workspace 4 · Spatial 2SFCA Accessibility Audit",
        title: `E2SFCA Primary Care Access & ${k.border_state} Border Truncation`,
        subtitle: `Geodesic Enhanced Two-Step Floating Catchment Area model (${sp.supply_source}).`,
        styleMode,
        version,
        metaPairs: [
          ["Border Focus State", k.border_state],
          ["Catchment / Decay", `${document.getElementById("sp-catch")?.value} km / ${document.getElementById("sp-decay")?.value}`],
          ["Gaussian Sigma", `${document.getElementById("sp-sigma")?.value} km`],
          ["Generated", nowStr],
        ],
      }),
      buildKpiSection("1. Spatial & Border Distortion KPIs", [
        [`${k.border_state} Counties`, k.n_counties.toLocaleString(), "CONUS centroid grid"],
        ["Shifted > 1%", k.affected_gt1pct.toLocaleString(), "Cross-border supply change"],
        ["Median |% Change|", `${k.median_abs_chg.toFixed(2)}%`, "Within-state vs open border"],
        ["Max |% Change|", `${k.max_abs_chg.toFixed(1)}%`, "Peak boundary distortion"],
      ]),
      buildFigureGrid("2. Spatial Supply Atlas & State-Line Distortion", [
        { num: "Figure 1", caption: "CONUS Spatial Primary Care Physicians per 10,000 Residents", img: imgMap },
        { num: "Figure 2", caption: `${k.border_state} Within-State Truncated vs. Cross-Border Accessible PCP Supply`, img: imgBar },
      ]),
      buildTableSection(
        `3. Top 15 Border-Distorted Counties (${k.border_state})`,
        [
          { key: "county", label: "County" },
          { key: "access_within_10k", label: "Within-State /10k", num: true, fmt: (v) => fmtNum(v, 2) },
          { key: "access_cross_10k", label: "Cross-Border /10k", num: true, fmt: (v) => fmtNum(v, 2) },
        ],
        sp.border_top15
      ),
      buildFooter(),
    ].join("");
  }

  if (tab === "allocation") {
    const al = state.allocData;
    const [imgTrade, imgMap] = await Promise.all([
      snapshotPlot("chart-al-tradeoff", styleMode, 640, 420, geo),
      snapshotPlot("chart-al-map", styleMode, 860, 440, geo),
    ]);
    return [
      buildMasthead({
        kicker: "Workspace 5 · Constrained Resource Allocation Report",
        title: `Robust MILP & Equity Budget Optimization — ${scopeLabel}`,
        subtitle: "Comparative evaluation of Greedy, Cost-Benefit, Exact MILP, and Uncertainty-Penalized Robust MILP outreach policies.",
        styleMode,
        version,
        metaPairs: [
          ["Geography Scope", scopeLabel],
          ["Budget Units", document.getElementById("al-budget")?.value || "60"],
          ["Cost / Penalty λ", `${document.getElementById("al-cost")?.value} / λ=${document.getElementById("al-lam")?.value}`],
          ["Equity Floor", `${document.getElementById("al-floor")?.value}% (${al.target_group})`],
        ],
      }),
      buildTableSection(
        "1. Optimizer Benchmark Comparison",
        [
          { key: "method", label: "Method" },
          { key: "status", label: "Status" },
          { key: "selected", label: "Counties", num: true },
          { key: "raw_need_sum", label: "Need Sum", num: true, fmt: (v) => fmtNum(v, 1) },
          { key: "total_cost", label: "Total Cost", num: true, fmt: (v) => fmtNum(v, 1) },
          { key: "budget_used_pct", label: "Budget %", num: true, fmt: (v) => `${fmtNum(v, 1)}%` },
          { key: "group_share_pct", label: `${al.target_group} %`, num: true, fmt: (v) => `${fmtNum(v, 1)}%` },
          { key: "mean_uncertainty", label: "Mean Unc.", num: true, fmt: (v) => fmtNum(v, 2) },
        ],
        al.methods
      ),
      buildFigureGrid("2. Need-Uncertainty Tradeoff & Selected Priority Counties", [
        { num: "Figure 1", caption: "Need Captured vs. Measurement Uncertainty Frontier", img: imgTrade },
        { num: "Figure 2", caption: "Robust MILP Selected Priority Counties", img: imgMap },
      ]),
      buildFooter(),
    ].join("");
  }

  if (tab === "lab") {
    const lab = state.labData;
    const k = lab.kpis;
    const m = lab.model_metrics;
    const fairRows = lab.fairness?.insurance || lab.fairness?.sex || [];
    const [imgHist, imgCal] = await Promise.all([
      snapshotPlot("chart-lab-hist", styleMode, 620, 380, geo),
      snapshotPlot("chart-lab-cal", styleMode, 620, 380, geo),
    ]);
    return [
      buildMasthead({
        kicker: "Workspace 6 · Local Risk Modeling & Calibration Audit",
        title: state.labLabel || "Calibrated Missed-Care Risk & Fairness Report",
        subtitle: "Out-of-sample discrimination, probability calibration, and subgroup equity audit executed 100% locally.",
        styleMode,
        version,
        metaPairs: [
          ["Data Source", k.source_label],
          ["Model Family", document.getElementById("lab-model")?.value || "logistic"],
          ["Weight / Cal", `${document.getElementById("lab-cw")?.value} / ${document.getElementById("lab-cal")?.value}`],
          ["Generated", nowStr],
        ],
      }),
      buildKpiSection("1. Validation & Calibration KPIs", [
        ["Residents Evaluated", k.n_residents.toLocaleString(), `${k.n_areas} small areas`],
        ["Preventive Uptake", `${(k.preventive_uptake * 100).toFixed(1)}%`, `Median travel ${k.median_travel_min.toFixed(0)} min`],
        ["Hold-Out ROC-AUC", m.roc_auc.toFixed(3), `Brier ${m.brier.toFixed(4)} · ECE ${m.ece.toFixed(4)}`],
        ["Calibration Slope", m.slope.toFixed(2), `Top-10% Prec ${(m.precision_at_top_decile * 100).toFixed(1)}%`],
        ["Severe Shortage Areas", `${k.severe_shortage_areas} / ${k.n_areas}`, "Score > 65 / 100"],
      ]),
      buildFigureGrid("2. Travel Burden Distribution & Calibration Curve", [
        { num: "Figure 1", caption: "Resident Travel Time Histogram (Minutes)", img: imgHist },
        { num: "Figure 2", caption: "Hold-Out Decile Calibration Reliability Curve", img: imgCal },
      ]),
      buildTableSection(
        "3. Subgroup Fairness Audit Table",
        Object.keys(fairRows[0] || { group: "" }).map((col) => ({ key: col, label: col })),
        fairRows
      ),
      buildFooter(),
    ].join("");
  }

  // Tab 7: Guide & Glossary reference print
  const ledger = state.bootstrap?.ledger || [];
  const terms = state.glossaryItems || [];
  return [
    buildMasthead({
      kicker: "Workspace 7 · Methodology & Glossary Reference",
      title: "accesskit-health Technical Reference & Data Fusion Ledger",
      subtitle: "Integrated open federal data waves, deterministic audit rules, Empirical-Bayes forecasting equations, and glossary definitions.",
      styleMode,
      version,
      metaPairs: [
        ["Distribution", "PyPI accesskit-health"],
        ["Author", "Do Hyung Kim"],
        ["License", "MIT License"],
        ["Generated", nowStr],
      ],
    }),
    buildTableSection(
      "1. Multi-Agency Open Federal Data Fusion Ledger",
      [
        { key: "dataset", label: "Federal Dataset" },
        { key: "agency", label: "Agency" },
        { key: "coverage", label: "Coverage & Scope" },
        { key: "role", label: "Role in Observatory" },
      ],
      ledger
    ),
    buildTableSection(
      "2. Glossary & Metric Definitions",
      [
        { key: "term", label: "Term" },
        { key: "cat", label: "Category" },
        { key: "def", label: "Definition" },
      ],
      terms
    ),
    buildFooter(),
  ].join("");
}

export function initReportController({ state, ensureTabLoaded }) {
  const modal = document.getElementById("a4-report-modal");
  const sheet = document.getElementById("a4-report-sheet");
  const statusEl = document.getElementById("a4-report-status");
  if (!modal || !sheet) return;

  const cfg = { scope: "tab", style: "mono", rendering: false };

  const syncButtons = () => {
    modal.querySelectorAll("[data-report-scope]").forEach((b) => b.classList.toggle("active", b.dataset.reportScope === cfg.scope));
    modal.querySelectorAll("[data-report-style]").forEach((b) => b.classList.toggle("active", b.dataset.reportStyle === cfg.style));
    sheet.classList.toggle("editorial-color", cfg.style === "color");
  };

  async function renderReport() {
    if (cfg.rendering) return;
    cfg.rendering = true;
    syncButtons();
    statusEl.textContent = "Rendering A4 vector snapshots...";
    sheet.innerHTML = `<div class="a4-loading">Preparing publication-ready A4 layout and high-DPI figures...</div>`;
    try {
      const html = await buildTabOrDossierHtml(cfg.scope, cfg.style, state, ensureTabLoaded);
      sheet.innerHTML = html;
      statusEl.textContent = "Ready · A4 Portrait";
    } catch (err) {
      sheet.innerHTML = `<div class="a4-loading">Could not build A4 report: ${esc(err?.message || err)}</div>`;
      statusEl.textContent = "Render error";
    } finally {
      cfg.rendering = false;
    }
  }

  const openModal = () => {
    modal.classList.add("open");
    modal.setAttribute("aria-hidden", "false");
    document.body.classList.add("report-open");
    renderReport();
  };

  const closeModal = () => {
    modal.classList.remove("open");
    modal.setAttribute("aria-hidden", "true");
    document.body.classList.remove("report-open");
  };

  document.getElementById("btn-a4-report")?.addEventListener("click", openModal);
  document.getElementById("btn-a4-close")?.addEventListener("click", closeModal);
  document.getElementById("btn-a4-print")?.addEventListener("click", () => window.print());

  modal.querySelectorAll("[data-report-scope]").forEach((btn) =>
    btn.addEventListener("click", () => {
      cfg.scope = btn.dataset.reportScope;
      renderReport();
    })
  );
  modal.querySelectorAll("[data-report-style]").forEach((btn) =>
    btn.addEventListener("click", () => {
      cfg.style = btn.dataset.reportStyle;
      renderReport();
    })
  );

  modal.addEventListener("click", (ev) => {
    if (ev.target === modal || ev.target.classList.contains("report-viewport")) closeModal();
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && modal.classList.contains("open")) closeModal();
  });
}
