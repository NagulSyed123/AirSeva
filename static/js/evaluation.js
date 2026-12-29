/* Air Seva — Model Insights & Consolidated ML Evaluation Dashboard
   Zero external CDNs, strict CSP (zero .style.* or innerHTML/handlers), accessible SVG charts.
   Main UI strictly presents Accuracy, Macro F1, Balanced Accuracy, Precision, R2, MAE, RMSE,
   ROC-AUC, residuals, raw-count confusion matrices & forecast horizons (no recall digits on main UI). */
(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

  let evalData = null;
  let state = {
    split: "dev_bench_2025_2026",
    avpMode: "scatter",
    avpZoom: "full",
    avpCity: "Delhi",
    errMetric: "rmse",
    clsMetric: "accuracy_3class",
    cmChallenger: "C3_CB384_MultiClass",
    resSplit: "dev_bench_2025_2026",
    impSource: "v381_shap",
    confLevel: "90",
  };

  const PRETTY_MODEL = {
    "V3.8.1": "V3.8.1 (Champ)",
    R_Ens_Simplex_RMSE: "Simplex RMSE Ens",
    R_Ens_RMSE_RegBias: "RMSE + RegBias",
    R_Ens_Simplex_MAE: "Simplex MAE Ens",
    R_Ens_Ridge_TailAware: "Ridge Tail-Aware",
    CB384_RMSE_lin: "CB-384 RMSE",
    CB384_MAE_lin: "CB-384 MAE",
    CB384_RMSE_log1p: "CB-384 log1p",
    R_PureNeural_Ens: "Pure Neural Ens",
    Persistence_00_22: "Persistence",
    C3_V381_ChampRef_t57: "V3.8.1 ChampRef",
    C3_V381_RegMapped: "V3.8.1 Reg-Map",
    C3_CB384_MultiClass: "CB-384 MultiClass",
    C3_Protected_V381T2_Opt01: "Protected V381-T2",
    C3_Protected_E1T2_Opt01: "Protected E1-T2",
    C3_Stack_ValOpt_Argmax: "Stack (Argmax)",
    C3_Stack_ValCal_MacroF1: "Stack (Macro-F1)",
    C3_RBest_RegMapped: "R-Best Reg-Map",
    C3_CB384_Ordinal: "CB-384 Ordinal",
  };

  const PIPELINE_STAGES = {
    ingest: {
      title: "01 — Data Collection",
      body: "Ingests historical CPCB hourly observations from the XKDR archive (152.47M–182.28M rows across releases), live snapshots from data.gov.in OGD, Open-Meteo weather/NWP/CAMS proxy forecasts, Copernicus ADS 00Z t+1 CAMS (offline V3.12 research), FMI SILAM v6.1, and NASA FIRMS VIIRS active fires.",
      chips: ["Inputs: OGD API • XKDR Parquet • Open-Meteo", "Store: SQLite hourly & station tables", "Security: Zero credential exposure"],
    },
    preprocess: {
      title: "02 — Preprocessing & Official CPCB NAQI",
      body: "Enforces official Indian CPCB National AQI aggregation: >=16/24h valid hours for PM2.5/PM10/NO2/SO2/NH3, max 8h rolling mean (>=6/8h) for CO and O3, >=3 valid pollutants including PM2.5 or PM10, and [0, 500] clipping. Missing quarters remain genuinely NaN.",
      chips: ["Rules: >=16/24h & >=6/8h", "Zero synthetic rows / zero SMOTE", "Truthful missingness flags"],
    },
    features: {
      title: "03 — Leakage-Safe Feature Engineering",
      body: "Builds causal diurnal kinetics, 1–30d lags/EMAs, BLH, weather shifts, upwind fire smoke advection, and (for V3.12) 126 ADS CAMS ΔAQI change features. Strictly gates features at each issuance cutoff (22:59:59 IST for Day +1; 06:00 & 12:00 IST for same-day zero-ERA5 models).",
      chips: ["V3.8.1: 252 clean features", "V3.12: +126 ΔAQI change features", "V3.9: 377 (06:00) / 465 (12:00)"],
    },
    inference: {
      title: "04 — Model Inference & Shadow Routing",
      body: "Runs the retained V3.8.1_2300_Clean ensemble (92.01% CatBoost + 7.99% HistGBR) for replay, routes eligible live snapshots through V3.9 RT-Hybrid, executes separate V3.9 06:00/12:00 same-day models, and logs V3.12_Residual_Challenger silently in shadow mode.",
      chips: ["Champion: V3.8.1_2300_Clean", "Shadow: V3.12_Residual_Challenger", "Live Ops: V3.9 RT-Hybrid"],
    },
    uncertainty: {
      title: "05 — Split-Conformal Uncertainty Estimation",
      body: "Computes distribution-free 80% and 90% prediction intervals calibrated strictly on disjoint 2024 Val-Cal-Ext data (V3.8.1 ±23.14 / ±37.36 AQI; V3.12 ±22.25 / ±35.94 AQI). Band-level diagnostics openly show wider volatility above 200 AQI.",
      chips: ["80% cov: 82.84% (V3.8.1)", "90% cov: 91.75% (V3.8.1)", "Calibrated on 2024 Val only"],
    },
    advisory: {
      title: "06 — Personalized Risk Advisory Engine",
      body: "Maps predicted AQI, uncertainty bounds, pollutant context, weather hazards, and user health profiles into non-clinical 5-tier outdoor exposure guidance — never guaranteeing safety or diagnosing medical conditions.",
      chips: ["Multi-condition Health 360°", "Weather + AQI unified", "Non-clinical precautions"],
    },
  };

  function el(tag, attrs, text) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v !== null && v !== undefined) node.setAttribute(k, String(v));
      }
    }
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function svgEl(tag, attrs, text) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v !== null && v !== undefined) node.setAttribute(k, String(v));
      }
    }
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clear(node) { if (node) node.replaceChildren(); }
  function setPressed(selector, attr, activeVal) {
    document.querySelectorAll(selector).forEach((btn) => {
      btn.setAttribute("aria-pressed", btn.getAttribute(attr) === activeVal ? "true" : "false");
    });
  }
  function getSplitData(splitKey) { return evalData?.v312_dashboard_curves?.splits?.[splitKey] || null; }

  /* ── 1. Accessible Popover Hint Tooltips ── */
  function initHintTooltips() {
    const probe = document.createElement("div");
    probe.setAttribute("popover", "hint");
    if (probe.popover !== "hint") {
      document.addEventListener("beforetoggle", (ev) => {
        const t = ev.target;
        if (!(t instanceof HTMLElement)) return;
        if (ev.newState === "open" && t.getAttribute("popover") === "hint" && t.id && document.querySelector(`[popovertarget="${CSS.escape(t.id)}"]`)) {
          t.setAttribute("popover", "auto");
        }
      }, true);
    }
    document.querySelectorAll("[interestfor]").forEach((tr) => {
      const id = tr.getAttribute("interestfor");
      const tip = id ? document.getElementById(id) : null;
      if (!tip || tip.getAttribute("popover") !== "hint") return;
      if (!tip.hasAttribute("role")) tip.setAttribute("role", "tooltip");
      if (tr.getAttribute("popovertarget") === id && !tr.hasAttribute("aria-expanded")) {
        tr.setAttribute("aria-expanded", "false");
      }
    });
  }

  /* ── 2. Accessible 5-Tab Interface ── */
  function initTabs() {
    const tablist = document.querySelector(".eval-tablist");
    if (!tablist) return;
    const tabs = Array.from(tablist.querySelectorAll('button[role="tab"]'));
    const panels = Array.from(document.querySelectorAll('.eval-tabs [role="tabpanel"]'));
    function activate(tab, moveFocus) {
      const targetId = tab.getAttribute("data-panel");
      tabs.forEach((t) => {
        const sel = t === tab;
        t.setAttribute("aria-selected", sel ? "true" : "false");
        t.setAttribute("tabindex", sel ? "0" : "-1");
      });
      panels.forEach((p) => {
        if (p.id === targetId) { p.removeAttribute("hidden"); p.setAttribute("tabindex", "0"); }
        else { p.setAttribute("hidden", "until-found"); p.removeAttribute("tabindex"); }
      });
      if (moveFocus) tab.focus();
    }
    tabs.forEach((tab, idx) => {
      tab.addEventListener("click", () => activate(tab, false));
      tab.addEventListener("keydown", (e) => {
        let next = -1;
        if (e.key === "ArrowRight") next = (idx + 1) % tabs.length;
        else if (e.key === "ArrowLeft") next = (idx - 1 + tabs.length) % tabs.length;
        else if (e.key === "Home") next = 0;
        else if (e.key === "End") next = tabs.length - 1;
        if (next >= 0) { e.preventDefault(); activate(tabs[next], true); }
      });
    });
    panels.forEach((panel) => {
      panel.addEventListener("beforematch", () => {
        const tab = tabs.find((t) => t.getAttribute("data-panel") === panel.id);
        if (tab) activate(tab, false);
      });
    });
  }

  /* ── 3. Interactive Pipeline Diagram ── */
  function initPipeline() {
    const titleEl = document.getElementById("pipe-detail-title");
    const bodyEl = document.getElementById("pipe-detail-body");
    const chipsEl = document.getElementById("pipe-detail-chips");
    document.querySelectorAll("[data-stage]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.getAttribute("data-stage");
        const info = PIPELINE_STAGES[key];
        if (!info) return;
        setPressed("[data-stage]", "data-stage", key);
        if (titleEl) titleEl.textContent = info.title;
        if (bodyEl) bodyEl.textContent = info.body;
        if (chipsEl) {
          clear(chipsEl);
          info.chips.forEach((c) => chipsEl.appendChild(el("span", { class: "tag-pill" }, c)));
        }
      });
    });
  }

  /* ── 4. Sortable Tables ── */
  function initSortableTables() {
    document.querySelectorAll("table.sortable-eval").forEach((table) => {
      const tbody = table.tBodies[0];
      const statusEl = document.getElementById(table.getAttribute("data-status-id") || "");
      if (!tbody || !table.tHead) return;
      function sortBy(btn) {
        const th = btn.closest("th");
        if (!th) return;
        const dir = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
        Array.from(table.tHead.rows[0].cells).forEach((c) => c.removeAttribute("aria-sort"));
        th.setAttribute("aria-sort", dir);
        const idx = th.cellIndex;
        const type = th.getAttribute("data-type") || "text";
        const factor = dir === "ascending" ? 1 : -1;
        const rows = Array.from(tbody.rows);
        rows.sort((a, b) => {
          const va = a.cells[idx]?.getAttribute("data-value") ?? a.cells[idx]?.textContent?.trim() ?? "";
          const vb = b.cells[idx]?.getAttribute("data-value") ?? b.cells[idx]?.textContent?.trim() ?? "";
          return type === "number" ? factor * ((parseFloat(va) || -Infinity) - (parseFloat(vb) || -Infinity)) : factor * collator.compare(va, vb);
        });
        rows.forEach((r) => tbody.appendChild(r));
        if (statusEl) statusEl.textContent = `Sorted by ${btn.textContent.trim()}, ${dir}, ${rows.length} rows`;
      }
      if ("commandForElement" in HTMLButtonElement.prototype) {
        table.addEventListener("command", (ev) => { if (ev.command === "--sort" && ev.source) sortBy(ev.source); });
      } else {
        table.tHead.querySelectorAll("button.sort-btn").forEach((btn) => btn.addEventListener("click", () => sortBy(btn)));
      }
    });
  }

  /* ── 5. Actual vs Predicted Scatter & Daily Episode Trend ── */
  function renderAvpChart() {
    const wrap = document.getElementById("chart-avp");
    const readout = document.getElementById("readout-avp");
    const citySel = document.getElementById("avp-city-select");
    const sp = getSplitData(state.split);
    if (!wrap || !sp) return;
    if (citySel) {
      const avail = Object.keys(sp.daily_series || {});
      if (avail.length && citySel.getAttribute("data-split") !== state.split) {
        clear(citySel);
        avail.forEach((c) => citySel.appendChild(el("option", { value: c }, c)));
        citySel.setAttribute("data-split", state.split);
        if (!avail.includes(state.avpCity)) state.avpCity = avail[0];
        citySel.value = state.avpCity;
      }
      citySel.hidden = state.avpMode !== "series";
    }
    document.querySelectorAll("[data-avp-zoom]").forEach((b) => { b.hidden = state.avpMode !== "scatter"; });

    const W = 740, H = 310, ml = 50, mr = 18, mt = 16, mb = 38;
    const iw = W - ml - mr, ih = H - mt - mb;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg", role: "img", "aria-label": "Actual versus predicted AQI chart" });

    if (state.avpMode === "scatter") {
      const lo = state.avpZoom === "hr" ? 200 : 0;
      const hi = state.avpZoom === "mid" ? 300 : 500;
      const span = hi - lo;
      const step = span <= 300 ? 50 : 100;
      const sx = (v) => ml + ((Math.max(lo, Math.min(hi, v)) - lo) / span) * iw;
      const sy = (v) => mt + ih - ((Math.max(lo, Math.min(hi, v)) - lo) / span) * ih;
      for (let t = lo; t <= hi; t += step) {
        svg.appendChild(svgEl("line", { x1: ml, y1: sy(t), x2: W - mr, y2: sy(t), class: "chart-grid-line" }));
        svg.appendChild(svgEl("line", { x1: sx(t), y1: mt, x2: sx(t), y2: mt + ih, class: "chart-grid-line" }));
        svg.appendChild(svgEl("text", { x: ml - 8, y: sy(t) + 4, "text-anchor": "end", class: "chart-tick" }, t));
        svg.appendChild(svgEl("text", { x: sx(t), y: mt + ih + 16, "text-anchor": "middle", class: "chart-tick" }, t));
      }
      if (lo < 300 && hi >= 300) {
        svg.appendChild(svgEl("line", { x1: ml, y1: sy(300), x2: W - mr, y2: sy(300), class: "chart-ref-line" }));
        svg.appendChild(svgEl("text", { x: ml + 6, y: sy(300) - 5, class: "chart-tick" }, "AQI 300 High-Risk"));
      }
      svg.appendChild(svgEl("line", { x1: sx(lo), y1: sy(lo), x2: sx(hi), y2: sy(hi), class: "series-actual", "stroke-dasharray": "6 4", "stroke-width": 1.3 }));
      const pts = (sp.scatter_sample || []).filter((p) => p.actual >= lo && p.actual <= hi);
      pts.forEach((pt) => {
        const c38 = svgEl("circle", { cx: sx(pt.actual), cy: sy(pt.v381), r: 3.1, class: "dot-champ", opacity: "0.6" });
        const c12 = svgEl("circle", { cx: sx(pt.actual), cy: sy(pt.v312), r: 3.1, class: "dot-chal", opacity: "0.65" });
        const show = () => {
          if (readout) readout.textContent = `${pt.city} (${pt.date}) — Actual: ${pt.actual} | V3.8.1: ${pt.v381} (err ${(pt.v381 - pt.actual).toFixed(1)}) | V3.12: ${pt.v312} (err ${(pt.v312 - pt.actual).toFixed(1)})`;
        };
        c38.addEventListener("mouseenter", show);
        c12.addEventListener("mouseenter", show);
        svg.appendChild(c38);
        svg.appendChild(c12);
      });
      svg.appendChild(svgEl("text", { x: ml + iw / 2, y: H - 6, "text-anchor": "middle", class: "chart-axis-title" }, `Actual Observed CPCB AQI (${lo}–${hi})`));
      if (readout) readout.textContent = `Showing ${pts.length} stratified genuine points in ${lo}–${hi} AQI range. Hover any dot to inspect errors.`;
    } else {
      const series = (sp.daily_series || {})[state.avpCity] || [];
      if (!series.length) return;
      const maxY = Math.max(350, Math.ceil(Math.max(...series.map((d) => Math.max(d.actual, d.hi80_12))) / 50) * 50);
      const sx = (i) => ml + (i / Math.max(1, series.length - 1)) * iw;
      const sy = (v) => mt + ih - (Math.max(0, Math.min(maxY, v)) / maxY) * ih;
      for (let t = 0; t <= maxY; t += 100) {
        svg.appendChild(svgEl("line", { x1: ml, y1: sy(t), x2: W - mr, y2: sy(t), class: "chart-grid-line" }));
        svg.appendChild(svgEl("text", { x: ml - 8, y: sy(t) + 4, "text-anchor": "end", class: "chart-tick" }, t));
      }
      const upper = series.map((d, i) => `${sx(i).toFixed(1)},${sy(d.hi80_12).toFixed(1)}`).join(" ");
      const lower = [...series].reverse().map((d, j) => `${sx(series.length - 1 - j).toFixed(1)},${sy(d.lo80_12).toFixed(1)}`).join(" ");
      svg.appendChild(svgEl("polygon", { points: `${upper} ${lower}`, class: "band-fill" }));
      ["actual", "v381", "v312"].forEach((key) => {
        const cls = key === "actual" ? "series-actual" : (key === "v381" ? "series-champ" : "series-chal");
        const dStr = series.map((d, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(d[key]).toFixed(1)}`).join(" ");
        svg.appendChild(svgEl("path", { d: dStr, class: cls, fill: "none", "stroke-width": key === "actual" ? 2.1 : 1.65 }));
      });
      series.forEach((d, i) => {
        const hit = svgEl("circle", { cx: sx(i), cy: sy(d.actual), r: 5, fill: "transparent", cursor: "pointer" });
        hit.addEventListener("mouseenter", () => {
          if (readout) readout.textContent = `${state.avpCity} ${d.date} — Actual: ${d.actual} | V3.8.1: ${d.v381} | V3.12: ${d.v312} (80% CI [${d.lo80_12}, ${d.hi80_12}])`;
        });
        svg.appendChild(hit);
        if (i === 0 || i === Math.floor(series.length / 2) || i === series.length - 1) {
          svg.appendChild(svgEl("text", { x: sx(i), y: mt + ih + 16, "text-anchor": "middle", class: "chart-tick" }, d.date.slice(5)));
        }
      });
      if (readout) readout.textContent = `Showing ${series.length} daily ${state.avpCity} points with V3.12 80% conformal band.`;
    }
    svg.appendChild(svgEl("line", { x1: ml, y1: mt + ih, x2: W - mr, y2: mt + ih, class: "chart-axis-line" }));
    svg.appendChild(svgEl("line", { x1: ml, y1: mt, x2: ml, y2: mt + ih, class: "chart-axis-line" }));
    clear(wrap);
    wrap.appendChild(svg);
  }

  /* ── 6. Consolidated Horizontal Bar Helper (R², RMSE, MAE, 3-Class Acc/MacroF1/BalAcc) ── */
  function renderHorizontalBar(containerId, readoutId, rows, valueKey, xMin, xMax, unit, isPct, labelFn) {
    const wrap = document.getElementById(containerId);
    const readout = document.getElementById(readoutId);
    if (!wrap || !rows.length) return;
    const W = 520, rowH = 26, mt = 14, mb = 28, ml = 132, mr = 54;
    const H = mt + mb + rows.length * rowH;
    const iw = W - ml - mr;
    const sx = (v) => ml + ((Math.max(xMin, Math.min(xMax, v)) - xMin) / (xMax - xMin)) * iw;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg", role: "img", "aria-label": containerId });

    for (let k = 0; k <= 4; k++) {
      const tv = xMin + ((xMax - xMin) * k) / 4;
      svg.appendChild(svgEl("line", { x1: sx(tv), y1: mt, x2: sx(tv), y2: H - mb, class: "chart-grid-line" }));
      svg.appendChild(svgEl("text", { x: sx(tv), y: H - mb + 14, "text-anchor": "middle", class: "chart-tick" }, isPct ? `${tv.toFixed(0)}%` : (xMax <= 1.1 ? tv.toFixed(2) : tv.toFixed(0))));
    }
    rows.forEach((r, i) => {
      const raw = Number(r[valueKey]);
      const val = isPct ? raw * 100 : raw;
      const y = mt + i * rowH + 4;
      const bh = rowH - 8;
      const isChamp = r.model === "V3.8.1" || r.model === "C3_V381_ChampRef_t57";
      const isTop = i === rows.length - 1 && !isChamp;
      const cls = isChamp ? "bar-champ" : (isTop ? "bar-chal" : "dot-actual");
      const rect = svgEl("rect", { x: ml, y, width: Math.max(2, sx(val) - ml), height: bh, rx: 3, class: cls });
      rect.addEventListener("mouseenter", () => { if (readout) readout.textContent = labelFn(r, val); });
      svg.appendChild(svgEl("text", { x: ml - 7, y: y + bh / 2 + 4, "text-anchor": "end", class: "chart-tick" }, PRETTY_MODEL[r.model] || r.model));
      svg.appendChild(rect);
      svg.appendChild(svgEl("text", { x: sx(val) + 5, y: y + bh / 2 + 4, class: "chart-tick" }, isPct ? `${val.toFixed(2)}%` : (xMax <= 1.1 ? val.toFixed(4) : val.toFixed(2)) + unit));
    });
    clear(wrap);
    wrap.appendChild(svg);
  }

  function renderConsolidatedCharts() {
    const fc = evalData?.final_consolidation;
    if (!fc) return;
    const regPick = ["Persistence_00_22", "R_PureNeural_Ens", "CB384_RMSE_log1p", "CB384_MAE_lin", "V3.8.1", "CB384_RMSE_lin", "R_Ens_Ridge_TailAware", "R_Ens_Simplex_MAE", "R_Ens_RMSE_RegBias", "R_Ens_Simplex_RMSE"];
    const rRows = (fc.regression_leaderboard || []).filter((r) => regPick.includes(r.model)).sort((a, b) => a.r2 - b.r2);
    renderHorizontalBar("chart-r2-compare", "readout-r2-compare", rRows, "r2", 0.70, 0.88, "", false,
      (r, v) => `${PRETTY_MODEL[r.model] || r.model} — R²: ${v.toFixed(4)} | RMSE: ${r.rmse.toFixed(2)} | MAE: ${r.mae.toFixed(2)} | Bias: ${r.bias >= 0 ? "+" : ""}${r.bias.toFixed(2)}`);

    const eMetric = state.errMetric;
    const eRows = [...rRows].sort((a, b) => b[eMetric] - a[eMetric]);
    renderHorizontalBar("chart-err-compare", "readout-err-compare", eRows, eMetric, 0, eMetric === "rmse" ? 36 : 20, " AQI", false,
      (r, v) => `${PRETTY_MODEL[r.model] || r.model} — ${eMetric.toUpperCase()}: ${v.toFixed(2)} AQI | R²: ${r.r2.toFixed(4)} | Bias: ${r.bias >= 0 ? "+" : ""}${r.bias.toFixed(2)}`);

    const cPick = ["C3_V381_RegMapped", "C3_V381_ChampRef_t57", "C3_CB384_Ordinal", "C3_RBest_RegMapped", "C3_Stack_ValCal_MacroF1", "C3_Stack_ValOpt_Argmax", "C3_Protected_E1T2_Opt01", "C3_Protected_V381T2_Opt01", "C3_CB384_MultiClass"];
    const cMetric = state.clsMetric;
    const cRows = (fc.classification_3class_leaderboard || []).filter((r) => cPick.includes(r.model)).sort((a, b) => a[cMetric] - b[cMetric]);
    const xmin = cMetric === "accuracy_3class" ? 87 : (cMetric === "macro_f1" ? 80 : 75);
    const xmax = cMetric === "accuracy_3class" ? 92.5 : 86;
    renderHorizontalBar("chart-cls-compare", "readout-cls-compare", cRows, cMetric, xmin, xmax, "", true,
      (r) => `${PRETTY_MODEL[r.model] || r.model} — Acc: ${(r.accuracy_3class * 100).toFixed(2)}% | Macro F1: ${(r.macro_f1 * 100).toFixed(2)}% | BalAcc: ${(r.balanced_accuracy * 100).toFixed(2)}% | Prec: ${(r.hr_precision * 100).toFixed(2)}%`);
  }

  /* ── 7. 3-Class Confusion Matrices (RAW INTEGER COUNTS ONLY — NO row %!) ── */
  function renderConfusionMatrices() {
    const wrap = document.getElementById("cm-matrices-wrap");
    const cms = evalData?.final_consolidation?.confusion_matrices_raw_counts;
    if (!wrap || !cms) return;
    const defs = [
      { key: "C3_V381_ChampRef_t57", title: "V3.8.1_2300_Clean (ChampRef)" },
      { key: state.cmChallenger, title: PRETTY_MODEL[state.cmChallenger] || state.cmChallenger },
    ];
    clear(wrap);
    defs.forEach(({ key, title }) => {
      const mat = cms[key];
      if (!mat) return;
      const tot = mat.flat().reduce((a, b) => a + b, 0);
      const diag = mat[0][0] + mat[1][1] + mat[2][2];
      const box = el("div", { class: "adv-box" });
      const tbl = el("table", { class: "cm-table" });
      tbl.appendChild(el("caption", null, `${title} — Acc ${((diag / tot) * 100).toFixed(2)}% (N=${tot.toLocaleString()})`));
      const thd = el("thead");
      const hr = el("tr");
      ["Actual \\ Pred", "≤100", "101–300", ">300"].forEach((h) => hr.appendChild(el("th", { scope: "col" }, h)));
      thd.appendChild(hr); tbl.appendChild(thd);
      const tb = el("tbody");
      ["≤100", "101–300", ">300"].forEach((rl, i) => {
        const tr = el("tr");
        tr.appendChild(el("th", { scope: "row" }, rl));
        for (let j = 0; j < 3; j++) {
          tr.appendChild(el("td", { class: i === j ? "cm-diag" : "" }, mat[i][j].toLocaleString()));
        }
        tb.appendChild(tr);
      });
      tbl.appendChild(tb); box.appendChild(tbl); wrap.appendChild(box);
    });
  }

  /* ── 8. Residual Distribution & Forecast Horizon Progression ── */
  function renderResiduals() {
    const wrapR = document.getElementById("chart-residuals");
    const readout = document.getElementById("readout-residuals");
    const sp = getSplitData(state.resSplit);
    if (!wrapR || !sp) return;
    const bins = sp.residual_hist || [];
    const maxC = Math.max(1, ...bins.map((b) => Math.max(b.v381, b.v312)));
    const W = 520, H = 250, ml = 50, mr = 16, mt = 18, mb = 36;
    const iw = W - ml - mr, ih = H - mt - mb;
    const sy = (v) => mt + ih - (v / maxC) * ih;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg", role: "img", "aria-label": "Residual error histogram" });
    for (let k = 0; k <= 4; k++) {
      const tv = Math.round((maxC * k) / 4);
      svg.appendChild(svgEl("line", { x1: ml, y1: sy(tv), x2: W - mr, y2: sy(tv), class: "chart-grid-line" }));
      svg.appendChild(svgEl("text", { x: ml - 7, y: sy(tv) + 4, "text-anchor": "end", class: "chart-tick" }, tv));
    }
    const bw = iw / Math.max(1, bins.length);
    bins.forEach((b, i) => {
      const x0 = ml + i * bw;
      const r1 = svgEl("rect", { x: x0 + 1, y: sy(b.v381), width: bw * 0.44, height: mt + ih - sy(b.v381), class: "bar-champ" });
      const r2 = svgEl("rect", { x: x0 + bw * 0.48, y: sy(b.v312), width: bw * 0.44, height: mt + ih - sy(b.v312), class: "bar-chal" });
      const show = () => { if (readout) readout.textContent = `Bin ${b.bin} AQI: V3.8.1 = ${b.v381} days | V3.12 = ${b.v312} days`; };
      r1.addEventListener("mouseenter", show); r2.addEventListener("mouseenter", show);
      svg.appendChild(r1); svg.appendChild(r2);
      if (i % 2 === 0) svg.appendChild(svgEl("text", { x: x0 + bw / 2, y: mt + ih + 15, "text-anchor": "middle", class: "chart-tick" }, Math.round(b.mid)));
    });
    svg.appendChild(svgEl("text", { x: ml + iw / 2, y: H - 4, "text-anchor": "middle", class: "chart-axis-title" }, "Prediction Error (Predicted − Actual AQI)"));
    clear(wrapR); wrapR.appendChild(svg);
  }

  function renderHorizons() {
    const wrap = document.getElementById("chart-horizons");
    const readout = document.getElementById("readout-horizons");
    const models = evalData?.headline_models || [];
    if (!wrap || models.length < 4) return;
    const W = 520, H = 250, ml = 46, mr = 16, mt = 18, mb = 44;
    const iw = W - ml - mr, ih = H - mt - mb;
    const sy = (v) => mt + ih - ((v - 75) / 25) * ih;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg", role: "img", "aria-label": "Forecast horizon progression" });
    [75, 80, 85, 90, 95, 100].forEach((t) => {
      svg.appendChild(svgEl("line", { x1: ml, y1: sy(t), x2: W - mr, y2: sy(t), class: "chart-grid-line" }));
      svg.appendChild(svgEl("text", { x: ml - 7, y: sy(t) + 4, "text-anchor": "end", class: "chart-tick" }, `${t}%`));
    });
    const labels = ["23:00 V3.8.1", "23:00 V3.12", "06:00 V3.9", "12:00 V3.9"];
    const gw = iw / 4;
    models.slice(0, 4).forEach((m, i) => {
      const x0 = ml + i * gw + gw * 0.16;
      const bw = gw * 0.30;
      const r1 = svgEl("rect", { x: x0, y: sy(m.accuracy), width: bw, height: mt + ih - sy(m.accuracy), rx: 3, class: "bar-champ" });
      const r2 = svgEl("rect", { x: x0 + bw + 4, y: sy(m.macro_f1), width: bw, height: mt + ih - sy(m.macro_f1), rx: 3, class: "bar-chal" });
      const show = () => { if (readout) readout.textContent = `${m.model} (${m.horizon}) — R²: ${m.r2} | RMSE: ${m.rmse} | Acc: ${m.accuracy}% | Macro F1: ${m.macro_f1}% | Prec: ${m.hr_precision}%`; };
      r1.addEventListener("mouseenter", show); r2.addEventListener("mouseenter", show);
      svg.appendChild(r1); svg.appendChild(r2);
      svg.appendChild(svgEl("text", { x: ml + i * gw + gw / 2, y: mt + ih + 16, "text-anchor": "middle", class: "chart-tick" }, labels[i]));
      svg.appendChild(svgEl("text", { x: ml + i * gw + gw / 2, y: mt + ih + 30, "text-anchor": "middle", class: "chart-tick" }, `R² ${m.r2}`));
    });
    clear(wrap); wrap.appendChild(svg);
  }

  /* ── 9. Feature Importance, Conformal & City Contrast ── */
  function renderFeatureImportance() {
    const wrap = document.getElementById("imp-bars-wrap");
    const note = document.getElementById("imp-source-note");
    if (!wrap) return;
    let items = [], isChal = false;
    if (state.impSource === "v381_shap") {
      items = (evalData?.v38_shap_top15?.top_15_features || []).map((x) => ({ name: x.feature, val: Number(x.mean_abs_shap) }));
      if (note) note.textContent = "V3.8.1 deployed ensemble TreeSHAP (92.01% CatBoost + 7.99% HistGBR, additivity error = 0.0 AQI).";
    } else if (state.impSource === "v312_cb") {
      isChal = true;
      items = (evalData?.v312_residual_summary?.top25_delta_importances || []).slice(0, 15).map((x) => ({ name: x.feature, val: Number(x.imp_cb) }));
      if (note) note.textContent = "V3.12 Residual ΔAQI CatBoost feature importance share (%).";
    } else {
      items = (evalData?.v310_evaluation?.treeshap_reg_cb_v310?.top_15_features || []).map((x) => ({ name: x.feature, val: Number(x.mean_abs_shap) }));
      if (note) note.textContent = "V3.10 experimental TreeSHAP (341 nocturnal/dust features).";
    }
    const maxV = Math.max(0.01, ...items.map((x) => x.val));
    clear(wrap);
    items.forEach((it) => {
      const row = el("div", { class: "imp-row" });
      row.appendChild(el("span", { class: "imp-label", title: it.name }, it.name));
      const track = el("div", { class: "imp-track" });
      const barSvg = svgEl("svg", { viewBox: "0 0 100 10", preserveAspectRatio: "none", class: "chart-svg" });
      barSvg.appendChild(svgEl("rect", { x: 0, y: 0, width: Math.max(2, (it.val / maxV) * 100).toFixed(1), height: 10, rx: 3, class: isChal ? "bar-chal" : "bar-champ" }));
      track.appendChild(barSvg); row.appendChild(track);
      row.appendChild(el("span", { class: "imp-val" }, it.val.toFixed(2)));
      wrap.appendChild(row);
    });
  }

  function renderConformal() {
    const wrapC = document.getElementById("chart-conformal");
    const readout = document.getElementById("readout-conformal");
    const sp = getSplitData("dev_bench_2025_2026");
    if (!wrapC || !sp) return;
    const target = Number(state.confLevel);
    const k38 = target === 80 ? "v381_cov80" : "v381_cov90";
    const k12 = target === 80 ? "v312_cov80" : "v312_cov90";
    const ov = sp.conformal_overall || {};
    const bands = sp.conformal_bands || [];
    const W = 520, H = 250, ml = 46, mr = 16, mt = 18, mb = 44;
    const iw = W - ml - mr, ih = H - mt - mb;
    const sy = (v) => mt + ih - (v / 100) * ih;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg", role: "img", "aria-label": `${target}% conformal coverage` });
    [0, 25, 50, 75, target, 100].forEach((t) => {
      svg.appendChild(svgEl("line", { x1: ml, y1: sy(t), x2: W - mr, y2: sy(t), class: t === target ? "chart-ref-line" : "chart-grid-line" }));
      svg.appendChild(svgEl("text", { x: ml - 7, y: sy(t) + 4, "text-anchor": "end", class: "chart-tick" }, `${t}%`));
    });
    const gw = iw / Math.max(1, bands.length);
    bands.forEach((b, i) => {
      const x0 = ml + i * gw + gw * 0.16, bw = gw * 0.3;
      const r1 = svgEl("rect", { x: x0, y: sy(b[k38]), width: bw, height: mt + ih - sy(b[k38]), rx: 3, class: "bar-champ" });
      const r2 = svgEl("rect", { x: x0 + bw + 4, y: sy(b[k12]), width: bw, height: mt + ih - sy(b[k12]), rx: 3, class: "bar-chal" });
      const show = () => { if (readout) readout.textContent = `${b.band} (n=${b.n}) — ${target}% target: V3.8.1 = ${b[k38]}% | V3.12 = ${b[k12]}%`; };
      r1.addEventListener("mouseenter", show); r2.addEventListener("mouseenter", show);
      svg.appendChild(r1); svg.appendChild(r2);
      svg.appendChild(svgEl("text", { x: ml + i * gw + gw / 2, y: mt + ih + 16, "text-anchor": "middle", class: "chart-tick" }, b.band.split(" ")[0]));
      svg.appendChild(svgEl("text", { x: ml + i * gw + gw / 2, y: mt + ih + 30, "text-anchor": "middle", class: "chart-tick" }, `n=${b.n}`));
    });
    clear(wrapC); wrapC.appendChild(svg);
    if (readout) readout.textContent = `Overall ${target}% coverage: V3.8.1 = ${ov[k38]}% | V3.12 = ${ov[k12]}%.`;
  }

  function renderCityContrast() {
    const wrap = document.getElementById("chart-city-contrast");
    if (!wrap) return;
    const cities = [...(getSplitData("dev_bench_2025_2026")?.city_wise || [])].filter((c) => typeof c.r2_v381 === "number").sort((a, b) => b.r2_v381 - a.r2_v381);
    if (cities.length < 10) return;
    const pick = [...cities.slice(0, 5), ...cities.slice(-5)];
    const W = 740, H = 240, ml = 46, mr = 16, mt = 18, mb = 60;
    const iw = W - ml - mr, ih = H - mt - mb;
    const minY = Math.min(0, Math.floor(Math.min(...pick.map((c) => Math.min(c.r2_v381, c.r2_v312))) * 5) / 5);
    const sy = (v) => mt + ih - ((v - minY) / (1 - minY)) * ih;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg", role: "img", "aria-label": "Top 5 and bottom 5 cities by R squared" });
    for (let t = Math.ceil(minY * 5) / 5; t <= 1.001; t += 0.2) {
      svg.appendChild(svgEl("line", { x1: ml, y1: sy(t), x2: W - mr, y2: sy(t), class: "chart-grid-line" }));
      svg.appendChild(svgEl("text", { x: ml - 7, y: sy(t) + 4, "text-anchor": "end", class: "chart-tick" }, t.toFixed(1)));
    }
    const zeroY = sy(0), gw = iw / pick.length;
    pick.forEach((c, i) => {
      const x0 = ml + i * gw + gw * 0.14, bw = gw * 0.32;
      [[c.r2_v381, x0, "bar-champ"], [c.r2_v312, x0 + bw + 3, "bar-chal"]].forEach(([val, x, cls]) => {
        svg.appendChild(svgEl("rect", { x, y: Math.min(sy(val), zeroY), width: bw, height: Math.max(2, Math.abs(sy(val) - zeroY)), rx: 2, class: cls }));
      });
      const label = c.city.length > 10 ? `${c.city.slice(0, 9)}…` : c.city;
      svg.appendChild(svgEl("text", { x: ml + i * gw + gw / 2, y: mt + ih + 16, "text-anchor": "middle", transform: `rotate(-25 ${ml + i * gw + gw / 2} ${mt + ih + 16})`, class: "chart-tick" }, label));
      if (i === 4) svg.appendChild(svgEl("line", { x1: ml + 5 * gw, y1: mt, x2: ml + 5 * gw, y2: mt + ih, class: "chart-ref-line" }));
    });
    svg.appendChild(svgEl("line", { x1: ml, y1: zeroY, x2: W - mr, y2: zeroY, class: "chart-axis-line" }));
    clear(wrap); wrap.appendChild(svg);
  }

  function renderProspectiveE1(data) {
    const p = data || evalData?.e1_prospective_live;
    if (!p) return;
    const setTxt = (id, v) => { const n = document.getElementById(id); if (n) n.textContent = String(v); };
    const cnt = p.counts || {};
    setTxt("e1-issued", cnt.total_issued ?? 0);
    setTxt("e1-verified", cnt.verified_pairs ?? 0);
    setTxt("e1-pending", cnt.pending_verification ?? 0);
    setTxt("e1-blocked", (cnt.blocked_feature_gap ?? 0) + (cnt.failed_api ?? 0));
    setTxt("e1-invalid", cnt.invalid_outcomes ?? 0);
    setTxt("e1-ops-issued", p.deployed_ops_separate?.issued ?? 0);
    setTxt("e1-fb-issued", p.fallback_ops_separate?.issued ?? 0);
    const per = p.live_evaluation_period || {};
    setTxt("e1-period", per.start ? `${per.start} → ${per.end}` : "Not started");

    const ms = document.getElementById("e1-milestones-list");
    if (ms && Array.isArray(p.milestones)) {
      clear(ms);
      p.milestones.forEach((m) => {
        ms.appendChild(el("li", null, `${m.reached ? "Reached" : "Pending"} — ${m.target} verified pairs (monitoring only, not promotion)`));
      });
      ms.appendChild(el("li", null, "Winner Gate: ≥1,000 pairs • ≥60 days • ≥15 cities • ≥4 regions • ≥30 HR events • ≥2 seasons (manual approval)"));
    }

    const wrap = document.getElementById("chart-live-e1-avp");
    const pts = p.actual_vs_predicted_points || [];
    if (wrap && pts.length > 0 && !p.percentages_suppressed) {
      const W = 480, H = 220, ml = 42, mr = 14, mt = 14, mb = 32;
      const iw = W - ml - mr, ih = H - mt - mb;
      const sx = (v) => ml + (Math.max(0, Math.min(500, v)) / 500) * iw;
      const sy = (v) => mt + ih - (Math.max(0, Math.min(500, v)) / 500) * ih;
      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg", role: "img", "aria-label": "Live actual versus predicted AQI" });
      svg.appendChild(svgEl("line", { x1: sx(0), y1: sy(0), x2: sx(500), y2: sy(500), class: "chart-ref-line" }));
      pts.forEach((pt) => {
        svg.appendChild(svgEl("circle", { cx: sx(pt.actual), cy: sy(pt.v381), r: 3.4, class: "dot-champ", opacity: "0.75" }));
        svg.appendChild(svgEl("circle", { cx: sx(pt.actual), cy: sy(pt.e1), r: 3.4, class: "dot-chal", opacity: "0.75" }));
      });
      svg.appendChild(svgEl("line", { x1: ml, y1: mt + ih, x2: W - mr, y2: mt + ih, class: "chart-axis-line" }));
      svg.appendChild(svgEl("line", { x1: ml, y1: mt, x2: ml, y2: mt + ih, class: "chart-axis-line" }));
      clear(wrap);
      wrap.appendChild(svg);
    }
  }

  async function refreshLiveProspective() {
    const statusMsg = document.getElementById("live-refresh-status");
    try {
      const [pJson, cJson, e1Json] = await Promise.all([
        fetch("/api/prospective/comparison").then((r) => r.json()),
        fetch("/api/collector/status").then((r) => r.json()),
        fetch("/api/prospective/e1-comparison").then((r) => r.json()),
      ]);
      const sc = pJson.shadow_counts || {};
      const setTxt = (id, v) => { const n = document.getElementById(id); if (n) n.textContent = String(v); };
      setTxt("live-verified-pairs", sc.verified_live_pairs ?? 0);
      setTxt("live-pending-pairs", sc.pending_pairs ?? 0);
      setTxt("live-strict-verified", sc.strict_2300_verified ?? 0);
      setTxt("live-pre23-pending", sc.pre23_snapshot_pending ?? 0);
      setTxt("col-hourly-rows", cJson.hourly_city_store?.total_rows ?? 0);
      setTxt("col-station-rows", cJson.station_obs_store?.total_rows ?? 0);
      setTxt("col-lag7-days", cJson.genuine_trend_readiness?.days_needed_for_lag7_retraining ?? 7);
      renderProspectiveE1(e1Json);
      if (statusMsg) statusMsg.textContent = `Updated at ${new Date().toLocaleTimeString()} (verified live: ${sc.verified_live_pairs ?? 0}).`;
    } catch (err) {
      if (statusMsg) statusMsg.textContent = `Refresh failed: ${err.message}`;
    }
  }

  function wireControls() {
    document.querySelectorAll("[data-avp-split]").forEach((b) => b.addEventListener("click", () => { state.split = b.getAttribute("data-avp-split"); setPressed("[data-avp-split]", "data-avp-split", state.split); renderAvpChart(); }));
    document.querySelectorAll("[data-avp-mode]").forEach((b) => b.addEventListener("click", () => { state.avpMode = b.getAttribute("data-avp-mode"); setPressed("[data-avp-mode]", "data-avp-mode", state.avpMode); renderAvpChart(); }));
    document.querySelectorAll("[data-avp-zoom]").forEach((b) => b.addEventListener("click", () => { state.avpZoom = b.getAttribute("data-avp-zoom"); setPressed("[data-avp-zoom]", "data-avp-zoom", state.avpZoom); renderAvpChart(); }));
    const cs = document.getElementById("avp-city-select");
    if (cs) cs.addEventListener("change", () => { state.avpCity = cs.value; renderAvpChart(); });
    document.querySelectorAll("[data-err-metric]").forEach((b) => b.addEventListener("click", () => { state.errMetric = b.getAttribute("data-err-metric"); setPressed("[data-err-metric]", "data-err-metric", state.errMetric); renderConsolidatedCharts(); }));
    document.querySelectorAll("[data-cls-metric]").forEach((b) => b.addEventListener("click", () => { state.clsMetric = b.getAttribute("data-cls-metric"); setPressed("[data-cls-metric]", "data-cls-metric", state.clsMetric); renderConsolidatedCharts(); }));
    const cmSel = document.getElementById("cm-challenger-select");
    if (cmSel) cmSel.addEventListener("change", () => { state.cmChallenger = cmSel.value; renderConfusionMatrices(); });
    document.querySelectorAll("[data-res-split]").forEach((b) => b.addEventListener("click", () => { state.resSplit = b.getAttribute("data-res-split"); setPressed("[data-res-split]", "data-res-split", state.resSplit); renderResiduals(); }));
    document.querySelectorAll("[data-imp-src]").forEach((b) => b.addEventListener("click", () => { state.impSource = b.getAttribute("data-imp-src"); setPressed("[data-imp-src]", "data-imp-src", state.impSource); renderFeatureImportance(); }));
    document.querySelectorAll("[data-conf-level]").forEach((b) => b.addEventListener("click", () => { state.confLevel = b.getAttribute("data-conf-level"); setPressed("[data-conf-level]", "data-conf-level", state.confLevel); renderConformal(); }));
    const rb = document.getElementById("btn-refresh-live");
    if (rb) rb.addEventListener("click", refreshLiveProspective);
  }

  async function init() {
    initHintTooltips();
    initTabs();
    initPipeline();
    initSortableTables();
    wireControls();
    try {
      const resp = await fetch("/api/models/evaluation");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      evalData = await resp.json();
      renderAvpChart();
      renderConsolidatedCharts();
      renderConfusionMatrices();
      renderResiduals();
      renderHorizons();
      renderFeatureImportance();
      renderConformal();
      renderCityContrast();
      renderProspectiveE1();
    } catch (err) {
      console.error("Failed loading evaluation payload:", err);
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
