/**
 * AirSeva Phase 3 — Interactive Monthly AQI Calendar & Analytics Controller (/planner).
 * Genuine CPCB/XKDR observations, modeled estimates, Day +1 validated ML forecast & Day +2..+7 heuristic outlooks,
 * matched v3_predictions errors, strictly separated stats, SVG charts, and spatial arrow-key grid.
 * Zero external CDNs; zero innerHTML; zero inline styles (strict CSP style-src 'self' safe).
 */
(function () {
  "use strict";

  const C = window.AirSevaCommon;
  if (!C) return;

  const MONTHS = [
    "", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
  ];
  const CAT_ORDER = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"];
  const CAT_TONES = {
    Good: "good", Satisfactory: "sat", Moderate: "mod",
    Poor: "poor", "Very Poor": "vpoor", Severe: "sev",
  };
  const STATUS_LABELS = {
    observed: "Observed",
    modeled: "Modeled",
    forecast: "Forecast",
    outlook: "Outlook",
    pending: "Pending",
    seasonal: "Seasonal",
    unavailable: "No Data",
  };
  const LAYER1_TO_CANONICAL = {
    "GO OUTDOORS": "You can go outside — normal precautions recommended.",
    "GO WITH CAUTION": "You can go outside, but be careful.",
    "LIMIT OUTDOOR ACTIVITIES": "Limit outdoor activities.",
    "STAY INDOORS IF POSSIBLE": "Prefer staying indoors.",
    "DATA UNAVAILABLE / UNCERTAIN": "Insufficient information to recommend.",
  };
  let canonAdvAbort = null;
  let canonAdvSeq = 0;

  function selectedPlannerMulti() {
    const boxes = Array.from(document.querySelectorAll('#pl-multi-profiles input[type="checkbox"]:checked'));
    const noKnown = boxes.some((b) => b.value === "no_known_condition");
    const notSure = boxes.some((b) => b.value === "not_sure");
    const mapLegacy = { respiratory: "copd_chronic_lung", pollution_sensitive: "respiratory_allergies" };
    return {
      profiles: boxes.map((b) => mapLegacy[b.value] || b.value).filter((v) => v !== "no_known_condition" && v !== "not_sure"),
      noKnown,
      notSure,
    };
  }

  async function syncCanonicalDayAdvisory(cell) {
    const city = document.getElementById("pl-city")?.value || "Delhi";
    const mode = document.getElementById("pl-mode")?.value || "live";
    if (mode !== "live" || (!cell.is_today && cell.horizon !== "Day +1")) return;
    const seq = ++canonAdvSeq;
    if (canonAdvAbort) canonAdvAbort.abort();
    canonAdvAbort = new AbortController();
    const mp = selectedPlannerMulti();
    try {
      const res = await fetch("/api/health/assess", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: canonAdvAbort.signal,
        body: JSON.stringify({
          city,
          mode,
          profiles: mp.profiles,
          no_known_condition: mp.noKnown,
          not_sure: mp.notSure,
          activity: document.getElementById("pl-activity")?.value || "walking",
          duration_minutes: Number(document.getElementById("pl-duration")?.value || 30),
        }),
      });
      if (!res.ok || seq !== canonAdvSeq) return;
      const d = await res.json();
      if (seq !== canonAdvSeq) return;
      const rec = d.recommendation || {};
      const badge = document.getElementById("pi-rec");
      if (badge && (rec.friendly_label || rec.label)) {
        const toneMap = { green: "green", yellow: "yellow", orange: "orange", red: "red", grey: "grey" };
        badge.className = `rec-badge rec-${toneMap[rec.tone] || "grey"}`;
        badge.textContent = rec.friendly_label || rec.label;
      }
      const rsn = document.getElementById("pi-reason");
      if (rsn && d.why_concerning) rsn.textContent = d.why_concerning;
      if (Array.isArray(d.precautions) && d.precautions.length) {
        C.populateBullets(document.getElementById("pi-precautions"), d.precautions);
      }
    } catch (_) {}
  }

  const plState = {
    year: null,
    month: null,
    selectedDate: null,
    activePoll: "PM2.5",
    lastCal: null,
    reqSeq: 0,
    abort: null,
  };

  function populateYears(years, selectedYear) {
    const sel = document.getElementById("pl-year-num");
    if (!sel) return;
    const list = years && years.length ? years : Array.from({ length: 13 }, (_, i) => 2015 + i);
    const sig = list.join(",");
    if (sel.dataset.sig !== sig) {
      C.clear(sel);
      list.forEach((y) => {
        const opt = C.el("option", "", String(y));
        opt.value = String(y);
        sel.appendChild(opt);
      });
      sel.dataset.sig = sig;
    }
    if (selectedYear) sel.value = String(selectedYear);
  }

  function setStatus(msg, isError, showRetry) {
    const bar = document.getElementById("pl-status-bar");
    const txt = document.getElementById("pl-status-text");
    const retry = document.getElementById("pl-retry-btn");
    if (!bar || !txt) return;
    if (!msg) {
      bar.setAttribute("hidden", "");
      return;
    }
    bar.removeAttribute("hidden");
    bar.className = isError ? "pl-status-bar is-error" : "pl-status-bar";
    txt.textContent = msg;
    if (retry) {
      if (showRetry) retry.removeAttribute("hidden");
      else retry.setAttribute("hidden", "");
    }
  }

  function fmtUnit(p) {
    return p === "CO" ? "mg/m³" : "µg/m³";
  }

  function fmtPoll(p) {
    if (p === "NO2") return "NO₂";
    if (p === "SO2") return "SO₂";
    if (p === "O3") return "O₃";
    return p;
  }

  function renderAnalytics(cal) {
    const a = cal.analytics || {};
    const os = a.observed_stats || {};
    const ms = a.modeled_stats || {};
    const fs = a.forecast_stats || {};
    const ovp = a.obs_vs_pred || {};

    const modeBadge = document.getElementById("pl-mode-badge");
    if (modeBadge) {
      modeBadge.className = a.mode === "replay" ? "tag-pill replay" : "tag-pill obs";
      modeBadge.textContent = a.mode === "replay" ? "Historical Archive (Not Live)" : "Live Operational + Forecast";
    }
    const statsNote = document.getElementById("pl-stats-note");
    if (statsNote) {
      statsNote.textContent = os.observed_days > 0
        ? `Historical stats computed from ${os.observed_days} actual CPCB observed days only; modeled (${ms.days || 0}d) and forecast (${fs.days || 0}d) summaries stay separate.`
        : "No completed actual CPCB archive observations in this month. Forecasts & seasonal outlook are kept strictly separate.";
    }

    document.getElementById("st-obs-avg").textContent = os.avg_aqi !== null && os.avg_aqi !== undefined ? `${os.avg_aqi}` : "—";
    document.getElementById("st-obs-med").textContent = os.median_aqi !== null && os.median_aqi !== undefined ? `Median: ${os.median_aqi} AQI` : "No actual obs yet";

    if (os.best_day) {
      document.getElementById("st-best-aqi").textContent = `${os.best_day.aqi} AQI`;
      document.getElementById("st-best-date").textContent = `${os.best_day.date} (${os.best_day.category})`;
    } else {
      document.getElementById("st-best-aqi").textContent = "—";
      document.getElementById("st-best-date").textContent = "Actual obs only";
    }

    if (os.worst_day) {
      document.getElementById("st-worst-aqi").textContent = `${os.worst_day.aqi} AQI`;
      document.getElementById("st-worst-date").textContent = `${os.worst_day.date} (${os.worst_day.category})`;
    } else {
      document.getElementById("st-worst-aqi").textContent = "—";
      document.getElementById("st-worst-date").textContent = "Actual obs only";
    }

    document.getElementById("st-obs-count").textContent = `${os.observed_days || 0} / ${a.days_in_month || 0}`;
    document.getElementById("st-missing-count").textContent = `${os.missing_days || 0} missing past/today`;

    const fmParts = [];
    if (fs.days > 0) fmParts.push(`${fs.days}d fcst (avg ${fs.avg_aqi})`);
    if (ms.days > 0) fmParts.push(`${ms.days}d modeled (avg ${ms.avg_aqi})`);
    document.getElementById("st-fcst-count").textContent = fs.days || ms.days ? `${fs.days || 0} / ${ms.days || 0}` : "0";
    document.getElementById("st-fcst-sub").textContent = fmParts.length
      ? `${fmParts.join(" · ")} · Pending: ${fs.pending_days || 0}`
      : `Pending: ${fs.pending_days || 0}`;

    // 6-Category stacked bar (observed only; pure SVG so zero inline CSS)
    const barEl = document.getElementById("pl-cat-bar");
    const countsEl = document.getElementById("pl-cat-counts");
    C.clear(barEl);
    C.clear(countsEl);
    const cats = os.category_counts || {};
    const totalObs = os.observed_days || 0;
    if (totalObs > 0) {
      const svgBar = C.svgEl("svg", { viewBox: "0 0 100 4", preserveAspectRatio: "none", class: "pl-cat-svg" });
      let xCur = 0;
      CAT_ORDER.forEach((cat) => {
        const n = cats[cat] || 0;
        if (n > 0) {
          const w = (n / totalObs) * 100;
          const rect = C.svgEl("rect", { x: xCur.toFixed(2), y: 0, width: w.toFixed(2), height: 4, class: `pl-cat-seg tone-${CAT_TONES[cat]}` });
          const titleEl = C.svgEl("title", {}, `${cat}: ${n} day${n === 1 ? "" : "s"}`);
          rect.appendChild(titleEl);
          svgBar.appendChild(rect);
          xCur += w;
        }
        const item = C.el("span");
        const dot = C.el("span", `pl-leg-dot ${CAT_TONES[cat]}`);
        dot.setAttribute("aria-hidden", "true");
        item.appendChild(dot);
        item.appendChild(document.createTextNode(`${cat}: `));
        item.appendChild(C.el("strong", "", n));
        countsEl.appendChild(item);
      });
      barEl.appendChild(svgBar);
    } else {
      countsEl.textContent = "Category counts require completed actual CPCB observations (none recorded for this month yet).";
    }

    renderAqiTrendChart(a.daily_series || []);
    renderPollutantTrendChart(a.daily_series || [], plState.activePoll);
    renderObsVsPredChart(ovp);

    const alt = cal.alternative_day_recommendation || {};
    document.getElementById("pl-alt-banner").textContent = alt.message || "No validated alternative-day outlook within this calendar view.";
  }

  function renderAqiTrendChart(series) {
    const wrap = document.getElementById("pl-aqi-chart-wrap");
    const readout = document.getElementById("pl-aqi-readout");
    C.clear(wrap);

    const valid = series.filter((d) => d.aqi !== null && d.aqi !== undefined && isFinite(Number(d.aqi)));
    if (valid.length < 1) {
      wrap.appendChild(C.el("p", "muted-note", "No recorded or validated short-term AQI values available for this month. Distant future months intentionally display qualitative seasonal frequencies only."));
      if (readout) readout.textContent = "No numerical daily AQI series for this month.";
      return;
    }

    const maxY = Math.max(200, Math.ceil(Math.max(...valid.map((d) => Number(d.pred_high || d.aqi))) / 50) * 50);
    const W = 740, H = 190, ml = 40, mr = 18, mt = 14, mb = 28;
    const iw = W - ml - mr, ih = H - mt - mb;
    const sx = (day) => ml + ((day - 1) / Math.max(1, series.length - 1)) * iw;
    const sy = (v) => mt + ih - (Math.max(0, Math.min(maxY, Number(v))) / maxY) * ih;
    const svg = C.svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "dash-svg", role: "img", "aria-label": "Monthly daily AQI trend separated by source" });

    [0, Math.round(maxY / 2), maxY].forEach((t) => {
      svg.appendChild(C.svgEl("line", { x1: ml, y1: sy(t), x2: W - mr, y2: sy(t), class: "chart-grid-line" }));
      svg.appendChild(C.svgEl("text", { x: ml - 6, y: sy(t) + 3, "text-anchor": "end", class: "chart-tick" }, t));
    });
    if (maxY >= 300) {
      svg.appendChild(C.svgEl("line", { x1: ml, y1: sy(300), x2: W - mr, y2: sy(300), class: "chart-ref-line" }));
    }

    const byKind = (kind) => series.filter((d) => d.status_kind === kind && d.aqi !== null);
    const drawLine = (pts, cls, areaCls) => {
      if (pts.length < 2) return;
      const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.day).toFixed(1)},${sy(p.aqi).toFixed(1)}`).join(" ");
      if (areaCls) {
        const ad = `${d} L${sx(pts[pts.length - 1].day).toFixed(1)},${mt + ih} L${sx(pts[0].day).toFixed(1)},${mt + ih} Z`;
        svg.appendChild(C.svgEl("path", { d: ad, class: areaCls }));
      }
      svg.appendChild(C.svgEl("path", { d, class: cls, fill: "none" }));
    };
    drawLine(byKind("observed"), "pl-chart-line-obs", "pl-chart-area-obs");
    drawLine(byKind("modeled"), "pl-chart-line-mod");
    drawLine(byKind("forecast"), "pl-chart-line-pred");

    // Draw dots & hover tooltips
    valid.forEach((p) => {
      if (p.status_kind === "forecast" && p.pred_low !== null && p.pred_high !== null) {
        svg.appendChild(C.svgEl("line", { x1: sx(p.day), y1: sy(p.pred_low), x2: sx(p.day), y2: sy(p.pred_high), class: "chart-err-whisker" }));
      }
      const cls = p.status_kind === "forecast" ? "pl-chart-dot-pred" : (p.status_kind === "modeled" ? "pl-chart-dot-mod" : "pl-chart-dot-obs");
      const dot = C.svgEl("circle", { cx: sx(p.day), cy: sy(p.aqi), r: p.status_kind === "forecast" ? 4.8 : 3.6, class: cls, tabindex: "0" });
      const show = () => {
        if (readout) {
          readout.textContent = `${p.date} (${STATUS_LABELS[p.status_kind] || p.status_kind}): ${p.aqi} AQI — ${p.cpcb_category || ""}`;
        }
      };
      dot.addEventListener("mouseenter", show);
      dot.addEventListener("focus", show);
      svg.appendChild(dot);
    });

    [1, 8, 15, 22, series.length].forEach((dNum) => {
      if (dNum > series.length) return;
      const anchor = dNum === 1 ? "start" : dNum === series.length ? "end" : "middle";
      svg.appendChild(C.svgEl("text", { x: sx(dNum), y: H - 8, "text-anchor": anchor, class: "chart-tick" }, `D${dNum}`));
    });
    wrap.appendChild(svg);
    if (readout) {
      readout.textContent = `${valid.length} daily point(s) plotted (teal = observed, blue = modeled, dashed amber = validated forecast).`;
    }
  }

  function renderPollutantTrendChart(series, poll) {
    const wrap = document.getElementById("pl-poll-chart-wrap");
    const readout = document.getElementById("pl-poll-readout");
    C.clear(wrap);

    const pts = series.filter((d) => d[poll] !== null && d[poll] !== undefined && isFinite(Number(d[poll])) && (d.status_kind === "observed" || d.status_kind === "modeled"));
    if (pts.length < 2) {
      wrap.appendChild(C.el("p", "muted-note", `Insufficient recorded ${fmtPoll(poll)} observations in this month to plot a trend.`));
      if (readout) readout.textContent = `${fmtPoll(poll)}: ${pts.length} recorded day(s).`;
      return;
    }

    const maxY = Math.max(poll === "CO" ? 2 : 50, Math.ceil(Math.max(...pts.map((p) => Number(p[poll]))) * 1.15));
    const W = 740, H = 180, ml = 44, mr = 18, mt = 14, mb = 28;
    const iw = W - ml - mr, ih = H - mt - mb;
    const sx = (day) => ml + ((day - 1) / Math.max(1, series.length - 1)) * iw;
    const sy = (v) => mt + ih - (Math.max(0, Math.min(maxY, Number(v))) / maxY) * ih;
    const svg = C.svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "dash-svg", role: "img", "aria-label": `${fmtPoll(poll)} monthly concentration trend` });

    [0, maxY / 2, maxY].forEach((t) => {
      svg.appendChild(C.svgEl("line", { x1: ml, y1: sy(t), x2: W - mr, y2: sy(t), class: "chart-grid-line" }));
      svg.appendChild(C.svgEl("text", { x: ml - 6, y: sy(t) + 3, "text-anchor": "end", class: "chart-tick" }, poll === "CO" ? t.toFixed(1) : Math.round(t)));
    });

    const lineD = pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.day).toFixed(1)},${sy(p[poll]).toFixed(1)}`).join(" ");
    svg.appendChild(C.svgEl("path", { d: lineD, class: "pl-chart-line-obs", fill: "none" }));
    pts.forEach((p) => {
      const dot = C.svgEl("circle", { cx: sx(p.day), cy: sy(p[poll]), r: 3.4, class: "pl-chart-dot-obs", tabindex: "0" });
      const show = () => {
        if (readout) readout.textContent = `${p.date} — ${fmtPoll(poll)}: ${p[poll]} ${fmtUnit(poll)} (${STATUS_LABELS[p.status_kind]})`;
      };
      dot.addEventListener("mouseenter", show);
      dot.addEventListener("focus", show);
      svg.appendChild(dot);
    });
    [1, 8, 15, 22, series.length].forEach((dNum) => {
      if (dNum > series.length) return;
      const anchor = dNum === 1 ? "start" : dNum === series.length ? "end" : "middle";
      svg.appendChild(C.svgEl("text", { x: sx(dNum), y: H - 8, "text-anchor": anchor, class: "chart-tick" }, `D${dNum}`));
    });
    wrap.appendChild(svg);
    if (readout) readout.textContent = `${pts.length} recorded day(s) of ${fmtPoll(poll)} (${fmtUnit(poll)}).`;
  }

  function renderObsVsPredChart(ovp) {
    const metricsEl = document.getElementById("pl-ovp-metrics");
    const wrap = document.getElementById("pl-ovp-chart-wrap");
    const readout = document.getElementById("pl-ovp-readout");
    C.clear(metricsEl);
    C.clear(wrap);

    const pairs = (ovp && ovp.pairs) || [];
    if (!pairs.length) {
      wrap.appendChild(C.el("p", "muted-note", "No matched observed vs previously issued forecast pairs exist for this city-month yet. Try October or November 2026 to inspect verified historical benchmark comparisons."));
      if (readout) readout.textContent = "0 matched pairs in this month.";
      return;
    }

    const srcTag = ovp.contains_backtest ? "Historical Benchmark (is_backtest=1)" : "Verified Live Prospective";
    metricsEl.appendChild(C.el("span", ovp.contains_backtest ? "tag-pill replay" : "tag-pill obs", srcTag));
    metricsEl.appendChild(C.el("span", "tag-pill", `Matched: ${ovp.count}d`));
    metricsEl.appendChild(C.el("span", "tag-pill", `MAE: ${ovp.mae} AQI`));
    metricsEl.appendChild(C.el("span", "tag-pill", `RMSE: ${ovp.rmse} AQI`));
    metricsEl.appendChild(C.el("span", "tag-pill", `Bias (Pred−Obs): ${ovp.bias > 0 ? "+" : ""}${ovp.bias}`));

    const maxY = Math.max(200, Math.ceil(Math.max(...pairs.map((p) => Math.max(p.observed_aqi, p.predicted_aqi, p.high || 0))) / 50) * 50);
    const W = 740, H = 190, ml = 40, mr = 18, mt = 14, mb = 30;
    const iw = W - ml - mr, ih = H - mt - mb;
    const sx = (i) => ml + (i / Math.max(1, pairs.length - 1)) * iw;
    const sy = (v) => mt + ih - (Math.max(0, Math.min(maxY, Number(v))) / maxY) * ih;
    const svg = C.svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "dash-svg", role: "img", "aria-label": "Matched observed versus predicted AQI comparison" });

    [0, Math.round(maxY / 2), maxY].forEach((t) => {
      svg.appendChild(C.svgEl("line", { x1: ml, y1: sy(t), x2: W - mr, y2: sy(t), class: "chart-grid-line" }));
      svg.appendChild(C.svgEl("text", { x: ml - 6, y: sy(t) + 3, "text-anchor": "end", class: "chart-tick" }, t));
    });

    if (pairs.length >= 2) {
      svg.appendChild(C.svgEl("path", { d: pairs.map((p, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(p.observed_aqi).toFixed(1)}`).join(" "), class: "pl-chart-line-obs", fill: "none" }));
      svg.appendChild(C.svgEl("path", { d: pairs.map((p, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(p.predicted_aqi).toFixed(1)}`).join(" "), class: "pl-chart-line-pred", fill: "none" }));
    }

    pairs.forEach((p, i) => {
      const d1 = C.svgEl("circle", { cx: sx(i), cy: sy(p.observed_aqi), r: 3.8, class: "pl-chart-dot-obs", tabindex: "0" });
      const d2 = C.svgEl("circle", { cx: sx(i), cy: sy(p.predicted_aqi), r: 4.2, class: "pl-chart-dot-pred", tabindex: "0" });
      const show = () => {
        if (readout) {
          readout.textContent = `${p.date} — Observed: ${p.observed_aqi} vs Predicted: ${p.predicted_aqi} (Error: ${p.error > 0 ? "+" : ""}${p.error} AQI, |Err| ${p.abs_error})`;
        }
      };
      [d1, d2].forEach((el) => { el.addEventListener("mouseenter", show); el.addEventListener("focus", show); svg.appendChild(el); });
      if (i === 0 || i === pairs.length - 1 || i === Math.floor(pairs.length / 2)) {
        const anchor = i === 0 ? "start" : i === pairs.length - 1 ? "end" : "middle";
        svg.appendChild(C.svgEl("text", { x: sx(i), y: H - 8, "text-anchor": anchor, class: "chart-tick" }, p.date.slice(5)));
      }
    });
    wrap.appendChild(svg);
    if (readout) readout.textContent = `${pairs.length} matched pairs (solid teal = observed, dashed amber = previously issued forecast).`;
  }

  function renderInspector(cell) {
    if (!cell) return;
    plState.selectedDate = cell.date || null;
    document.getElementById("pi-info-type").textContent = cell.information_type || "--";
    document.getElementById("pi-date").textContent = cell.is_today ? `${cell.date} (Today)` : (cell.date || "--");

    const cKey = cell.color_key || "grey";
    const badge = document.getElementById("pi-rec");
    badge.className = `rec-badge rec-${cKey}`;
    badge.textContent = LAYER1_TO_CANONICAL[cell.recommendation] || cell.recommendation || "Insufficient information to recommend.";

    const sPill = document.getElementById("pi-status-pill");
    const sk = cell.status_kind || "unavailable";
    sPill.textContent = STATUS_LABELS[sk] || sk;
    sPill.className = sk === "observed" ? "tag-pill obs"
      : sk === "modeled" ? "tag-pill modeled"
      : sk === "forecast" ? "tag-pill fcst"
      : sk === "pending" || sk === "seasonal" ? "tag-pill replay"
      : "tag-pill";

    // Observed / Outlook vs Predicted pair
    document.getElementById("pi-aqi").textContent = cell.aqi !== null && cell.aqi !== undefined ? `${cell.aqi} AQI` : (cell.aqi_display || "No Data");
    document.getElementById("pi-cat-sub").textContent = cell.cpcb_category || (sk === "seasonal" ? "Historical freq. outlook" : "No valid NAQI");

    const pred = cell.prediction || null;
    if (pred && pred.predicted_aqi !== null) {
      document.getElementById("pi-pred-aqi").textContent = `${pred.predicted_aqi} AQI`;
      const lbl = pred.is_backtest ? "backtest" : "live";
      if (pred.error_pred_minus_actual !== null && pred.error_pred_minus_actual !== undefined) {
        const sgn = pred.error_pred_minus_actual > 0 ? "+" : "";
        document.getElementById("pi-error-sub").textContent = `Err ${sgn}${pred.error_pred_minus_actual} (|${pred.abs_error}|, ${lbl})`;
      } else {
        document.getElementById("pi-error-sub").textContent = `Issued ${lbl} (${pred.lower_bound ?? "--"}–${pred.upper_bound ?? "--"})`;
      }
    } else if (sk === "forecast" && cell.aqi !== null) {
      document.getElementById("pi-pred-aqi").textContent = `${cell.aqi} AQI`;
      document.getElementById("pi-error-sub").textContent = "Pending verification";
    } else {
      document.getElementById("pi-pred-aqi").textContent = "—";
      document.getElementById("pi-error-sub").textContent = "No matched forecast";
    }

    document.getElementById("pi-dom").textContent = cell.dominant_pollutant ? fmtPoll(cell.dominant_pollutant) : "—";
    document.getElementById("pi-uncertainty").textContent =
      pred && pred.lower_bound !== null && pred.upper_bound !== null
        ? `80% [${pred.lower_bound}–${pred.upper_bound}]`
        : (cell.uncertainty || "—");
    document.getElementById("pi-source-ts").textContent = cell.source_timestamp || "—";
    document.getElementById("pi-issued-ts").textContent =
      pred && pred.issued_at ? String(pred.issued_at).slice(0, 16).replace("T", " ") : (sk === "forecast" ? (cell.source_timestamp || "—") : "—");
    document.getElementById("pi-horizon").textContent =
      cell.obs_hours_completed !== undefined && sk === "pending"
        ? `Pending (${cell.obs_hours_completed}/16h obs)`
        : (cell.horizon || STATUS_LABELS[sk] || "—");

    const w = cell.weather || null;
    const wb = cell.weather_badge || null;
    let wxLine = "—";
    if (wb && wb.temp_c !== null && wb.temp_c !== undefined) {
      const hTxt = wb.hazard ? ` · Hazard: ${wb.hazard.replace(/_/g, " ")}` : "";
      wxLine = `${wb.label || "Weather"} · ${wb.temp_c}°C (${wb.status})${hTxt}`;
    } else if (w) {
      wxLine = [w.temp !== null ? `${w.temp}°C` : null, w.wind !== null ? `${w.wind} km/h` : null, w.rain !== null ? `${w.rain} mm` : null].filter(Boolean).join(" · ") || "—";
    }
    document.getElementById("pi-weather").textContent = wxLine;
    const pv = cell.provenance_record || null;
    const pvEl = document.getElementById("pi-provenance");
    if (pvEl) pvEl.textContent = pv ? `${pv.record_status} · ${pv.freshness_status} · ${pv.data_source}` : "—";

    const shNote = document.getElementById("pi-shadow-note");
    if (cell.shadow_prediction && cell.shadow_prediction.predicted_aqi !== null) {
      shNote.removeAttribute("hidden");
      shNote.textContent = `V3.12 Residual shadow prediction (not active): ${cell.shadow_prediction.predicted_aqi} AQI [${cell.shadow_prediction.lower_bound ?? "--"}–${cell.shadow_prediction.upper_bound ?? "--"}].`;
    } else {
      shNote.setAttribute("hidden", "");
    }

    const pollEl = document.getElementById("pi-pollutants");
    C.clear(pollEl);
    const pInfo = cell.pollutant_info || {};
    const seasEntries = Object.entries(cell.seasonal_probabilities || {});
    if (Object.keys(pInfo).length > 0) {
      ["PM2.5", "PM10", "NO2", "O3", "SO2", "CO"].forEach((k) => {
        const val = pInfo[k];
        const chip = C.el("div", cell.dominant_pollutant === k ? "poll-chip is-dom" : "poll-chip");
        chip.appendChild(C.el("span", "poll-lbl", cell.dominant_pollutant === k ? `${fmtPoll(k)} · DOM` : fmtPoll(k)));
        chip.appendChild(C.el("strong", "", val === null || val === undefined ? "N/A" : `${val} ${fmtUnit(k)}`));
        pollEl.appendChild(chip);
      });
    } else if (seasEntries.length > 0) {
      seasEntries.forEach(([cat, pct]) => {
        const chip = C.el("div", "poll-chip");
        chip.appendChild(C.el("span", "poll-lbl", cat));
        chip.appendChild(C.el("strong", "", `${pct}%`));
        pollEl.appendChild(chip);
      });
    } else {
      pollEl.appendChild(C.el("span", "muted-note", "Pollutant concentrations unavailable for this date."));
    }

    const adv = cell.advisory || {};
    document.getElementById("pi-reason").textContent = adv.reason || "No advisory details available.";
    C.populateBullets(document.getElementById("pi-precautions"), adv.precautions || []);
    if (adv.medical_disclaimer) {
      document.getElementById("pi-disclaimer").textContent = adv.medical_disclaimer;
    }
    syncCanonicalDayAdvisory(cell);
  }

  function renderCalendar(cal) {
    plState.lastCal = cal;
    plState.year = cal.year;
    plState.month = cal.month;

    document.getElementById("pl-month-heading").textContent = `${cal.city} — ${cal.month_label || `${MONTHS[cal.month]} ${cal.year}`}`;
    document.getElementById("pl-month-num").value = String(cal.month);
    populateYears((cal.analytics || {}).available_years, cal.year);

    renderAnalytics(cal);

    const grid = document.getElementById("pl-calendar-grid");
    C.clear(grid);
    // Subtle transition replay
    grid.classList.remove("is-switching");
    void grid.offsetWidth;
    grid.classList.add("is-switching");

    const allBtns = [];
    let defaultPick = null;

    (cal.weeks || []).forEach((wk) => {
      wk.forEach((cell) => {
        if (!cell.in_month) {
          const empty = C.el("div", "pl-cell-empty");
          empty.setAttribute("aria-hidden", "true");
          grid.appendChild(empty);
          return;
        }
        const tone = cell.cpcb_tone || "na";
        const sk = cell.status_kind || "unavailable";
        const cls = `pl-day-btn tone-${tone} kind-${sk}${cell.is_today ? " is-today" : ""}`;
        const btn = C.el("button", cls);
        btn.type = "button";
        btn.dataset.date = cell.date;
        btn.setAttribute("role", "gridcell");
        btn.setAttribute("tabindex", "-1");
        btn.setAttribute(
          "aria-label",
          `${cell.date}: ${cell.aqi !== null ? `${cell.aqi} AQI, ${cell.cpcb_category || ""}` : cell.aqi_display}, ${STATUS_LABELS[sk] || sk}`
        );

        const top = C.el("div", "pl-cell-top");
        top.appendChild(C.el("span", "pl-day-num", cell.day));
        if (cell.is_today) top.appendChild(C.el("span", "pl-today-tag", "Today"));
        btn.appendChild(top);

        const mid = C.el("div", "pl-cell-mid");
        mid.appendChild(C.el("strong", "pl-cell-aqi", cell.aqi !== null && cell.aqi !== undefined ? Math.round(Number(cell.aqi)) : (sk === "seasonal" ? "Seas." : "—")));
        mid.appendChild(C.el("span", "pl-cell-cat", cell.cpcb_category || (sk === "seasonal" ? "Outlook" : (sk === "pending" ? "Pending" : "No Data"))));
        btn.appendChild(mid);

        // Genuine daily weather badge (shown ONLY where verified data exists)
        const wb = cell.weather_badge || null;
        if (wb && wb.temp_c !== null && wb.temp_c !== undefined) {
          const wRow = C.el("div", "pl-wx-row");
          const ic = wb.icon || "unavailable";
          if (ic !== "unavailable") {
            const wSvg = C.svgEl("svg", { viewBox: "0 0 24 24", class: "pl-wx-ico", "aria-hidden": "true", fill: "none", stroke: "currentColor", "stroke-width": "2" });
            if (ic === "sun") {
              wSvg.appendChild(C.svgEl("circle", { cx: 12, cy: 12, r: 4, stroke: "#fbbf24" }));
            } else if (ic === "moon") {
              wSvg.appendChild(C.svgEl("path", { d: "M21 12.8A9 9 0 1 1 11.2 3 7 7 0 0 0 21 12.8z", stroke: "#93c5fd" }));
            } else if (ic === "thunderstorm") {
              wSvg.appendChild(C.svgEl("path", { d: "M13 3L6 13h5l-1 8 7-10h-5l1-8z", stroke: "#facc15" }));
            } else if (ic === "rain" || ic === "heavy_rain" || ic === "drizzle") {
              wSvg.appendChild(C.svgEl("path", { d: "M7 14h10a3 3 0 0 0 .3-6 4.5 4.5 0 0 0-8.6-.8A2.8 2.8 0 0 0 7 14z", stroke: "#38bdf8" }));
            } else {
              wSvg.appendChild(C.svgEl("path", { d: "M6 17h11a3 3 0 0 0 .3-6 4.5 4.5 0 0 0-8.6-.8A2.8 2.8 0 0 0 6 17z", stroke: "#cbd5e1" }));
            }
            wRow.appendChild(wSvg);
          }
          const tSpan = C.el("span", "", `${Math.round(Number(wb.temp_c))}°`);
          wRow.appendChild(tSpan);
          if (wb.hazard) wRow.appendChild(C.el("span", "pl-haz-tag", "!"));
          wRow.title = `${wb.label || "Weather"} · ${wb.temp_c}°C (${wb.status})${wb.hazard ? " · " + wb.hazard : ""}`;
          btn.appendChild(wRow);
        }

        const recLbl = String(cell.recommendation || "");
        const recShort = recLbl.includes("GO OUTDOORS") ? "Go"
          : recLbl.includes("CAUTION") ? "Caut."
          : recLbl.includes("LIMIT") ? "Limit"
          : recLbl.includes("INDOORS") ? "Indoor" : "";
        if (recShort) btn.appendChild(C.el("span", "pl-cell-rec", recShort));
        btn.dataset.recKey = recShort.toLowerCase();

        btn.appendChild(C.el("span", "pl-cell-prov", sk === "forecast" ? (cell.horizon || "Forecast") : (STATUS_LABELS[sk] || sk)));

        const select = () => {
          allBtns.forEach((b) => {
            b.classList.remove("is-selected");
            b.setAttribute("aria-selected", "false");
            b.setAttribute("tabindex", "-1");
          });
          btn.classList.add("is-selected");
          btn.setAttribute("aria-selected", "true");
          btn.setAttribute("tabindex", "0");
          renderInspector(cell);
        };
        btn.addEventListener("click", select);

        if (plState.selectedDate && cell.date === plState.selectedDate) {
          defaultPick = { btn, cell };
        } else if (!defaultPick && (cell.is_today || cell.horizon === "Day +1")) {
          defaultPick = { btn, cell };
        } else if (defaultPick && !defaultPick.cell.is_today && defaultPick.cell.aqi === null && cell.aqi !== null) {
          defaultPick = { btn, cell };
        } else if (!defaultPick) {
          defaultPick = { btn, cell };
        }

        allBtns.push(btn);
        grid.appendChild(btn);
      });
    });

    if (defaultPick) {
      defaultPick.btn.classList.add("is-selected");
      defaultPick.btn.setAttribute("aria-selected", "true");
      defaultPick.btn.setAttribute("tabindex", "0");
      renderInspector(defaultPick.cell);
    }
    applyRecFilter();
  }

  function applyRecFilter() {
    const f = document.getElementById("pl-rec-filter")?.value || "all";
    document.querySelectorAll("#pl-calendar-grid .pl-day-btn").forEach((btn) => {
      const rk = btn.dataset.recKey || "";
      let show = true;
      if (f === "favorable") show = rk === "go";
      else if (f === "caution_ok") show = rk === "go" || rk === "caut.";
      else if (f === "restricted") show = rk === "limit" || rk === "indoor";
      btn.classList.toggle("is-filtered-out", !show);
    });
  }

  function wireActivityFilterBar() {
    const actSel = document.getElementById("pl-activity");
    const syncPressed = () => {
      const cur = actSel?.value || "general_outdoor";
      document.querySelectorAll("[data-cal-act]").forEach((b) => {
        b.setAttribute("aria-pressed", b.getAttribute("data-cal-act") === cur ? "true" : "false");
      });
    };
    document.querySelectorAll("[data-cal-act]").forEach((b) => {
      b.addEventListener("click", () => {
        const k = b.getAttribute("data-cal-act");
        if (actSel && k) {
          actSel.value = k;
          actSel.dispatchEvent(new Event("change"));
          syncPressed();
        }
      });
    });
    actSel?.addEventListener("change", syncPressed);
    document.getElementById("pl-rec-filter")?.addEventListener("change", applyRecFilter);
    syncPressed();
  }

  function wireGridSpatialNav() {
    const grid = document.getElementById("pl-calendar-grid");
    if (!grid) return;
    grid.addEventListener("keydown", (e) => {
      if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
      const dir = { ArrowLeft: "left", ArrowRight: "right", ArrowUp: "up", ArrowDown: "down" }[e.key];
      if (!dir) return;
      const current = e.composedPath()[0];
      if (!current || !current.classList || !current.classList.contains("pl-day-btn")) return;

      const curRect = current.getBoundingClientRect();
      const curCx = (curRect.left + curRect.right) / 2;
      const curCy = (curRect.top + curRect.bottom) / 2;
      const tol = 2;
      const candidates = Array.from(grid.querySelectorAll(".pl-day-btn")).filter((el) => el !== current && el.checkVisibility());

      const inDir = candidates.filter((el) => {
        const r = el.getBoundingClientRect();
        if (dir === "right") return r.left >= curRect.right - tol;
        if (dir === "left") return r.right <= curRect.left + tol;
        if (dir === "down") return r.top >= curRect.bottom - tol;
        return r.bottom <= curRect.top + tol;
      });
      if (!inDir.length) return; // Let native scrolling proceed

      const scoreList = inDir.map((el) => {
        const r = el.getBoundingClientRect();
        const cx = (r.left + r.right) / 2;
        const cy = (r.top + r.bottom) / 2;
        const horiz = dir === "left" || dir === "right";
        const gap = horiz
          ? (dir === "right" ? Math.max(0, r.left - curRect.right) : Math.max(0, curRect.left - r.right))
          : (dir === "down" ? Math.max(0, r.top - curRect.bottom) : Math.max(0, curRect.top - r.bottom));
        const overlap = horiz
          ? Math.min(curRect.bottom, r.bottom) > Math.max(curRect.top, r.top)
          : Math.min(curRect.right, r.right) > Math.max(curRect.left, r.left);
        const perp = horiz ? Math.abs(cy - curCy) : Math.abs(cx - curCx);
        return { el, overlap, gap, perp, score: gap + 2.5 * perp };
      });

      const aligned = scoreList.filter((x) => x.overlap);
      aligned.sort((a, b) => a.gap - b.gap || a.perp - b.perp);
      scoreList.sort((a, b) => a.score - b.score);
      const best = aligned.length ? aligned[0].el : scoreList[0].el;

      e.preventDefault();
      current.setAttribute("tabindex", "-1");
      best.setAttribute("tabindex", "0");
      best.focus();
      best.scrollIntoView({ block: "nearest", inline: "nearest" });
    });
  }

  function wireChartTabs() {
    const map = [
      ["pl-tab-aqi", "pl-panel-aqi"],
      ["pl-tab-poll", "pl-panel-poll"],
      ["pl-tab-ovp", "pl-panel-ovp"],
    ];
    const activate = (id) => {
      map.forEach(([tid, pid]) => {
        const tab = document.getElementById(tid);
        const panel = document.getElementById(pid);
        const sel = tid === id;
        tab?.setAttribute("aria-selected", sel ? "true" : "false");
        if (panel) {
          if (sel) { panel.removeAttribute("hidden"); panel.setAttribute("tabindex", "0"); }
          else { panel.setAttribute("hidden", "until-found"); panel.removeAttribute("tabindex"); }
        }
      });
    };
    map.forEach(([tid, pid], idx) => {
      document.getElementById(tid)?.addEventListener("click", () => activate(tid));
      document.getElementById(tid)?.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight") { const n = map[(idx + 1) % map.length][0]; activate(n); document.getElementById(n)?.focus(); }
        else if (e.key === "ArrowLeft") { const p = map[(idx - 1 + map.length) % map.length][0]; activate(p); document.getElementById(p)?.focus(); }
      });
      document.getElementById(pid)?.addEventListener("beforematch", () => activate(tid));
    });

    document.querySelectorAll("[data-pl-poll]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.getAttribute("data-pl-poll");
        plState.activePoll = key;
        document.querySelectorAll("[data-pl-poll]").forEach((b) => {
          b.setAttribute("aria-pressed", b.getAttribute("data-pl-poll") === key ? "true" : "false");
        });
        if (plState.lastCal && plState.lastCal.analytics) {
          renderPollutantTrendChart(plState.lastCal.analytics.daily_series || [], key);
        }
      });
    });
  }

  function stepMonth(delta) {
    let y = plState.year || new Date().getFullYear();
    let m = (plState.month || (new Date().getMonth() + 1)) + delta;
    if (m < 1) { m = 12; y -= 1; }
    if (m > 12) { m = 1; y += 1; }
    if (y < 2015 || y > 2030) return;
    plState.year = y;
    plState.month = m;
    plState.selectedDate = null;
    refreshCalendar(true);
  }

  function setGenerateBtnState(stateName, note) {
    const btn = document.getElementById("pl-generate-btn");
    const st = document.getElementById("pl-gen-status");
    if (btn) {
      if (stateName === "loading") {
        btn.disabled = true;
        btn.setAttribute("aria-busy", "true");
        btn.textContent = "Generating Plan…";
      } else if (stateName === "update") {
        btn.disabled = false;
        btn.removeAttribute("aria-busy");
        btn.textContent = "Update My Activity Plan";
      } else if (stateName === "error") {
        btn.disabled = false;
        btn.removeAttribute("aria-busy");
        btn.textContent = "Try Again";
      } else {
        btn.disabled = false;
        btn.removeAttribute("aria-busy");
        btn.textContent = "Generate My Activity Plan";
      }
    }
    if (st && note !== undefined) st.textContent = note;
  }

  let hasGeneratedPlan = false;

  async function refreshCalendar(useSelectedMonth, focusResults) {
    const city = document.getElementById("pl-city").value;
    const mode = document.getElementById("pl-mode").value;
    const prof = document.getElementById("pl-profile").value;
    const act = document.getElementById("pl-activity").value;
    const durRaw = Number(document.getElementById("pl-duration").value || 30);
    if (!Number.isFinite(durRaw) || durRaw < 5 || durRaw > 720) {
      setGenerateBtnState("error", "Duration must be between 5 and 720 minutes (preferences preserved).");
      return false;
    }
    const dur = Math.round(durRaw);

    const params = new URLSearchParams({ city, mode, health_profile: prof, activity: act, duration: dur });
    if (useSelectedMonth && plState.year && plState.month) {
      params.set("year", plState.year);
      params.set("month", plState.month);
    }

    const reqId = ++plState.reqSeq;
    if (plState.abort) plState.abort.abort();
    plState.abort = new AbortController();

    setStatus(`Loading calendar & analytics for ${city}…`, false, false);
    if (focusResults) setGenerateBtnState("loading", `Building personalized plan for ${city}…`);
    try {
      const resp = await fetch(`/api/calendar?${params.toString()}`, { signal: plState.abort.signal });
      if (!resp.ok) {
        let msg = `HTTP ${resp.status}`;
        try { const ej = await resp.json(); if (ej.error) msg = ej.error; } catch (_) {}
        if (reqId !== plState.reqSeq) return false;
        setStatus(`Unable to load calendar: ${msg}. Zero fallback values displayed.`, true, true);
        if (focusResults) setGenerateBtnState("error", `Plan generation failed (${msg}). Preferences preserved.`);
        return false;
      }
      const cal = await resp.json();
      if (reqId !== plState.reqSeq) return false;
      setStatus("", false, false);
      renderCalendar(cal);
      if (focusResults) {
        hasGeneratedPlan = true;
        setGenerateBtnState("update", `Plan generated for ${city} (${cal.month_label || ""}). Change preferences anytime to update.`);
        document.dispatchEvent(new CustomEvent("airseva:planner-submitted", { detail: { city, mode, health_profile: prof, activity: act, duration: dur } }));
        const anchor = document.getElementById("pl-results-anchor");
        if (anchor) {
          anchor.scrollIntoView({ behavior: "smooth", block: "start" });
          anchor.focus({ preventScroll: true });
        }
      }
      return true;
    } catch (err) {
      if (err && err.name === "AbortError") return false;
      if (reqId !== plState.reqSeq) return false;
      setStatus(`Network error loading calendar: ${err.message}.`, true, true);
      if (focusResults) setGenerateBtnState("error", "Network error while generating plan — preferences preserved.");
      return false;
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    const locations = C.parseLocations();
    if (!locations) return;

    const stateSel = document.getElementById("pl-state");
    const citySel = document.getElementById("pl-city");
    const modeSel = document.getElementById("pl-mode");
    const qMode = new URLSearchParams(window.location.search).get("mode");
    if (modeSel && (qMode === "replay" || qMode === "live")) {
      modeSel.value = qMode;
    }
    const markDirty = () => {
      if (hasGeneratedPlan) setGenerateBtnState("update", "Preferences changed — click Update My Activity Plan to apply.");
    };

    const syncLocHeading = () => {
      const h = document.getElementById("pl-loc-heading");
      if (h && citySel) h.textContent = C.formatLocationHeading(locations, citySel.value);
    };

    C.wireSearchableStateCity(locations, stateSel, citySel, "Delhi", () => {
      plState.selectedDate = null;
      syncLocHeading();
      markDirty();
    }, {
      ariaLabel: "Search and select city",
      placeholder: "Search city…",
    });
    syncLocHeading();

    document.getElementById("pl-prev-month")?.addEventListener("click", () => stepMonth(-1));
    document.getElementById("pl-next-month")?.addEventListener("click", () => stepMonth(1));
    document.getElementById("pl-today-btn")?.addEventListener("click", () => {
      const now = new Date();
      plState.year = now.getFullYear();
      plState.month = now.getMonth() + 1;
      plState.selectedDate = null;
      refreshCalendar(true, false);
    });
    document.getElementById("pl-month-num")?.addEventListener("change", (e) => {
      plState.month = parseInt(e.target.value, 10);
      plState.selectedDate = null;
      refreshCalendar(true, false);
    });
    document.getElementById("pl-year-num")?.addEventListener("change", (e) => {
      plState.year = parseInt(e.target.value, 10);
      plState.selectedDate = null;
      refreshCalendar(true, false);
    });
    document.getElementById("pl-retry-btn")?.addEventListener("click", () => refreshCalendar(true, false));

    // Defer calendar reload on preference edits so clicking multiple checkboxes emits ZERO wasted requests!
    ["pl-mode", "pl-activity", "pl-duration", "pl-intensity"].forEach((id) => {
      document.getElementById(id)?.addEventListener("change", markDirty);
    });
    document.getElementById("pl-multi-profiles")?.addEventListener("airseva:profiles-dirty", markDirty);
    document.getElementById("pl-generate-btn")?.addEventListener("click", () => {
      if (citySel && citySel._asCombo) {
        const res = citySel._asCombo.submitQuery();
        if (!res || !res.ok) return;
        syncLocHeading();
      }
      refreshCalendar(Boolean(plState.year && plState.month), true);
    });

    wireChartTabs();
    wireGridSpatialNav();
    wireActivityFilterBar();
    refreshCalendar(false, false);
  });
})();
