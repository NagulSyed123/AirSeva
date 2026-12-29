/**
 * AirSeva Phase 4 — Interactive City Comparison & Pollution Analytics Controller (/analytics).
 * Compares up to 4 supported cities under consistent forecast windows, units, and common periods.
 * Pure CSP-safe SVG charts, interactive legend toggles, RFC 4180 CSV export, zero innerHTML/inline styles.
 */
(function () {
  "use strict";

  const C = window.AirSevaCommon;
  if (!C) return;

  const DEFAULT_CITIES = ["Delhi", "Mumbai", "Bengaluru", "Patna"];
  const CAT_ORDER = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"];
  const CAT_CLS = {
    Good: "an-cat-good", Satisfactory: "an-cat-sat", Moderate: "an-cat-mod",
    Poor: "an-cat-poor", "Very Poor": "an-cat-vpoor", Severe: "an-cat-sev",
  };

  const state = {
    locations: null,
    selectedCities: [...DEFAULT_CITIES],
    appliedCities: [],
    hiddenCities: new Set(),
    days: 30,
    activePoll: "PM2.5",
    lastData: null,
    reqSeq: 0,
    abort: null,
  };

  function fmtUnit(p) { return p === "CO" ? "mg/m³" : "µg/m³"; }
  function fmtPoll(p) { return p === "NO2" ? "NO₂" : p === "SO2" ? "SO₂" : p === "O3" ? "O₃" : p; }

  function setStatus(msg, isError, showRetry) {
    const bar = document.getElementById("an-status-bar");
    const txt = document.getElementById("an-status-text");
    const retry = document.getElementById("an-retry-btn");
    if (!bar || !txt) return;
    if (!msg) { bar.setAttribute("hidden", ""); return; }
    bar.removeAttribute("hidden");
    bar.className = isError ? "an-status-bar is-error" : "an-status-bar";
    txt.textContent = msg;
    if (retry) { if (showRetry) retry.removeAttribute("hidden"); else retry.setAttribute("hidden", ""); }
  }

  function populateSearchList() {
    const reg = (state.locations && state.locations.registry) || {};
    const stFilter = document.getElementById("an-state-filter")?.value || "";
    const dl = document.getElementById("an-city-datalist");
    if (!dl) return;
    C.clear(dl);
    Object.values(reg)
      .filter((r) => !stFilter || r.state === stFilter)
      .sort((a, b) => a.city.localeCompare(b.city))
      .forEach((r) => {
        const opt = C.el("option");
        opt.value = r.city;
        opt.label = `${r.state} → ${r.city}`;
        dl.appendChild(opt);
      });
  }

  function syncPendingNote() {
    const note = document.getElementById("an-pending-note");
    if (!note) return;
    if (!state.selectedCities.length) {
      note.textContent = "0 cities selected — pick a supported city and click Add City.";
      return;
    }
    const selKey = state.selectedCities.join(",");
    const appKey = state.appliedCities.join(",");
    const selLabels = state.selectedCities.map((c) => C.formatLocationHeading(state.locations, c));
    if (selKey !== appKey && appKey) {
      note.textContent = `Pending selection (${state.selectedCities.length}/4): ${selLabels.join(", ")} — click "Search & Compare Cities" to update results.`;
    } else if (state.selectedCities.length === 1) {
      note.textContent = `1 city selected (${selLabels[0]}). Single-city summary will be shown — add more cities to compare.`;
    } else {
      note.textContent = `Selected (${state.selectedCities.length}/4): ${selLabels.join(", ")}.`;
    }
  }

  function renderSuggestions(query) {
    const ul = document.getElementById("an-city-suggestions");
    const inp = document.getElementById("an-city-search");
    if (!ul || !inp) return;
    const reg = (state.locations && state.locations.registry) || {};
    const stFilter = document.getElementById("an-state-filter")?.value || "";
    const q = String(query || "").trim().toLowerCase();
    const matches = Object.values(reg)
      .filter((r) => (!stFilter || r.state === stFilter) && (!q || r.city.toLowerCase().includes(q) || r.state.toLowerCase().includes(q)))
      .sort((a, b) => a.city.localeCompare(b.city))
      .slice(0, 12);
    C.clear(ul);
    if (!matches.length) {
      ul.hidden = true;
      inp.setAttribute("aria-expanded", "false");
      return;
    }
    matches.forEach((r) => {
      const li = C.el("li");
      li.setAttribute("role", "option");
      const btn = C.el("button", "an-sug-btn", `${r.state} → ${r.city}`);
      btn.type = "button";
      btn.addEventListener("click", () => {
        inp.value = r.city;
        ul.hidden = true;
        inp.setAttribute("aria-expanded", "false");
        addCityFromInput();
      });
      li.appendChild(btn);
      ul.appendChild(li);
    });
    ul.hidden = false;
    inp.setAttribute("aria-expanded", "true");
  }

  function renderSelectedChips() {
    const bar = document.getElementById("an-selected-chips");
    if (!bar) return;
    C.clear(bar);
    const reg = (state.locations && state.locations.registry) || {};
    state.selectedCities.forEach((city, idx) => {
      const chip = C.el("span", "an-city-chip");
      const sw = C.el("span", `an-swatch slot-${idx % 4}`);
      sw.setAttribute("aria-hidden", "true");
      chip.appendChild(sw);
      const st = reg[city] ? reg[city].state : "";
      chip.appendChild(document.createTextNode(st ? `${st} → ${city}` : city));
      const rm = C.el("button", "an-chip-rm", "×");
      rm.type = "button";
      rm.setAttribute("aria-label", `Remove ${city}`);
      rm.addEventListener("click", () => {
        state.selectedCities = state.selectedCities.filter((c) => c !== city);
        state.hiddenCities.delete(city);
        setStatus("", false, false);
        renderSelectedChips();
      });
      chip.appendChild(rm);
      bar.appendChild(chip);
    });
    syncPendingNote();
  }

  function renderLegend(cities) {
    const wrap = document.getElementById("an-legend-btns");
    if (!wrap) return;
    C.clear(wrap);
    cities.forEach((c, idx) => {
      const btn = C.el("button", "an-leg-btn");
      btn.type = "button";
      const visible = !state.hiddenCities.has(c.city);
      btn.setAttribute("aria-pressed", visible ? "true" : "false");
      const sw = C.el("span", `an-swatch slot-${idx % 4}`);
      sw.setAttribute("aria-hidden", "true");
      btn.appendChild(sw);
      btn.appendChild(document.createTextNode(c.city));
      btn.addEventListener("click", () => {
        if (state.hiddenCities.has(c.city)) state.hiddenCities.delete(c.city);
        else if (cities.length - state.hiddenCities.size > 1) state.hiddenCities.add(c.city);
        renderLegend(cities);
        if (state.lastData) renderAllCharts(state.lastData);
      });
      wrap.appendChild(btn);
    });
  }

  function visibleCities(data) {
    return (data.cities || []).map((c, idx) => ({ ...c, slot: idx % 4 })).filter((c) => !state.hiddenCities.has(c.city));
  }

  function renderInsights(data) {
    const ins = data.insights || {};
    if (ins.lowest_observed) {
      document.getElementById("ins-low-val").textContent = `${ins.lowest_observed.city} · ${ins.lowest_observed.aqi}`;
      document.getElementById("ins-low-sub").textContent = `${ins.lowest_observed.category || ""} (lowest available, not guaranteed safe)`;
    } else {
      document.getElementById("ins-low-val").textContent = "—";
      document.getElementById("ins-low-sub").textContent = "No comparable readings";
    }
    if (ins.highest_observed) {
      document.getElementById("ins-high-val").textContent = `${ins.highest_observed.city} · ${ins.highest_observed.aqi}`;
      document.getElementById("ins-high-sub").textContent = `${ins.highest_observed.category || ""}`;
    } else {
      document.getElementById("ins-high-val").textContent = "—";
      document.getElementById("ins-high-sub").textContent = "No comparable readings";
    }
    if (ins.biggest_improvement) {
      document.getElementById("ins-shift-val").textContent = `${ins.biggest_improvement.city} ${ins.biggest_improvement.delta}`;
      document.getElementById("ins-shift-sub").textContent = ins.biggest_deterioration
        ? `Worsening: ${ins.biggest_deterioration.city} +${ins.biggest_deterioration.delta}`
        : "Expected AQI improvement";
    } else if (ins.biggest_deterioration) {
      document.getElementById("ins-shift-val").textContent = `${ins.biggest_deterioration.city} +${ins.biggest_deterioration.delta}`;
      document.getElementById("ins-shift-sub").textContent = "Expected AQI deterioration";
    } else {
      document.getElementById("ins-shift-val").textContent = "—";
      document.getElementById("ins-shift-sub").textContent = "Delta unavailable";
    }
    if (ins.dominant_contributor) {
      document.getElementById("ins-dom-val").textContent = `${fmtPoll(ins.dominant_contributor.pollutant)} (${ins.dominant_contributor.city_count}/${ins.dominant_contributor.total})`;
    } else {
      document.getElementById("ins-dom-val").textContent = "—";
    }
    document.getElementById("ins-dom-sub").textContent = ins.lowest_historical_avg
      ? `Lowest hist avg: ${ins.lowest_historical_avg.city} (${ins.lowest_historical_avg.avg_aqi})`
      : "No overlapping archive average";

    document.getElementById("an-window-badge").textContent = data.window_label || data.service_window;
    document.getElementById("an-hist-badge").textContent = data.period_start
      ? `Archive ${data.period_start} → ${data.period_end} (${data.effective_days}d)`
      : "No common archive";
    document.getElementById("an-period-meta").textContent =
      `Window: ${data.service_window} • Sources: ${(data.source_types_present || []).join(", ") || "none"}${data.comparable_sources_uniform ? "" : " (mixed sources)"}`;
  }

  function renderGroupedChart(cities, lowestCity) {
    const wrap = document.getElementById("an-chart-grouped");
    const read = document.getElementById("an-read-grouped");
    C.clear(wrap);
    if (!cities.length) return;
    const vals = cities.flatMap((c) => [c.observed_aqi, c.predicted_aqi]).filter((v) => v !== null && v !== undefined && isFinite(v));
    if (!vals.length) { wrap.appendChild(C.el("p", "muted-note", "No available AQI readings for selected cities.")); return; }

    const maxY = Math.max(200, Math.ceil(Math.max(...vals) / 50) * 50);
    const W = 540, H = 225, ml = 40, mr = 16, mt = 24, mb = 38;
    const iw = W - ml - mr, ih = H - mt - mb;
    const sy = (v) => mt + ih - (Math.max(0, Math.min(maxY, Number(v))) / maxY) * ih;
    const slot = iw / cities.length;
    const svg = C.svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "dash-svg", role: "img", "aria-label": "Observed vs predicted AQI grouped bar chart" });

    [0, Math.round(maxY / 2), maxY].forEach((t) => {
      svg.appendChild(C.svgEl("line", { x1: ml, y1: sy(t), x2: W - mr, y2: sy(t), class: "chart-grid-line" }));
      svg.appendChild(C.svgEl("text", { x: ml - 6, y: sy(t) + 3, "text-anchor": "end", class: "chart-tick" }, t));
    });
    if (maxY >= 300) svg.appendChild(C.svgEl("line", { x1: ml, y1: sy(300), x2: W - mr, y2: sy(300), class: "chart-ref-line" }));

    cities.forEach((c, i) => {
      const gx = ml + i * slot;
      const bw = Math.min(34, slot * 0.3);
      const cx = gx + slot / 2;
      if (c.observed_aqi !== null) {
        const b1 = C.svgEl("rect", { x: cx - bw - 2, y: sy(c.observed_aqi), width: bw, height: mt + ih - sy(c.observed_aqi), rx: 4, class: `an-fill-${c.slot}`, tabindex: "0" });
        const show = () => { if (read) read.textContent = `${c.city} Current (${c.observation_type}): ${c.observed_aqi} AQI (${c.observed_category || ""})`; };
        b1.addEventListener("mouseenter", show); b1.addEventListener("focus", show);
        svg.appendChild(b1);
        svg.appendChild(C.svgEl("text", { x: cx - bw / 2 - 2, y: sy(c.observed_aqi) - 5, "text-anchor": "middle", class: "chart-tick" }, Math.round(c.observed_aqi)));
      }
      if (c.predicted_aqi !== null) {
        const b2 = C.svgEl("rect", { x: cx + 2, y: sy(c.predicted_aqi), width: bw, height: mt + ih - sy(c.predicted_aqi), rx: 4, class: "an-bar-pred", tabindex: "0" });
        const show = () => { if (read) read.textContent = `${c.city} Predicted (${c.target_date}): ${c.predicted_aqi} AQI (${c.predicted_category || ""})`; };
        b2.addEventListener("mouseenter", show); b2.addEventListener("focus", show);
        svg.appendChild(b2);
        svg.appendChild(C.svgEl("text", { x: cx + bw / 2 + 2, y: sy(c.predicted_aqi) - 5, "text-anchor": "middle", class: "chart-tick" }, Math.round(c.predicted_aqi)));
      }
      const lbl = c.city === lowestCity ? `${c.city} ★` : c.city;
      svg.appendChild(C.svgEl("text", { x: cx, y: H - 14, "text-anchor": "middle", class: "chart-tick" }, lbl));
    });
    wrap.appendChild(svg);
  }

  function renderUncertaintyChart(cities) {
    const wrap = document.getElementById("an-chart-uncertainty");
    const read = document.getElementById("an-read-uncertainty");
    C.clear(wrap);
    const valid = cities.filter((c) => c.predicted_aqi !== null);
    if (!valid.length) { wrap.appendChild(C.el("p", "muted-note", "No forecast uncertainty intervals available.")); return; }

    const maxY = Math.max(200, Math.ceil(Math.max(...valid.map((c) => Number(c.ci_high ?? c.predicted_aqi))) / 50) * 50);
    const W = 540, H = 225, ml = 40, mr = 16, mt = 24, mb = 38;
    const iw = W - ml - mr, ih = H - mt - mb;
    const sy = (v) => mt + ih - (Math.max(0, Math.min(maxY, Number(v))) / maxY) * ih;
    const slot = iw / valid.length;
    const svg = C.svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "dash-svg", role: "img", "aria-label": "Forecast 80% uncertainty whisker chart" });

    [0, Math.round(maxY / 2), maxY].forEach((t) => {
      svg.appendChild(C.svgEl("line", { x1: ml, y1: sy(t), x2: W - mr, y2: sy(t), class: "chart-grid-line" }));
      svg.appendChild(C.svgEl("text", { x: ml - 6, y: sy(t) + 3, "text-anchor": "end", class: "chart-tick" }, t));
    });
    if (maxY >= 300) svg.appendChild(C.svgEl("line", { x1: ml, y1: sy(300), x2: W - mr, y2: sy(300), class: "chart-ref-line" }));

    valid.forEach((c, i) => {
      const cx = ml + i * slot + slot / 2;
      const lo = c.ci_low ?? c.predicted_aqi;
      const hi = c.ci_high ?? c.predicted_aqi;
      svg.appendChild(C.svgEl("line", { x1: cx, y1: sy(lo), x2: cx, y2: sy(hi), class: `an-whisker-${c.slot}` }));
      svg.appendChild(C.svgEl("line", { x1: cx - 10, y1: sy(lo), x2: cx + 10, y2: sy(lo), class: `an-whisker-${c.slot}` }));
      svg.appendChild(C.svgEl("line", { x1: cx - 10, y1: sy(hi), x2: cx + 10, y2: sy(hi), class: `an-whisker-${c.slot}` }));
      const dot = C.svgEl("circle", { cx, cy: sy(c.predicted_aqi), r: 6.2, class: `an-dot-${c.slot}`, tabindex: "0" });
      const show = () => { if (read) read.textContent = `${c.city} (${c.target_date}): Point ${c.predicted_aqi} • 80% Band [${lo}–${hi}] • Width ${(hi - lo).toFixed(1)} AQI`; };
      dot.addEventListener("mouseenter", show); dot.addEventListener("focus", show);
      svg.appendChild(dot);
      svg.appendChild(C.svgEl("text", { x: cx, y: Math.max(13, sy(hi) - 8), "text-anchor": "middle", class: "chart-tick" }, `${Math.round(lo)}–${Math.round(hi)}`));
      svg.appendChild(C.svgEl("text", { x: cx, y: H - 14, "text-anchor": "middle", class: "chart-tick" }, c.city));
    });
    wrap.appendChild(svg);
  }

  function renderTrendChart(cities, commonDates) {
    const wrap = document.getElementById("an-chart-trend");
    const read = document.getElementById("an-read-trend");
    C.clear(wrap);
    if (!commonDates || !commonDates.length) {
      wrap.appendChild(C.el("p", "muted-note", "No overlapping historical CPCB archive records exist across the selected cities."));
      return;
    }
    const allVals = cities.flatMap((c) => (c.hist_series || []).map((x) => x.aqi)).filter((v) => v !== null && isFinite(v));
    if (!allVals.length) { wrap.appendChild(C.el("p", "muted-note", "No historical values in visible selection.")); return; }

    const maxY = Math.max(200, Math.ceil(Math.max(...allVals) / 50) * 50);
    const W = 980, H = 235, ml = 42, mr = 20, mt = 16, mb = 32;
    const iw = W - ml - mr, ih = H - mt - mb;
    const idxMap = new Map(commonDates.map((d, i) => [d, i]));
    const sx = (i) => ml + (i / Math.max(1, commonDates.length - 1)) * iw;
    const sy = (v) => mt + ih - (Math.max(0, Math.min(maxY, Number(v))) / maxY) * ih;
    const svg = C.svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "dash-svg", role: "img", "aria-label": "Multi-city historical AQI trend comparison" });

    [0, Math.round(maxY / 2), maxY].forEach((t) => {
      svg.appendChild(C.svgEl("line", { x1: ml, y1: sy(t), x2: W - mr, y2: sy(t), class: "chart-grid-line" }));
      svg.appendChild(C.svgEl("text", { x: ml - 6, y: sy(t) + 3, "text-anchor": "end", class: "chart-tick" }, t));
    });
    if (maxY >= 300) svg.appendChild(C.svgEl("line", { x1: ml, y1: sy(300), x2: W - mr, y2: sy(300), class: "chart-ref-line" }));

    cities.forEach((c) => {
      const pts = (c.hist_series || []).filter((p) => idxMap.has(p.date));
      if (pts.length >= 2) {
        const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(idxMap.get(p.date)).toFixed(1)},${sy(p.aqi).toFixed(1)}`).join(" ");
        svg.appendChild(C.svgEl("path", { d, class: `an-line-${c.slot}`, fill: "none" }));
      }
      if (commonDates.length <= 45) {
        pts.forEach((p) => {
          const dot = C.svgEl("circle", { cx: sx(idxMap.get(p.date)), cy: sy(p.aqi), r: 3.1, class: `an-dot-${c.slot}`, tabindex: "0" });
          const show = () => { if (read) read.textContent = `${c.city} on ${p.date}: ${p.aqi} AQI (CPCB archive)`; };
          dot.addEventListener("mouseenter", show); dot.addEventListener("focus", show);
          svg.appendChild(dot);
        });
      }
    });

    const stepIdx = [0, Math.floor(commonDates.length / 2), commonDates.length - 1];
    Array.from(new Set(stepIdx)).forEach((idx) => {
      const anchor = idx === 0 ? "start" : idx === commonDates.length - 1 ? "end" : "middle";
      svg.appendChild(C.svgEl("text", { x: sx(idx), y: H - 10, "text-anchor": anchor, class: "chart-tick" }, commonDates[idx]));
    });
    wrap.appendChild(svg);
  }

  function renderPollutantChart(cities, poll) {
    const wrap = document.getElementById("an-chart-pollutant");
    const read = document.getElementById("an-read-pollutant");
    const badge = document.getElementById("an-poll-unit-badge");
    if (badge) badge.textContent = fmtUnit(poll);
    C.clear(wrap);

    const vals = cities.flatMap((c) => [
      (c.current_pollutants || {})[poll],
      (c.hist_pollutant_avg || {})[poll],
    ]).filter((v) => v !== null && v !== undefined && isFinite(Number(v)));
    if (!vals.length) {
      wrap.appendChild(C.el("p", "muted-note", `No ${fmtPoll(poll)} measurements recorded for selected cities.`));
      return;
    }

    const maxY = Math.max(poll === "CO" ? 1 : 20, Math.ceil(Math.max(...vals) * 1.15));
    const W = 540, H = 215, ml = 46, mr = 16, mt = 20, mb = 36;
    const iw = W - ml - mr, ih = H - mt - mb;
    const sy = (v) => mt + ih - (Math.max(0, Math.min(maxY, Number(v))) / maxY) * ih;
    const slot = iw / cities.length;
    const svg = C.svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "dash-svg", role: "img", "aria-label": `${fmtPoll(poll)} concentration comparison (${fmtUnit(poll)})` });

    [0, maxY / 2, maxY].forEach((t) => {
      svg.appendChild(C.svgEl("line", { x1: ml, y1: sy(t), x2: W - mr, y2: sy(t), class: "chart-grid-line" }));
      svg.appendChild(C.svgEl("text", { x: ml - 6, y: sy(t) + 3, "text-anchor": "end", class: "chart-tick" }, poll === "CO" ? t.toFixed(1) : Math.round(t)));
    });

    cities.forEach((c, i) => {
      const cx = ml + i * slot + slot / 2;
      const bw = Math.min(30, slot * 0.28);
      const cur = (c.current_pollutants || {})[poll];
      const hist = (c.hist_pollutant_avg || {})[poll];
      if (cur !== null && cur !== undefined) {
        const b1 = C.svgEl("rect", { x: cx - bw - 2, y: sy(cur), width: bw, height: mt + ih - sy(cur), rx: 3, class: `an-fill-${c.slot}`, tabindex: "0" });
        const show = () => { if (read) read.textContent = `${c.city} Current ${fmtPoll(poll)}: ${cur} ${fmtUnit(poll)}`; };
        b1.addEventListener("mouseenter", show); b1.addEventListener("focus", show);
        svg.appendChild(b1);
      }
      if (hist !== null && hist !== undefined) {
        const b2 = C.svgEl("rect", { x: cx + 2, y: sy(hist), width: bw, height: mt + ih - sy(hist), rx: 3, class: "bar-muted", tabindex: "0" });
        const show = () => { if (read) read.textContent = `${c.city} Archive Avg ${fmtPoll(poll)}: ${hist} ${fmtUnit(poll)}`; };
        b2.addEventListener("mouseenter", show); b2.addEventListener("focus", show);
        svg.appendChild(b2);
      }
      svg.appendChild(C.svgEl("text", { x: cx, y: H - 12, "text-anchor": "middle", class: "chart-tick" }, c.city));
    });
    wrap.appendChild(svg);
    if (read) read.textContent = `${fmtPoll(poll)} in ${fmtUnit(poll)} — city colour = current reading, slate = common-period archive avg.`;
  }

  function renderCategoriesChart(cities) {
    const wrap = document.getElementById("an-chart-categories");
    const read = document.getElementById("an-read-categories");
    C.clear(wrap);
    if (!cities.length) return;

    const W = 540, rowH = 38, mt = 14, mb = 28, ml = 96, mr = 16;
    const H = mt + mb + cities.length * rowH;
    const iw = W - ml - mr;
    const svg = C.svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "dash-svg", role: "img", "aria-label": "Historical AQI category percentage distribution" });

    cities.forEach((c, i) => {
      const y = mt + i * rowH + 8;
      svg.appendChild(C.svgEl("text", { x: ml - 8, y: y + 15, "text-anchor": "end", class: "chart-tick" }, c.city));
      const counts = c.hist_category_counts || {};
      const total = Object.values(counts).reduce((a, b) => a + b, 0);
      if (!total) {
        svg.appendChild(C.svgEl("rect", { x: ml, y, width: iw, height: 22, rx: 5, class: "rb-track" }));
        svg.appendChild(C.svgEl("text", { x: ml + iw / 2, y: y + 15, "text-anchor": "middle", class: "chart-tick" }, "No archive days"));
        return;
      }
      let curX = ml;
      CAT_ORDER.forEach((cat) => {
        const n = counts[cat] || 0;
        if (!n) return;
        const w = (n / total) * iw;
        const pct = ((n / total) * 100).toFixed(1);
        const rect = C.svgEl("rect", { x: curX.toFixed(1), y, width: Math.max(1, w).toFixed(1), height: 22, class: CAT_CLS[cat], tabindex: "0" });
        const show = () => { if (read) read.textContent = `${c.city} — ${cat}: ${n}/${total} archive days (${pct}%)`; };
        rect.addEventListener("mouseenter", show); rect.addEventListener("focus", show);
        svg.appendChild(rect);
        curX += w;
      });
    });

    [0, 50, 100].forEach((p) => {
      const x = ml + (p / 100) * iw;
      svg.appendChild(C.svgEl("text", { x, y: H - 8, "text-anchor": p === 0 ? "start" : p === 100 ? "end" : "middle", class: "chart-tick" }, `${p}%`));
    });
    wrap.appendChild(svg);
  }

  function renderTable(data) {
    const tbody = document.getElementById("an-table-body");
    if (!tbody) return;
    C.clear(tbody);
    (data.cities || []).forEach((c) => {
      const isLowest = data.lowest_observed_city && c.city === data.lowest_observed_city;
      const tr = C.el("tr", isLowest ? "is-lowest" : "");
      const th = C.el("th");
      th.appendChild(document.createTextNode(c.state ? `${c.state} → ${c.city}` : `${c.city}`));
      if (isLowest) th.appendChild(C.el("span", "lowest-pill", "Lowest"));
      tr.appendChild(th);

      const srcTd = C.el("td");
      srcTd.appendChild(C.el("div", "", c.observation_type || "unavailable"));
      srcTd.appendChild(C.el("small", "muted-note", (c.freshness_ts || "—").slice(0, 16).replace("T", " ")));
      tr.appendChild(srcTd);

      tr.appendChild(C.el("td", "", c.observed_aqi !== null ? `${c.observed_aqi} (${c.observed_category || ""})` : "Unavailable"));
      tr.appendChild(C.el("td", "", c.predicted_aqi !== null ? `${c.predicted_aqi} (${c.predicted_category || ""})` : "Unavailable"));
      const dSign = c.delta_aqi !== null && c.delta_aqi > 0 ? "+" : "";
      tr.appendChild(C.el("td", "", c.delta_aqi !== null ? `${dSign}${c.delta_aqi}` : "—"));
      tr.appendChild(C.el("td", "", c.ci_low !== null ? `${c.ci_low}–${c.ci_high}` : "—"));
      tr.appendChild(C.el("td", "", c.observed_dominant_pollutant ? fmtPoll(c.observed_dominant_pollutant) : "—"));
      tr.appendChild(C.el("td", "", c.hist_avg_aqi !== null ? `${c.hist_avg_aqi} (${c.hist_days}d)` : "—"));
      const me = c.matched_eval || {};
      tr.appendChild(C.el("td", "", me.count ? `${me.mae} (N=${me.count}${me.contains_backtest ? "*" : ""})` : "0 matched"));
      const adv = c.advisory || {};
      const friendlyByTone = {
        green: "You can go outside — normal precautions recommended.",
        yellow: "You can go outside, but be careful.",
        orange: "Limit outdoor activities.",
        red: "Prefer staying indoors.",
        grey: "Insufficient information to recommend.",
      };
      const advTone = adv.color_key || "grey";
      const advTd = C.el("td");
      advTd.appendChild(C.el("span", `rec-badge rec-${advTone}`, adv.friendly_label || friendlyByTone[advTone] || adv.recommendation || "Insufficient information to recommend."));
      tr.appendChild(advTd);
      tbody.appendChild(tr);
    });
  }

  function renderAllCharts(data) {
    const vis = visibleCities(data);
    renderGroupedChart(vis, data.lowest_observed_city);
    renderUncertaintyChart(vis);
    renderTrendChart(vis, data.common_dates || []);
    renderPollutantChart(vis, state.activePoll);
    renderCategoriesChart(vis);
  }

  function csvCell(v) {
    if (v === null || v === undefined) return "";
    const s = String(v);
    return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  }

  function exportCsv() {
    if (!state.lastData || !(state.lastData.cities || []).length) {
      setStatus("Load comparison data before exporting CSV.", true, false);
      return;
    }
    const d = state.lastData;
    const header = [
      "city", "state", "mode", "service_window", "observation_type", "data_source", "freshness_ts",
      "observed_aqi", "observed_category", "observed_dominant_pollutant",
      "target_date", "issued_at_ist", "predicted_aqi", "predicted_category", "delta_aqi",
      "ci_low_80", "ci_high_80", "high_risk_prob_pct", "model_version",
      "period_start", "period_end", "hist_avg_aqi", "hist_days",
      "matched_n", "matched_mae", "matched_rmse", "matched_is_backtest",
      "pm25", "pm10", "no2", "o3", "so2", "co", "advisory_verdict",
    ];
    const lines = [header.join(",")];
    d.cities.forEach((c) => {
      const cp = c.current_pollutants || {};
      const me = c.matched_eval || {};
      const row = [
        c.city, c.state, d.mode, d.service_window, c.observation_type, c.data_source, c.freshness_ts,
        c.observed_aqi, c.observed_category, c.observed_dominant_pollutant,
        c.target_date, c.issued_at_ist, c.predicted_aqi, c.predicted_category, c.delta_aqi,
        c.ci_low, c.ci_high, c.high_risk_prob_pct, c.model_version,
        d.period_start, d.period_end, c.hist_avg_aqi, c.hist_days,
        me.count, me.mae, me.rmse, me.contains_backtest,
        cp["PM2.5"], cp.PM10, cp.NO2, cp.O3, cp.SO2, cp.CO, (c.advisory || {}).recommendation,
      ];
      lines.push(row.map(csvCell).join(","));
    });
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `airseva_city_comparison_${d.mode}_${d.service_window}.csv`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function updateRangeButtons(supported, effective) {
    document.querySelectorAll("[data-an-days]").forEach((btn) => {
      const d = parseInt(btn.getAttribute("data-an-days"), 10);
      const ok = !supported || !supported.length || supported.includes(d);
      btn.disabled = !ok;
      btn.setAttribute("aria-pressed", d === effective ? "true" : "false");
    });
  }

  async function fetchComparison() {
    if (!state.selectedCities.length) {
      setStatus("Select at least 1 supported city before clicking Search & Compare Cities.", true, false);
      return;
    }
    const mode = document.getElementById("an-mode").value;
    const win = document.getElementById("an-window").value;
    const prof = document.getElementById("an-profile").value;
    const requestedCities = [...state.selectedCities];
    const params = new URLSearchParams({
      cities: requestedCities.join(","),
      mode,
      window: win,
      days: String(state.days),
      health_profile: prof,
    });
    const reqId = ++state.reqSeq;
    if (state.abort) state.abort.abort();
    state.abort = new AbortController();

    setStatus(`Loading ${requestedCities.length} ${requestedCities.length === 1 ? "city summary" : "cities"} (${mode}, ${win} window)…`, false, false);
    try {
      const resp = await fetch(`/api/analytics/compare?${params.toString()}`, { signal: state.abort.signal });
      if (!resp.ok) {
        let msg = `HTTP ${resp.status}`;
        try { const ej = await resp.json(); if (ej.error) msg = ej.error; } catch (_) {}
        if (reqId !== state.reqSeq) return;
        setStatus(`Unable to compare cities: ${msg}.`, true, true);
        return;
      }
      const data = await resp.json();
      if (reqId !== state.reqSeq) return;
      state.lastData = data;
      state.appliedCities = (data.cities || []).map((c) => c.city);
      state.days = data.effective_days || state.days;
      updateRangeButtons(data.supported_ranges, data.effective_days);
      const appBanner = document.getElementById("an-applied-banner");
      if (appBanner) {
        const modeTxt = mode === "replay" ? "Historical Replay" : "Live Operational";
        const appLabels = state.appliedCities.map((c) => C.formatLocationHeading(state.locations, c));
        appBanner.textContent = state.appliedCities.length === 1
          ? `Showing single-city summary for: ${appLabels[0]} (${modeTxt}, ${win} window) — add another city to compare.`
          : `Showing applied results for: ${appLabels.join(", ")} (${modeTxt}, ${win} window).`;
      }
      syncPendingNote();
      setStatus(data.comparable_sources_uniform ? "" : `Note: selected cities include mixed source types (${(data.source_types_present || []).join(", ")}). Interpret lowest/highest comparisons carefully.`, !data.comparable_sources_uniform, false);
      renderInsights(data);
      renderLegend(data.cities || []);
      renderAllCharts(data);
      renderTable(data);
    } catch (err) {
      if (err && err.name === "AbortError") return;
      if (reqId !== state.reqSeq) return;
      setStatus(`Network error: ${err.message}.`, true, true);
    }
  }

  function addCityFromInput() {
    const inp = document.getElementById("an-city-search");
    const ul = document.getElementById("an-city-suggestions");
    const q = (inp && inp.value || "").trim().toLowerCase();
    const reg = (state.locations && state.locations.registry) || {};
    if (!q) {
      setStatus("Type or select a supported city name first.", true, false);
      return;
    }
    const exact = Object.keys(reg).find((c) => c.toLowerCase() === q);
    const partial = Object.keys(reg).filter((c) => c.toLowerCase().includes(q));
    const match = exact || (partial.length === 1 ? partial[0] : null);
    if (!match) {
      const msg = partial.length > 1
        ? `Multiple matches (${partial.slice(0, 4).join(", ")}). Please choose an exact city from suggestions.`
        : `"${inp.value.trim()}" is not one of the ${Object.keys(reg).length} supported AirSeva cities (no silent substitution).`;
      setStatus(msg, true, false);
      return;
    }
    if (state.selectedCities.includes(match)) {
      inp.value = "";
      if (ul) ul.hidden = true;
      setStatus(`${match} is already in your selected list (duplicates prevented).`, false, false);
      return;
    }
    if (state.selectedCities.length >= 4) {
      setStatus("Maximum of 4 cities allowed. Remove a city chip (×) first, then add " + match + ".", true, false);
      return;
    }
    state.selectedCities.push(match);
    inp.value = "";
    if (ul) ul.hidden = true;
    inp.setAttribute("aria-expanded", "false");
    setStatus("", false, false);
    renderSelectedChips();
  }

  document.addEventListener("DOMContentLoaded", () => {
    state.locations = C.parseLocations();
    if (!state.locations) return;

    const stSel = document.getElementById("an-state-filter");
    if (stSel && state.locations.states) {
      state.locations.states.forEach((s) => {
        const opt = C.el("option", "", s.state);
        opt.value = s.state;
        stSel.appendChild(opt);
      });
    }
    stSel?.addEventListener("change", () => {
      populateSearchList();
      renderSuggestions(document.getElementById("an-city-search")?.value || "");
      // State filter NEVER removes already-selected cities from other states!
    });
    populateSearchList();

    const searchInp = document.getElementById("an-city-search");
    searchInp?.addEventListener("input", () => renderSuggestions(searchInp.value));
    searchInp?.addEventListener("focus", () => renderSuggestions(searchInp.value));
    searchInp?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); addCityFromInput(); }
      else if (e.key === "Escape") {
        const ul = document.getElementById("an-city-suggestions");
        if (ul) ul.hidden = true;
      }
    });
    document.getElementById("an-add-btn")?.addEventListener("click", addCityFromInput);
    document.getElementById("an-compare-btn")?.addEventListener("click", fetchComparison);
    document.getElementById("an-reset-btn")?.addEventListener("click", () => {
      state.selectedCities = [...DEFAULT_CITIES];
      state.hiddenCities.clear();
      state.days = 30;
      setStatus("", false, false);
      renderSelectedChips();
      fetchComparison();
    });
    document.getElementById("an-export-csv")?.addEventListener("click", exportCsv);
    document.getElementById("an-retry-btn")?.addEventListener("click", fetchComparison);

    ["an-mode", "an-window", "an-profile"].forEach((id) => {
      document.getElementById(id)?.addEventListener("change", fetchComparison);
    });
    document.querySelectorAll("[data-an-days]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.days = parseInt(btn.getAttribute("data-an-days"), 10);
        fetchComparison();
      });
    });
    document.querySelectorAll("[data-an-poll]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activePoll = btn.getAttribute("data-an-poll");
        document.querySelectorAll("[data-an-poll]").forEach((b) => {
          b.setAttribute("aria-pressed", b.getAttribute("data-an-poll") === state.activePoll ? "true" : "false");
        });
        if (state.lastData) renderPollutantChart(visibleCities(state.lastData), state.activePoll);
      });
    });

    renderSelectedChips();
    fetchComparison();
  });
})();
