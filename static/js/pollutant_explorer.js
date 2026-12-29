/**
 * AirSeva — Pollutant Impact Explorer (6 Pollutants: PM2.5, PM10, NO2, SO2, CO, O3).
 * Features custom minimalist inline SVG pollutant-and-source illustrations, accessible
 * native <dialog closedby="any"> detail panel (with Safari light-dismiss fallback),
 * genuine 14-day xKDR archive sparkline, strict forecast provenance badges, and citations.
 * Zero external CDNs, zero innerHTML, zero inline style attributes.
 */
(function () {
  "use strict";
  const C = window.AirSevaCommon;
  if (!C) return;

  let cachedItems = [];

  function drawPollutantIcon(symbol) {
    const svg = C.svgEl("svg", { viewBox: "0 0 64 48", class: "pe-icon-svg", "aria-hidden": "true" });
    if (symbol === "PM2.5") {
      // Fine haze droplets & tiny combustion/smoke particulates
      svg.appendChild(C.svgEl("path", { d: "M10 34 Q24 26 38 32 T56 30", fill: "none", stroke: "currentColor", "stroke-width": 2, opacity: 0.45 }));
      svg.appendChild(C.svgEl("path", { d: "M12 40 Q28 34 44 39 T58 37", fill: "none", stroke: "currentColor", "stroke-width": 1.6, opacity: 0.3 }));
      [[18, 22, 3.2], [28, 15, 2.2], [35, 24, 2.8], [45, 17, 2.1], [23, 29, 1.8], [41, 28, 1.6], [33, 10, 1.5]].forEach(([x, y, r]) => {
        svg.appendChild(C.svgEl("circle", { cx: x, cy: y, r, fill: "currentColor" }));
      });
    } else if (symbol === "PM10") {
      // Coarse dust grains + construction/road plume
      svg.appendChild(C.svgEl("path", { d: "M8 40 L20 30 L32 35 L46 25 L56 40 Z", fill: "currentColor", opacity: 0.18 }));
      svg.appendChild(C.svgEl("path", { d: "M12 24 C20 14 34 12 48 18", fill: "none", stroke: "currentColor", "stroke-width": 1.8, "stroke-dasharray": "3 3", opacity: 0.55 }));
      [[19, 21, 4.6], [32, 16, 4.0], [45, 22, 4.8], [26, 28, 3.6]].forEach(([x, y, r]) => {
        svg.appendChild(C.svgEl("circle", { cx: x, cy: y, r, fill: "currentColor", opacity: 0.85 }));
      });
    } else if (symbol === "NO2") {
      // Traffic vehicle silhouette & exhaust plume
      svg.appendChild(C.svgEl("rect", { x: 10, y: 24, width: 26, height: 11, rx: 3, fill: "currentColor", opacity: 0.8 }));
      svg.appendChild(C.svgEl("path", { d: "M14 24 L18 17 H29 L33 24 Z", fill: "currentColor", opacity: 0.6 }));
      svg.appendChild(C.svgEl("circle", { cx: 17, cy: 36, r: 3.4, fill: "var(--surface)" }));
      svg.appendChild(C.svgEl("circle", { cx: 17, cy: 36, r: 2, fill: "currentColor" }));
      svg.appendChild(C.svgEl("circle", { cx: 29, cy: 36, r: 3.4, fill: "var(--surface)" }));
      svg.appendChild(C.svgEl("circle", { cx: 29, cy: 36, r: 2, fill: "currentColor" }));
      svg.appendChild(C.svgEl("path", { d: "M40 28 C44 22 48 26 54 18", fill: "none", stroke: "currentColor", "stroke-width": 2.4, "stroke-linecap": "round" }));
      svg.appendChild(C.svgEl("circle", { cx: 48, cy: 14, r: 3, fill: "currentColor", opacity: 0.45 }));
      svg.appendChild(C.svgEl("circle", { cx: 55, cy: 11, r: 2.2, fill: "currentColor", opacity: 0.35 }));
    } else if (symbol === "SO2") {
      // Industrial twin stack + rising plume
      svg.appendChild(C.svgEl("path", { d: "M14 42 L17 20 H25 L28 42 Z", fill: "currentColor", opacity: 0.8 }));
      svg.appendChild(C.svgEl("path", { d: "M30 42 L32 26 H39 L41 42 Z", fill: "currentColor", opacity: 0.55 }));
      svg.appendChild(C.svgEl("rect", { x: 10, y: 40, width: 44, height: 3, rx: 1.5, fill: "currentColor" }));
      svg.appendChild(C.svgEl("path", { d: "M21 17 C24 10 34 10 41 13 C46 15 51 11 56 12", fill: "none", stroke: "currentColor", "stroke-width": 3, "stroke-linecap": "round", opacity: 0.5 }));
      svg.appendChild(C.svgEl("circle", { cx: 36, cy: 20, r: 3.5, fill: "currentColor", opacity: 0.4 }));
    } else if (symbol === "CO") {
      // Combustion wave / incomplete-burn rings
      svg.appendChild(C.svgEl("circle", { cx: 21, cy: 25, r: 9, fill: "none", stroke: "currentColor", "stroke-width": 2.5 }));
      svg.appendChild(C.svgEl("circle", { cx: 39, cy: 25, r: 9, fill: "none", stroke: "currentColor", "stroke-width": 2.5, opacity: 0.72 }));
      svg.appendChild(C.svgEl("line", { x1: 28, y1: 23, x2: 32, y2: 23, stroke: "currentColor", "stroke-width": 2.2 }));
      svg.appendChild(C.svgEl("line", { x1: 28, y1: 27, x2: 32, y2: 27, stroke: "currentColor", "stroke-width": 2.2 }));
      svg.appendChild(C.svgEl("path", { d: "M12 40 H52", stroke: "currentColor", "stroke-width": 1.6, "stroke-dasharray": "4 3", opacity: 0.45 }));
    } else {
      // O3: Photochemical sun + triatomic ozone molecule
      svg.appendChild(C.svgEl("circle", { cx: 48, cy: 14, r: 6.5, fill: "currentColor", opacity: 0.85 }));
      [[48, 3, 48, 5.5], [48, 22.5, 48, 25], [37, 14, 39.5, 14], [56.5, 14, 59, 14]].forEach(([x1, y1, x2, y2]) => {
        svg.appendChild(C.svgEl("line", { x1, y1, x2, y2, stroke: "currentColor", "stroke-width": 1.8, "stroke-linecap": "round" }));
      });
      svg.appendChild(C.svgEl("line", { x1: 16, y1: 31, x2: 26, y2: 24, stroke: "currentColor", "stroke-width": 2 }));
      svg.appendChild(C.svgEl("line", { x1: 26, y1: 24, x2: 36, y2: 31, stroke: "currentColor", "stroke-width": 2 }));
      [[16, 31], [26, 24], [36, 31]].forEach(([cx, cy]) => {
        svg.appendChild(C.svgEl("circle", { cx, cy, r: 4.5, fill: "currentColor" }));
      });
    }
    return svg;
  }

  function renderSparkline(trend, unit) {
    if (!trend || trend.length < 2) {
      return C.el("p", "muted-note", "Insufficient archived daily records for 14-day trend.");
    }
    const W = 440, H = 120, ml = 36, mr = 12, mt = 14, mb = 24;
    const iw = W - ml - mr, ih = H - mt - mb;
    const vals = trend.map((d) => Number(d.value));
    const maxV = Math.max(1, Math.ceil(Math.max(...vals) * 1.15));
    const sx = (i) => ml + (i / Math.max(1, trend.length - 1)) * iw;
    const sy = (v) => mt + ih - (Math.max(0, Math.min(maxV, v)) / maxV) * ih;
    const svg = C.svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "pe-spark-svg", role: "img", "aria-label": `14-day archived concentration trend (${unit})` });
    [0, Math.round(maxV / 2), maxV].forEach((tk) => {
      svg.appendChild(C.svgEl("line", { x1: ml, y1: sy(tk), x2: W - mr, y2: sy(tk), class: "chart-grid-line" }));
      svg.appendChild(C.svgEl("text", { x: ml - 5, y: sy(tk) + 3, "text-anchor": "end", class: "chart-tick" }, tk));
    });
    const dLine = trend.map((pt, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(Number(pt.value)).toFixed(1)}`).join(" ");
    svg.appendChild(C.svgEl("path", { d: dLine, class: "chart-line-teal", fill: "none" }));
    trend.forEach((pt, i) => {
      const c = C.svgEl("circle", { cx: sx(i), cy: sy(Number(pt.value)), r: 2.8, class: "chart-dot-teal" });
      c.appendChild(C.svgEl("title", {}, `${pt.date}: ${pt.value} ${unit}`));
      svg.appendChild(c);
    });
    svg.appendChild(C.svgEl("text", { x: ml, y: H - 6, "text-anchor": "start", class: "chart-tick" }, trend[0].date.slice(5)));
    svg.appendChild(C.svgEl("text", { x: W - mr, y: H - 6, "text-anchor": "end", class: "chart-tick" }, trend[trend.length - 1].date.slice(5)));
    return svg;
  }

  function toneClass(cat) {
    const s = String(cat || "").toLowerCase();
    if (s === "good") return "tone-good";
    if (s === "satisfactory") return "tone-sat";
    if (s === "moderate") return "tone-mod";
    if (s === "poor") return "tone-poor";
    if (s === "very poor") return "tone-vpoor";
    if (s === "severe") return "tone-sev";
    return "tone-na";
  }

  function openDetail(item) {
    const dlg = document.getElementById("pe-detail-dialog");
    const body = document.getElementById("pe-dialog-body");
    const title = document.getElementById("pe-dialog-title");
    if (!dlg || !body || !title) return;
    title.textContent = `${item.formula} — ${item.name}`;
    C.clear(body);

    const kpis = C.el("div", "pe-dlg-kpis");
    const mk = (lbl, val, sub) => {
      const box = C.el("div", "pe-dlg-kpi");
      box.appendChild(C.el("span", "pe-k", lbl));
      box.appendChild(C.el("strong", "pe-v", val));
      if (sub) box.appendChild(C.el("small", "muted-note", sub));
      return box;
    };
    kpis.appendChild(mk("Current Observed", item.observed_concentration != null ? `${item.observed_concentration} ${item.unit}` : "Unavailable", item.observation_timestamp ? String(item.observation_timestamp).slice(0, 16).replace("T", " ") : "No fresh observation"));
    kpis.appendChild(mk("CPCB Sub-Index", item.sub_index != null ? String(item.sub_index) : "—", item.sub_index_category || "Unavailable"));
    kpis.appendChild(mk("Tomorrow Estimate", item.predicted_concentration != null ? `${item.predicted_concentration} ${item.unit}` : "Unavailable", item.forecast_status_label || ""));
    kpis.appendChild(mk("Reliability", item.source_reliability || "unknown", item.averaging_rule));
    body.appendChild(kpis);

    const trendSec = C.el("div", "pe-dlg-sec");
    trendSec.appendChild(C.el("h3", "", "14-Day Historical Observed Trend (xKDR Archive)"));
    trendSec.appendChild(renderSparkline(item.historical_trend_14d, item.unit));
    body.appendChild(trendSec);

    const cols = C.el("div", "pe-dlg-cols");
    const srcSec = C.el("div");
    srcSec.appendChild(C.el("h3", "", "Common Sources"));
    const srcUl = C.el("ul", "bullet-list compact");
    (item.sources || []).forEach((s) => srcUl.appendChild(C.el("li", "", s)));
    srcSec.appendChild(srcUl);

    const hpSec = C.el("div");
    hpSec.appendChild(C.el("h3", "", "Evidence-Based Potential Health Impacts"));
    const hpUl = C.el("ul", "bullet-list compact");
    (item.health_impacts || []).forEach((s) => hpUl.appendChild(C.el("li", "", s)));
    hpSec.appendChild(hpUl);
    cols.appendChild(srcSec);
    cols.appendChild(hpSec);
    body.appendChild(cols);

    const refSec = C.el("div", "pe-dlg-sec");
    refSec.appendChild(C.el("h3", "", "Authoritative Sources & Citations"));
    const refUl = C.el("ul", "bullet-list compact");
    (item.authoritative_refs || []).forEach((r) => {
      refUl.appendChild(C.el("li", "", `${r.org}: ${r.detail}`));
    });
    refSec.appendChild(refUl);
    refSec.appendChild(C.el("p", "non-clinical-note", "Non-diagnostic environmental health summary — consult qualified clinicians for personal medical guidance."));
    body.appendChild(refSec);

    if (typeof dlg.showModal === "function") dlg.showModal();
  }

  function renderCards(items) {
    const grid = document.getElementById("pe-cards-grid");
    if (!grid) return;
    C.clear(grid);
    items.forEach((item) => {
      const btn = C.el("button", `pe-card ${toneClass(item.sub_index_category)}`);
      btn.type = "button";
      btn.setAttribute("aria-label", `Inspect ${item.symbol} (${item.name}): ${item.observed_concentration ?? "unavailable"} ${item.unit}`);

      const top = C.el("div", "pe-card-top");
      top.appendChild(drawPollutantIcon(item.symbol));
      const badgeTxt = item.forecast_status === "independently_predicted"
        ? "ML Pred"
        : (item.forecast_status === "estimated_scaled_from_aqi" ? "Scaled Est." : "N/A");
      top.appendChild(C.el("span", "pe-prov-tag", badgeTxt));
      btn.appendChild(top);

      btn.appendChild(C.el("strong", "pe-formula", item.formula));
      const valTxt = item.observed_concentration != null ? `${item.observed_concentration} ${item.unit}` : "—";
      btn.appendChild(C.el("span", "pe-val", valTxt));
      const subTxt = item.sub_index != null ? `Sub-Index ${item.sub_index} (${item.sub_index_category})` : "Sub-Index unavailable";
      btn.appendChild(C.el("small", "muted-note", subTxt));
      btn.addEventListener("click", () => openDetail(item));
      grid.appendChild(btn);
    });
  }

  async function refreshExplorer() {
    const city = document.getElementById("dash-city")?.value || "Delhi";
    const mode = document.getElementById("dash-mode")?.value || "live";
    const note = document.getElementById("pe-status-note");
    if (note) note.textContent = `Loading pollutant breakdown for ${city}…`;
    try {
      const res = await fetch(`/api/pollutants/explorer?city=${encodeURIComponent(city)}&mode=${encodeURIComponent(mode)}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      cachedItems = data.pollutants || [];
      renderCards(cachedItems);
      if (note) note.textContent = `Click any pollutant card for sources, health impacts, 14-day archive trend, forecast provenance, and citations.`;
    } catch (e) {
      if (note) note.textContent = "Pollutant Impact Explorer temporarily unavailable.";
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    const dlg = document.getElementById("pe-detail-dialog");
    // Safari fallback for <dialog closedby="any"> per Modern Web Guidance
    if (dlg && !("closedBy" in HTMLDialogElement.prototype)) {
      const outside = (e) => {
        const r = dlg.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      let pressedOut = false;
      dlg.addEventListener("pointerdown", (e) => { pressedOut = outside(e); });
      dlg.addEventListener("pointerup", (e) => { if (pressedOut && outside(e)) dlg.close(); });
    }
    document.getElementById("dash-city")?.addEventListener("change", () => setTimeout(refreshExplorer, 40));
    document.getElementById("dash-state")?.addEventListener("change", () => setTimeout(refreshExplorer, 50));
    document.getElementById("dash-mode")?.addEventListener("change", () => setTimeout(refreshExplorer, 50));
    setTimeout(refreshExplorer, 140);
  });
})();
