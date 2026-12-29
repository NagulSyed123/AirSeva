/**
 * AirSeva Verified Weather Intelligence, Tomorrow Forecast Separation,
 * Custom WMO SVG Icon Renderer, Weather x Pollution Explorer & Provenance Audit.
 * Zero innerHTML, zero inline style attributes, zero fabricated weather values.
 */
(function () {
  "use strict";
  const C = window.AirSevaCommon;
  const SVG_NS = "http://www.w3.org/2000/svg";

  function svgEl(tag, attrs) {
    const el = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs || {}).forEach(([k, v]) => el.setAttribute(k, String(v)));
    return el;
  }

  function renderWeatherIcon(iconKey) {
    const svg = svgEl("svg", { viewBox: "0 0 24 24", class: "wx-icon-svg", "aria-hidden": "true", fill: "none", stroke: "currentColor", "stroke-width": "1.9", "stroke-linecap": "round", "stroke-linejoin": "round" });
    if (iconKey === "sun") {
      svg.setAttribute("stroke", "#fbbf24");
      svg.appendChild(svgEl("circle", { cx: 12, cy: 12, r: 4, fill: "rgba(251,191,36,0.22)" }));
      ["M12 2v2", "M12 20v2", "M4.9 4.9l1.4 1.4", "M17.7 17.7l1.4 1.4", "M2 12h2", "M20 12h2", "M4.9 19.1l1.4-1.4", "M17.7 6.3l1.4-1.4"].forEach((d) => svg.appendChild(svgEl("path", { d })));
    } else if (iconKey === "moon") {
      svg.setAttribute("stroke", "#93c5fd");
      svg.appendChild(svgEl("path", { d: "M21 12.8A9 9 0 1 1 11.2 3 7 7 0 0 0 21 12.8z", fill: "rgba(147,197,253,0.18)" }));
    } else if (iconKey === "partly_cloudy_day") {
      svg.appendChild(svgEl("circle", { cx: 9, cy: 9, r: 3.2, stroke: "#fbbf24", fill: "rgba(251,191,36,0.2)" }));
      svg.appendChild(svgEl("path", { d: "M8 18h9a3.5 3.5 0 0 0 .4-7 5 5 0 0 0-9.6-1A3.2 3.2 0 0 0 8 18z", stroke: "#cbd5e1", fill: "rgba(148,163,184,0.2)" }));
    } else if (iconKey === "partly_cloudy_night") {
      svg.appendChild(svgEl("path", { d: "M12 4.5a4.5 4.5 0 1 1-4.8 6", stroke: "#93c5fd" }));
      svg.appendChild(svgEl("path", { d: "M7 18.5h10a3.5 3.5 0 0 0 .3-7 5 5 0 0 0-9.4-1A3 3 0 0 0 7 18.5z", stroke: "#cbd5e1", fill: "rgba(148,163,184,0.2)" }));
    } else if (iconKey === "overcast") {
      svg.setAttribute("stroke", "#94a3b8");
      svg.appendChild(svgEl("path", { d: "M6.5 18h11a3.8 3.8 0 0 0 .4-7.6 5.4 5.4 0 0 0-10.4-1.2A3.6 3.6 0 0 0 6.5 18z", fill: "rgba(148,163,184,0.22)" }));
    } else if (iconKey === "fog") {
      svg.setAttribute("stroke", "#94a3b8");
      ["M4 10h16", "M3 14h18", "M5 18h14"].forEach((d) => svg.appendChild(svgEl("path", { d })));
    } else if (iconKey === "drizzle" || iconKey === "rain" || iconKey === "heavy_rain") {
      svg.appendChild(svgEl("path", { d: "M6.5 14h11a3.6 3.6 0 0 0 .4-7.2 5 5 0 0 0-9.6-1A3.4 3.4 0 0 0 6.5 14z", stroke: "#94a3b8", fill: "rgba(148,163,184,0.18)" }));
      const drops = iconKey === "drizzle" ? ["M9 17l-.5 2", "M15 17l-.5 2"] : (iconKey === "heavy_rain" ? ["M8 16l-1 4", "M12 16l-1 4", "M16 16l-1 4"] : ["M9 16l-1 3.5", "M14 16l-1 3.5"]);
      drops.forEach((d) => svg.appendChild(svgEl("path", { d, stroke: "#38bdf8" })));
    } else if (iconKey === "thunderstorm") {
      svg.appendChild(svgEl("path", { d: "M6.5 13h11a3.4 3.4 0 0 0 .4-6.8 5 5 0 0 0-9.6-1A3.2 3.2 0 0 0 6.5 13z", stroke: "#94a3b8", fill: "rgba(148,163,184,0.2)" }));
      svg.appendChild(svgEl("path", { d: "M12 13l-2 4h3l-1.5 4", stroke: "#facc15" }));
    } else if (iconKey === "snow") {
      svg.setAttribute("stroke", "#bae6fd");
      ["M12 3v18", "M4 8l16 8", "M20 8L4 16"].forEach((d) => svg.appendChild(svgEl("path", { d })));
    } else {
      svg.setAttribute("stroke", "#64748b");
      svg.appendChild(svgEl("circle", { cx: 12, cy: 12, r: 8 }));
      svg.appendChild(svgEl("path", { d: "M9 12h6" }));
    }
    return svg;
  }

  function aqiTone(aqi) {
    if (aqi === null || aqi === undefined || Number.isNaN(Number(aqi))) return "na";
    const v = Number(aqi);
    if (v <= 50) return "good";
    if (v <= 100) return "sat";
    if (v <= 200) return "mod";
    if (v <= 300) return "poor";
    if (v <= 400) return "vpoor";
    return "sev";
  }

  function setText(id, val) {
    const n = document.getElementById(id);
    if (n) n.textContent = val;
  }

  function fmtNum(v, digits, unit) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return `${Number(v).toFixed(digits)}${unit ? " " + unit : ""}`;
  }

  function renderRelationships(rel) {
    const root = document.getElementById("wx-rel-list");
    const disc = document.getElementById("wx-rel-disclaimer");
    if (!root || !C) return;
    C.clear(root);
    if (disc) disc.textContent = (rel && rel.disclaimer) || "";
    ((rel && rel.items) || []).forEach((it) => {
      const card = C.el("div", "wx-rel-item");
      const head = C.el("div", "wx-rel-head");
      head.appendChild(C.el("strong", "", it.factor));
      head.appendChild(C.el("span", "tag-pill", it.current_value || "Data unavailable"));
      card.appendChild(head);
      card.appendChild(C.el("span", "muted-note", it.mechanism));
      root.appendChild(card);
    });
  }

  function renderProvenance(wi, curProv, aqiProv, dataVal) {
    const dl = document.getElementById("wx-prov-dl");
    if (!dl || !C) return;
    C.clear(dl);
    const rows = [
      ["Weather Source", (curProv && curProv.data_source) || "Unavailable"],
      ["Coordinates", (curProv && curProv.coordinates) ? `${curProv.coordinates.lat}°N, ${curProv.coordinates.lon}°E` : "—"],
      ["Weather Status", curProv ? `${curProv.record_status} · ${curProv.freshness_status} (${curProv.quality_status})` : "Unavailable"],
      ["Weather Obs Time", (curProv && curProv.observation_timestamp) || "—"],
      ["Issued (IST)", (curProv && curProv.forecast_issuance_timestamp) || "—"],
      ["AQI Source", (aqiProv && aqiProv.data_source) || "Unavailable"],
      ["AQI Quality", aqiProv ? `${aqiProv.record_status} · ${aqiProv.freshness_status} (${aqiProv.quality_status})` : "Unavailable"],
    ];
    const warns = [
      ...((curProv && curProv.warnings) || []),
      ...((aqiProv && aqiProv.warnings) || []),
      ...((dataVal && dataVal.pollutants && dataVal.pollutants.rejected) || []),
    ];
    rows.push(["Validation Warnings", warns.length ? warns.join("; ") : "None detected"]);
    rows.forEach(([k, v]) => {
      const div = C.el("div");
      div.appendChild(C.el("dt", "", k));
      div.appendChild(C.el("dd", "", v));
      dl.appendChild(div);
    });
  }

  let wxAbort = null;
  let wxSeq = 0;

  async function refreshWeatherAndTone() {
    const citySel = document.getElementById("dash-city");
    const modeSel = document.getElementById("dash-mode");
    const aqiCard = document.getElementById("bento-aqi-card");
    if (!citySel) return;
    const city = citySel.value || "Delhi";
    const mode = modeSel ? modeSel.value : "live";

    const seq = ++wxSeq;
    if (wxAbort) wxAbort.abort();
    wxAbort = new AbortController();
    const signal = wxAbort.signal;

    setText("wx-cond-label", mode === "replay" ? "Loading replay status…" : `Loading weather for ${city}…`);
    setText("wx-cond-sub", "Fetching independently from AQI forecast…");

    // 1. Load fast independent weather intelligence FIRST (zero blocking on AQ/FIRMS/ML!)
    try {
      const wxRes = await fetch(`/api/weather/intelligence?city=${encodeURIComponent(city)}&mode=${encodeURIComponent(mode)}`, { signal });
      if (seq !== wxSeq) return;
      const wxIntel = wxRes.ok ? await wxRes.json() : {};
      if (seq !== wxSeq) return;
      const cw = wxIntel.current_weather || null;
      const tw = wxIntel.tomorrow_weather || null;
      const iconMount = document.getElementById("wx-icon-mount");
      if (iconMount) {
        while (iconMount.firstChild) iconMount.removeChild(iconMount.firstChild);
        iconMount.appendChild(renderWeatherIcon((cw && cw.condition && cw.condition.icon) || "unavailable"));
      }
      if (mode === "replay" || !cw || !cw.available) {
        setText("wx-cond-label", mode === "replay" ? "Historical Archive Mode" : "Data unavailable");
        setText("wx-cond-sub", mode === "replay" ? "Live weather is never mixed into past replay snapshots." : "Verified weather provider currently unavailable.");
        setText("wx-daynight-pill", mode === "replay" ? "Replay" : "N/A");
        ["wx-temp-val", "wx-rh-val", "wx-wind-val", "wx-press-val", "wx-precip-val", "wx-vis-val", "wx-cloud-val", "wx-uv-val", "wx-blh-val", "wx-sun-val"].forEach((id) => setText(id, "—"));
        ["wx-temp-sub", "wx-wind-sub", "wx-precip-sub"].forEach((id) => setText(id, ""));
        setText("wx-tmr-title", "Tomorrow Weather Forecast");
        setText("wx-tmr-badge", "Unavailable");
        setText("wx-tmr-metrics", mode === "replay" ? "Disabled in historical replay mode." : "Forecast data unavailable.");
        setText("wx-status-note", wxIntel.reason || "Live weather metrics unavailable right now.");
      } else {
        const cond = cw.condition || {};
        setText("wx-cond-label", cond.label || "Data unavailable");
        setText("wx-cond-sub", `WMO ${cw.weather_code ?? "—"} · Obs ${cw.observation_time_ist ? cw.observation_time_ist.slice(11, 16) + " IST" : "—"} · Never equates clear sky with safe air`);
        setText("wx-daynight-pill", cw.is_day === 1 ? "Day" : (cw.is_day === 0 ? "Night" : "—"));
        setText("wx-temp-val", fmtNum(cw.temperature_c, 1, "°C"));
        setText("wx-temp-sub", `Feels ${fmtNum(cw.feels_like_c, 1, "°C")} · ${fmtNum(cw.temp_min_c, 1, "")}–${fmtNum(cw.temp_max_c, 1, "°C")}`);
        setText("wx-rh-val", fmtNum(cw.humidity_pct, 0, "%"));
        setText("wx-wind-val", cw.wind_speed_kmh != null ? `${Number(cw.wind_speed_kmh).toFixed(1)} km/h ${cw.wind_dir_compass || ""}`.trim() : "—");
        setText("wx-wind-sub", cw.wind_gusts_kmh != null ? `Gusts ${Number(cw.wind_gusts_kmh).toFixed(1)} km/h` : "");
        setText("wx-press-val", fmtNum(cw.surface_pressure_hpa, 0, "hPa"));
        setText("wx-cloud-val", fmtNum(cw.cloud_cover_pct, 0, "%"));
        setText("wx-precip-val", fmtNum(cw.precipitation_mm, 1, "mm"));
        setText("wx-precip-sub", cw.precipitation_probability_pct != null ? `Rain prob: ${Math.round(Number(cw.precipitation_probability_pct))}%` : "Prob: —");
        setText("wx-vis-val", cw.visibility_km != null ? `${Number(cw.visibility_km).toFixed(1)} km` : "—");
        setText("wx-uv-val", fmtNum(cw.uv_index, 1, ""));
        setText("wx-blh-val", cw.boundary_layer_height_m != null ? `${Math.round(Number(cw.boundary_layer_height_m))} m` : "—");
        setText("wx-sun-val", (cw.sunrise_ist || cw.sunset_ist) ? `${cw.sunrise_ist || "—"} / ${cw.sunset_ist || "—"}` : "—");
        setText("wx-status-note", `${cw.provenance?.record_status === "stale" ? "STALE cached " : ""}Open-Meteo NWP weather aligned to ${city} (${wxIntel.coordinates?.lat}°N, ${wxIntel.coordinates?.lon}°E)${wxIntel.cached ? " · cached" : ""}.`);
        if (tw && tw.available) {
          const tc = tw.condition || {};
          setText("wx-tmr-title", `Tomorrow Forecast · ${tw.target_date}`);
          setText("wx-tmr-badge", tc.label || "Forecast");
          setText(
            "wx-tmr-metrics",
            `${fmtNum(tw.temp_min_c, 1, "")}–${fmtNum(tw.temp_max_c, 1, "°C")} · Feels ${fmtNum(tw.feels_like_min_c, 1, "")}–${fmtNum(tw.feels_like_max_c, 1, "°C")} · Rain ${fmtNum(tw.precipitation_mm, 1, "mm")} (prob ${tw.precipitation_probability_pct != null ? Math.round(tw.precipitation_probability_pct) + "%" : "—"}) · Wind max ${fmtNum(tw.wind_speed_kmh, 1, "km/h")} ${tw.wind_dir_compass || ""} (gust ${fmtNum(tw.wind_gusts_kmh, 1, "km/h")}) · UV max ${fmtNum(tw.uv_index, 1, "")}`
          );
        } else {
          setText("wx-tmr-title", "Tomorrow Weather Forecast");
          setText("wx-tmr-badge", "Unavailable");
          setText("wx-tmr-metrics", "Data unavailable — never substitutes today's weather.");
        }
      }
      renderRelationships(wxIntel.relationships);
      renderProvenance(wxIntel, cw && cw.provenance, wxIntel.aqi_provenance, wxIntel.data_validation);
      setText("topbar-refresh-label", mode === "replay" ? "Archive Replay" : (wxIntel.available ? (cw?.provenance?.record_status === "stale" ? "Stale Cache" : "Live Synced") : "Degraded"));
    } catch (e) {
      if (e && e.name === "AbortError") return;
      if (seq !== wxSeq) return;
      setText("wx-cond-label", "Data unavailable");
      setText("wx-status-note", "Weather context unavailable right now.");
      setText("topbar-refresh-label", "Offline");
    }

    // 2. Sync primary AQI card tone independently without delaying weather display (no duplicate /api/forecast/unified!)
    try {
      const curRes = await fetch(`/api/aqi/current?city=${encodeURIComponent(city)}&mode=${encodeURIComponent(mode)}`, { signal });
      if (seq !== wxSeq || !curRes.ok) return;
      const cur = await curRes.json();
      const curAqi = (cur.current_instant || {}).aqi;
      if (aqiCard) aqiCard.setAttribute("data-aqi-tone", aqiTone(curAqi));
      if (cur.aqi_provenance && document.getElementById("wx-prov-dl")?.childElementCount) {
        const rows = document.querySelectorAll("#wx-prov-dl div");
        if (rows.length >= 7) {
          rows[5].querySelector("dd").textContent = cur.aqi_provenance.data_source || "Unavailable";
          rows[6].querySelector("dd").textContent = `${cur.aqi_provenance.record_status} · ${cur.aqi_provenance.freshness_status} (${cur.aqi_provenance.quality_status})`;
        }
      }
    } catch (e) {
      if (e && e.name === "AbortError") return;
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    ["dash-state", "dash-city", "dash-mode"].forEach((id) => {
      document.getElementById(id)?.addEventListener("change", () => setTimeout(refreshWeatherAndTone, 100));
    });
    refreshWeatherAndTone();
  });
})();
