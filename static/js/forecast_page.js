/**
 * AirSeva Dedicated Forecast Page (/forecast) — Pure SVG & DOM (zero innerHTML).
 * - Loads primary AQI forecast, canonical Layer 2 Health Advisory (POST /api/health/assess),
 *   and lightweight Weather Intelligence (/api/weather/intelligence) INDEPENDENTLY with AbortControllers.
 * - Strictly distinguishes requested_mode vs effective_mode (never mislabels replay as live).
 */
(function () {
  "use strict";
  const C = window.AirSevaCommon;
  if (!C) return;

  let fcAbort = null;
  let fcSeq = 0;
  let wxAbort = null;
  let wxSeq = 0;
  let advAbort = null;
  let advSeq = 0;

  function aqiTone(v) {
    if (v == null || Number.isNaN(Number(v))) return "na";
    const x = Number(v);
    if (x <= 50) return "good";
    if (x <= 100) return "sat";
    if (x <= 200) return "mod";
    if (x <= 300) return "poor";
    if (x <= 400) return "vpoor";
    return "sev";
  }

  function setText(id, text) {
    const n = document.getElementById(id);
    if (n) n.textContent = text;
  }

  function renderWxIcon(iconKey) {
    const svg = C.svgEl("svg", { viewBox: "0 0 24 24", class: "wx-icon-svg", "aria-hidden": "true", fill: "none", stroke: "currentColor", "stroke-width": "1.9", "stroke-linecap": "round", "stroke-linejoin": "round" });
    if (iconKey === "sun") {
      svg.setAttribute("stroke", "#fbbf24");
      svg.appendChild(C.svgEl("circle", { cx: 12, cy: 12, r: 4, fill: "rgba(251,191,36,0.22)" }));
      ["M12 2v2", "M12 20v2", "M4.9 4.9l1.4 1.4", "M17.7 17.7l1.4 1.4", "M2 12h2", "M20 12h2"].forEach((d) => svg.appendChild(C.svgEl("path", { d })));
    } else if (iconKey === "moon") {
      svg.setAttribute("stroke", "#93c5fd");
      svg.appendChild(C.svgEl("path", { d: "M21 12.8A9 9 0 1 1 11.2 3 7 7 0 0 0 21 12.8z", fill: "rgba(147,197,253,0.18)" }));
    } else if (iconKey === "thunderstorm") {
      svg.appendChild(C.svgEl("path", { d: "M6.5 13h11a3.4 3.4 0 0 0 .4-6.8 5 5 0 0 0-9.6-1A3.2 3.2 0 0 0 6.5 13z", stroke: "#94a3b8" }));
      svg.appendChild(C.svgEl("path", { d: "M12 13l-2 4h3l-1.5 4", stroke: "#facc15" }));
    } else if (iconKey === "rain" || iconKey === "heavy_rain" || iconKey === "drizzle") {
      svg.appendChild(C.svgEl("path", { d: "M6.5 14h11a3.6 3.6 0 0 0 .4-7.2 5 5 0 0 0-9.6-1A3.4 3.4 0 0 0 6.5 14z", stroke: "#94a3b8" }));
      svg.appendChild(C.svgEl("path", { d: "M9 16l-1 3.5M14 16l-1 3.5", stroke: "#38bdf8" }));
    } else if (iconKey === "partly_cloudy_day" || iconKey === "partly_cloudy_night" || iconKey === "overcast") {
      svg.appendChild(C.svgEl("path", { d: "M6.5 18h11a3.8 3.8 0 0 0 .4-7.6 5.4 5.4 0 0 0-10.4-1.2A3.6 3.6 0 0 0 6.5 18z", stroke: "#cbd5e1" }));
    } else if (iconKey === "fog") {
      svg.setAttribute("stroke", "#94a3b8");
      ["M4 10h16", "M3 14h18", "M5 18h14"].forEach((d) => svg.appendChild(C.svgEl("path", { d })));
    } else {
      svg.setAttribute("stroke", "#64748b");
      svg.appendChild(C.svgEl("circle", { cx: 12, cy: 12, r: 8 }));
      svg.appendChild(C.svgEl("path", { d: "M9 12h6" }));
    }
    return svg;
  }

  function selectedMultiProfiles() {
    const boxes = Array.from(document.querySelectorAll('#fc-multi-profiles input[type="checkbox"]:checked'));
    const noKnown = boxes.some((b) => b.value === "no_known_condition");
    const notSure = boxes.some((b) => b.value === "not_sure");
    const mapLegacyTo360 = {
      respiratory: "copd_chronic_lung",
      pollution_sensitive: "respiratory_allergies",
    };
    const profs = boxes
      .map((b) => mapLegacyTo360[b.value] || b.value)
      .filter((v) => v !== "no_known_condition" && v !== "not_sure");
    return { profiles: profs, noKnown, notSure };
  }

  function renderTrendSvg(recent, weekly, iv) {
    const box = document.getElementById("fc-trend-svg");
    if (!box) return;
    C.clear(box);
    const pts = [];
    (recent || []).slice(-7).forEach((r) => {
      if (r.AQI != null) pts.push({ lbl: String(r.date || "").slice(5), aqi: Number(r.AQI), kind: "obs" });
    });
    (weekly || []).forEach((w) => {
      if (w.predicted_aqi != null) pts.push({ lbl: String(w.target_date || "").slice(5), aqi: Number(w.predicted_aqi), kind: w.validated_enabled ? "val" : "heur" });
    });
    if (!pts.length) {
      box.appendChild(C.el("p", "muted-note", "No forecast trend series available."));
      return;
    }
    const W = 820, H = 220, padL = 44, padR = 20, padT = 18, padB = 34;
    const maxY = Math.max(220, Math.ceil((Math.max(...pts.map((p) => p.aqi), iv && iv.high ? iv.high : 0) + 25) / 50) * 50);
    const xPos = (i) => padL + (pts.length > 1 ? (i / (pts.length - 1)) * (W - padL - padR) : (W - padL - padR) / 2);
    const yPos = (v) => padT + (1 - Math.max(0, Math.min(maxY, v)) / maxY) * (H - padT - padB);
    const svg = C.svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "svg-chart", role: "img", "aria-label": "Observed, validated next-day forecast, and heuristic outlook AQI chart" });
    [100, 200, 300].forEach((th) => {
      if (th <= maxY) {
        svg.appendChild(C.svgEl("line", { x1: padL, y1: yPos(th), x2: W - padR, y2: yPos(th), stroke: "rgba(148,163,184,0.22)", "stroke-dasharray": "4 4" }));
        svg.appendChild(C.svgEl("text", { x: 6, y: yPos(th) + 4, fill: "#94a3b8", "font-size": 10 }, String(th)));
      }
    });
    for (let i = 1; i < pts.length; i++) {
      const a = pts[i - 1], b = pts[i];
      const stroke = b.kind === "obs" ? "#10b981" : (b.kind === "val" ? "#f59e0b" : "#94a3b8");
      const attrs = { x1: xPos(i - 1), y1: yPos(a.aqi), x2: xPos(i), y2: yPos(b.aqi), stroke, "stroke-width": b.kind === "heur" ? 1.8 : 2.5 };
      if (b.kind === "heur") attrs["stroke-dasharray"] = "5 4";
      svg.appendChild(C.svgEl("line", attrs));
    }
    const valIdx = pts.findIndex((p) => p.kind === "val");
    if (valIdx >= 0 && iv && iv.low != null && iv.high != null) {
      svg.appendChild(C.svgEl("line", { x1: xPos(valIdx), y1: yPos(iv.low), x2: xPos(valIdx), y2: yPos(iv.high), stroke: "rgba(245,158,11,0.55)", "stroke-width": 6, "stroke-linecap": "round" }));
    }
    pts.forEach((p, i) => {
      const col = p.kind === "obs" ? "#10b981" : (p.kind === "val" ? "#f59e0b" : "#94a3b8");
      const dot = C.svgEl("circle", { cx: xPos(i), cy: yPos(p.aqi), r: p.kind === "val" ? 5 : 3.5, fill: col, tabindex: "0" });
      dot.appendChild(C.svgEl("title", {}, `${p.lbl}: ${p.aqi.toFixed(0)} AQI (${p.kind === "obs" ? "Observed/Modeled" : (p.kind === "val" ? "Validated +1d Forecast" : "Unvalidated Heuristic Outlook")})`));
      svg.appendChild(dot);
      if (pts.length <= 10 || i % 2 === 0 || i === pts.length - 1) {
        svg.appendChild(C.svgEl("text", { x: xPos(i), y: H - 10, fill: "#94a3b8", "font-size": 10, "text-anchor": "middle" }, p.lbl));
      }
    });
    box.appendChild(svg);
  }

  function renderWindows(winMap) {
    const grid = document.getElementById("fc-windows-grid");
    if (!grid) return;
    C.clear(grid);
    Object.entries(winMap || {}).forEach(([key, info]) => {
      const card = C.el("article", "rel-src-card");
      card.appendChild(C.el("strong", "", info.model_label || key));
      const st = C.el("span", "rel-status-line");
      const ok = info.execution_status === "operational" || info.execution_status === "operational_via_live_router";
      st.appendChild(C.el("span", `rel-dot ${ok ? "ok" : "warn"}`));
      st.appendChild(document.createTextNode(info.status_badge || info.execution_status));
      card.appendChild(st);
      card.appendChild(C.el("small", "muted-note", `Window: ${key} · Parity: ${info.present_features}/${info.expected_features} (${info.coverage_pct}%)`));
      card.appendChild(C.el("p", "muted-note", info.note || ""));
      grid.appendChild(card);
    });
  }

  function renderHourly(lr) {
    const wrap = document.getElementById("fc-hr-wrap");
    if (!wrap) return;
    C.clear(wrap);
    if (!lr || !lr.available) {
      setText("fc-hr-note", (lr && lr.reason) || "Hourly CAMS forecast unavailable.");
      wrap.appendChild(C.el("p", "muted-note", "Unavailable in this mode — no fabricated hourly curves."));
      return;
    }
    setText("fc-hr-note", lr.disclaimer || "Modeled CAMS hourly proxy.");
    const g = C.el("div", "p9-win-grid");
    (lr.windows || []).forEach((w) => {
      const c = C.el("div", `p9-win-card${w.relative_rank === 1 ? " is-best" : ""}`);
      c.appendChild(C.el("strong", "", w.label));
      c.appendChild(C.el("div", "p9-win-val", w.available ? `~${w.proxy_index} (${w.proxy_category})` : "Unavailable"));
      if (w.available) c.appendChild(C.el("small", "muted-note", `PM2.5: ${w.pm25_mean ?? "—"} · O3: ${w.o3_mean ?? "—"} · NO2: ${w.no2_mean ?? "—"}`));
      if (w.weather_hazard) c.appendChild(C.el("span", "tag-pill", `Hazard: ${w.weather_hazard.replace(/_/g, " ")}`));
      g.appendChild(c);
    });
    wrap.appendChild(g);
  }

  async function loadWeatherIndependent(city, mode) {
    const seq = ++wxSeq;
    if (wxAbort) wxAbort.abort();
    wxAbort = new AbortController();
    const retryBtn = document.getElementById("fc-wx-retry");
    if (retryBtn) retryBtn.hidden = true;
    setText("fc-wx-freshness", "Loading…");
    setText("fc-wx-cond", mode === "replay" ? "Checking replay mode…" : `Loading weather for ${city}…`);
    setText("fc-wx-sub", "Independent non-blocking request…");

    try {
      const res = await fetch(`/api/weather/intelligence?city=${encodeURIComponent(city)}&mode=${encodeURIComponent(mode)}`, { signal: wxAbort.signal });
      if (seq !== wxSeq) return;
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const wi = await res.json();
      if (seq !== wxSeq) return;
      const cw = wi.current_weather || null;
      const tw = wi.tomorrow_weather || null;
      const ico = document.getElementById("fc-wx-icon");
      if (ico) { C.clear(ico); ico.appendChild(renderWxIcon((cw && cw.condition && cw.condition.icon) || "unavailable")); }

      if (mode === "replay" || !cw || !cw.available) {
        setText("fc-wx-freshness", mode === "replay" ? "Replay Mode" : "Unavailable");
        setText("fc-wx-cond", mode === "replay" ? "Historical Archive Mode" : "Data unavailable");
        setText("fc-wx-sub", wi.reason || "Live weather is never mixed with historical replay.");
        setText("fc-wx-daynight", mode === "replay" ? "Replay" : "N/A");
        ["fc-wx-temp", "fc-wx-rh", "fc-wx-wind", "fc-wx-press", "fc-wx-precip", "fc-wx-vis", "fc-wx-blh", "fc-wx-haz"].forEach((id) => setText(id, "—"));
        ["fc-wx-temp-sub", "fc-wx-wind-sub", "fc-wx-prob"].forEach((id) => setText(id, ""));
        setText("fc-wx-tmr-title", "Tomorrow Weather Forecast");
        setText("fc-wx-tmr-badge", "Unavailable");
        setText("fc-wx-tmr-metrics", mode === "replay" ? "Live forecast weather hidden in replay mode." : "Forecast weather unavailable.");
        setText("fc-wx-note", wi.reason || "Weather unavailable.");
        return;
      }

      const cond = cw.condition || {};
      setText("fc-wx-freshness", cw.provenance?.freshness_status === "stale" ? "Stale Cache" : `Fresh · ${wi.latency_ms ?? "—"} ms`);
      setText("fc-wx-cond", cond.label || "Data unavailable");
      setText("fc-wx-sub", `${city} (${wi.coordinates?.lat}°N, ${wi.coordinates?.lon}°E) · WMO ${cw.weather_code ?? "—"} · Obs ${cw.observation_time_ist ? cw.observation_time_ist.slice(11, 16) + " IST" : "—"}`);
      setText("fc-wx-daynight", cw.is_day === 1 ? "Day" : (cw.is_day === 0 ? "Night" : "—"));
      setText("fc-wx-temp", cw.temperature_c != null ? `${cw.temperature_c.toFixed(1)} °C` : "—");
      setText("fc-wx-temp-sub", `Feels ${cw.feels_like_c ?? "—"} °C · ${cw.temp_min_c ?? "—"}–${cw.temp_max_c ?? "—"} °C`);
      setText("fc-wx-rh", cw.humidity_pct != null ? `${Math.round(cw.humidity_pct)} %` : "—");
      setText("fc-wx-wind", cw.wind_speed_kmh != null ? `${cw.wind_speed_kmh.toFixed(1)} km/h ${cw.wind_dir_compass || ""}`.trim() : "—");
      setText("fc-wx-wind-sub", cw.wind_gusts_kmh != null ? `Gusts ${cw.wind_gusts_kmh.toFixed(1)} km/h` : "");
      setText("fc-wx-press", cw.surface_pressure_hpa != null ? `${Math.round(cw.surface_pressure_hpa)} hPa` : "—");
      setText("fc-wx-precip", cw.precipitation_mm != null ? `${cw.precipitation_mm.toFixed(1)} mm` : "—");
      setText("fc-wx-prob", cw.precipitation_probability_pct != null ? `Prob: ${Math.round(cw.precipitation_probability_pct)}%` : "");
      setText("fc-wx-vis", cw.visibility_km != null ? `${cw.visibility_km.toFixed(1)} km` : "—");
      setText("fc-wx-blh", cw.boundary_layer_height_m != null ? `${Math.round(cw.boundary_layer_height_m)} m` : "—");
      setText("fc-wx-haz", cond.hazard ? cond.hazard.replace(/_/g, " ") : "None");
      if (tw && tw.available) {
        setText("fc-wx-tmr-title", `Tomorrow Forecast · ${tw.target_date}`);
        setText("fc-wx-tmr-badge", (tw.condition || {}).label || "Forecast");
        setText("fc-wx-tmr-metrics", `${tw.temp_min_c ?? "—"}–${tw.temp_max_c ?? "—"} °C · Rain ${tw.precipitation_mm ?? "—"} mm (prob ${tw.precipitation_probability_pct ?? "—"}%) · Wind max ${tw.wind_speed_kmh ?? "—"} km/h ${tw.wind_dir_compass || ""}`);
      } else {
        setText("fc-wx-tmr-title", "Tomorrow Weather Forecast");
        setText("fc-wx-tmr-badge", "Unavailable");
        setText("fc-wx-tmr-metrics", "Unavailable — never substitutes today's weather.");
      }
      setText("fc-wx-note", `${cw.provenance?.data_source || "Open-Meteo NWP"} · ${wi.cached ? "cached" : "live fetch"}.`);
    } catch (e) {
      if (e && e.name === "AbortError") return;
      if (seq !== wxSeq) return;
      setText("fc-wx-freshness", "Error");
      setText("fc-wx-cond", "Weather temporarily unavailable");
      setText("fc-wx-note", "Weather fetch failed — AQI forecast remains unaffected.");
      if (retryBtn) retryBtn.hidden = false;
    }
  }

  async function loadCanonicalAdvisory(city, mode, ivText) {
    const seq = ++advSeq;
    if (advAbort) advAbort.abort();
    advAbort = new AbortController();
    const mp = selectedMultiProfiles();
    const act = document.getElementById("fc-activity")?.value || "walking";
    const dur = Number(document.getElementById("fc-duration")?.value || 30);

    try {
      const res = await fetch("/api/health/assess", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: advAbort.signal,
        body: JSON.stringify({
          city,
          mode,
          profiles: mp.profiles,
          no_known_condition: mp.noKnown,
          not_sure: mp.notSure,
          activity: act,
          duration_minutes: dur,
        }),
      });
      if (seq !== advSeq || !res.ok) return;
      const d = await res.json();
      if (seq !== advSeq) return;
      const box = document.getElementById("fc-adv-box");
      const recObj = d.recommendation || {};
      const friendlyTxt = recObj.friendly_label || recObj.label || "Insufficient information to recommend.";
      if (box) box.className = `hi-verdict-box tone-${recObj.tone || "grey"}`;
      setText("fc-adv-label", friendlyTxt);
      setText("fc-adv-driver", `Driver: ${String((d.decision_drivers || {}).primary_driver || "none").replace(/_/g, " ")}`);
      setText("fc-adv-why", d.why_concerning || "");
      const dd = d.decision_drivers || {};
      C.populateBullets(document.getElementById("fc-adv-poll"), dd.pollution_reasons || []);
      C.populateBullets(document.getElementById("fc-adv-wx"), dd.weather_reasons || []);
      C.populateBullets(document.getElementById("fc-adv-vuln"), dd.health_vulnerability_reasons || []);
      C.populateBullets(document.getElementById("fc-adv-prec"), (d.precautions || []).slice(0, 5));
      const cp = (d.contributing_pollutants || []).map((x) => `${x.symbol}${x.observed_value != null ? " " + x.observed_value + " " + x.unit : ""}`).join(", ");
      const sys = (d.affected_body_systems || []).map((b) => b.label.split("(")[0].trim()).join(", ");
      setText("fc-adv-systems", `Pollutants: ${cp || "Not confirmed"} · Body systems: ${sys || "General"}`);
      setText("fc-adv-unc", `${ivText || ""}${recObj.safety_boundary ? " · " + recObj.safety_boundary : ""}`.replace(/^ · /, ""));
      C.populateBullets(document.getElementById("fc-adv-short"), d.short_term_awareness || []);
      C.populateBullets(document.getElementById("fc-adv-long"), d.long_term_awareness || []);
      setText("fc-rec-pill", friendlyTxt);
    } catch (e) {
      if (e && e.name === "AbortError") return;
      setText("fc-adv-label", "Advisory temporarily unavailable");
    }
  }

  let locsRef = null;

  async function loadForecast() {
    const city = document.getElementById("fc-city")?.value || "Delhi";
    const mode = document.getElementById("fc-mode")?.value || "live";
    const profile = document.getElementById("fc-profile")?.value || "healthy_adult";
    setText("fc-today-city", C.formatLocationHeading(locsRef, city));

    const seq = ++fcSeq;
    if (fcAbort) fcAbort.abort();
    fcAbort = new AbortController();

    // Launch independent weather load immediately without waiting for ML forecast!
    loadWeatherIndependent(city, mode);

    try {
      const [uRes, rRes] = await Promise.all([
        fetch(`/api/forecast/unified?city=${encodeURIComponent(city)}&mode=${encodeURIComponent(mode)}&health_profile=${encodeURIComponent(profile)}`, { signal: fcAbort.signal }),
        fetch(`/api/forecasts/revisions?city=${encodeURIComponent(city)}`, { signal: fcAbort.signal }),
      ]);
      if (seq !== fcSeq) return;
      const u = await uRes.json();
      const rev = rRes.ok ? await rRes.json() : { revisions: [] };
      if (seq !== fcSeq) return;

      const reqM = u.requested_mode || mode;
      const effM = u.effective_mode || (u.available ? mode : "unavailable");
      const mb = document.getElementById("fc-mode-banner");
      if (mb) {
        mb.className = effM === "replay" ? "hi-note-box is-warn" : (effM === "unavailable" ? "hi-urgent-inline" : "hi-note-box is-multi");
        mb.textContent = `Requested: ${reqM} · Effective: ${effM} — ${u.mode_explanation || ""}`;
      }
      setText(
        "fc-today-kicker",
        effM === "replay"
          ? "Historical Reference AQI (NOT Live)"
          : u.observation_type === "observed_ground_cpcb_realtime"
            ? "Current Observed AQI (CPCB Ground)"
            : u.observation_type === "modeled_atmospheric_estimate"
              ? "Current AQI Estimate (CAMS Proxy)"
              : "Current AQI Unavailable"
      );
      setText("fc-pred-kicker", effM === "replay" ? "Historical Replay +1d (NOT Tomorrow Real-World)" : "Tomorrow Forecast (+1d Validated)");

      const curAqi = u.current_observed_aqi;
      document.getElementById("fc-today-card")?.setAttribute("data-aqi-tone", aqiTone(curAqi));
      setText("fc-today-aqi", curAqi != null ? String(Math.round(curAqi)) : "—");
      setText("fc-today-cat", (u.current_instant || {}).category || "Unavailable");
      setText("fc-today-dom", `Dominant: ${(u.current_instant || {}).dominant_pollutant || "Not confirmed"}`);
      setText("fc-today-meta", `Cutoff: ${u.observation_cutoff_ist || u.observation_date || "--"} · ${u.data_freshness || "--"}`);
      setText("fc-obs-provenance", u.provenance || effM);

      const canonAdv = u.canonical_advisory || {};
      const curRec = canonAdv.current_recommendation || { tone: "grey", friendly_label: "Insufficient information to recommend." };
      const curBox = document.getElementById("fc-today-rec-box");
      if (curBox) curBox.className = `fc-rec-strip tone-${curRec.tone || "grey"}`;
      setText("fc-today-rec-label", curRec.friendly_label || curRec.label || "Insufficient information to recommend.");
      setText("fc-today-rec-why", curRec.why_short ? `Why? ${curRec.why_short}` : "");

      const predRec = u.available
        ? (canonAdv.recommendation || { tone: "grey", friendly_label: "Insufficient information to recommend." })
        : { tone: "grey", friendly_label: "Insufficient information to recommend." };
      const predBox = document.getElementById("fc-pred-rec-box");
      if (predBox) predBox.className = `fc-rec-strip tone-${predRec.tone || "grey"}`;
      setText("fc-pred-rec-label", predRec.friendly_label || predRec.label || "Insufficient information to recommend.");
      setText("fc-pred-rec-why", u.available && canonAdv.why_short ? `Why? ${canonAdv.why_short}` : "");

      setText("fc-target-lbl", `Target: ${u.target_date || "--"}`);
      setText("fc-model-pill", u.model_version || "--");
      setText("fc-pred-aqi", u.predicted_aqi != null ? String(Math.round(u.predicted_aqi)) : "—");
      setText("fc-pred-cat", (u.cpcb_category || {}).category || "Unavailable");
      setText("fc-delta-lbl", u.expected_aqi_change != null ? `Δ ${u.expected_aqi_change >= 0 ? "+" : ""}${u.expected_aqi_change} AQI` : "Δ —");
      const iv = u.prediction_interval || {};
      const ivText = iv.low != null ? `${iv.coverage_pct}% conformal: ${iv.low}–${iv.high} AQI (nominal — severe-band coverage lower)` : "Interval unavailable";
      setText("fc-pred-interval", ivText);
      const rbWrap = document.getElementById("fc-range-bar");
      if (rbWrap) {
        C.clear(rbWrap);
        if (u.predicted_aqi != null && iv.low != null && iv.high != null) {
          const W = 340, H = 46, ml = 12, mr = 12, iw = W - ml - mr;
          const sx = (v) => ml + (Math.max(0, Math.min(500, Number(v))) / 500) * iw;
          const crossed = [100, 200, 300, 400].filter((t) => Number(iv.low) <= t && Number(iv.high) > t);
          const svg = C.svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "range-bar-svg", role: "img", "aria-label": `80% conformal interval ${iv.low} to ${iv.high}, point ${u.predicted_aqi}` });
          [[0, 50, "rb-seg-good"], [50, 100, "rb-seg-sat"], [100, 200, "rb-seg-mod"], [200, 300, "rb-seg-poor"], [300, 400, "rb-seg-vpoor"], [400, 500, "rb-seg-sev"]].forEach(([a, b, cls]) => {
            svg.appendChild(C.svgEl("rect", { x: sx(a), y: 15, width: Math.max(1, sx(b) - sx(a)), height: 8, class: cls }));
          });
          [100, 200, 300, 400].forEach((t) => svg.appendChild(C.svgEl("line", { x1: sx(t), y1: crossed.includes(t) ? 7 : 12, x2: sx(t), y2: 27, class: crossed.includes(t) ? "rb-cross-line" : "rb-bound-line" })));
          svg.appendChild(C.svgEl("rect", { x: sx(iv.low), y: 13, width: Math.max(4, sx(iv.high) - sx(iv.low)), height: 12, rx: 6, class: crossed.length ? "rb-band is-crossing" : "rb-band" }));
          svg.appendChild(C.svgEl("circle", { cx: sx(u.predicted_aqi), cy: 19, r: 5.5, class: "rb-point" }));
          [0, 100, 200, 300, 400, 500].forEach((tk) => svg.appendChild(C.svgEl("text", { x: sx(tk), y: 40, "text-anchor": "middle", class: "rb-tick" }, tk)));
          rbWrap.appendChild(svg);
          if (crossed.length) rbWrap.appendChild(C.el("div", "rb-caption is-crossing", `Spans CPCB boundary ${crossed.join(", ")} — treat category as borderline.`));
        }
      }

      loadCanonicalAdvisory(city, mode, ivText);
      const repQs = new URLSearchParams({ city, mode, health_profile: profile }).toString();
      const rp = document.getElementById("fc-report-print");
      const rc = document.getElementById("fc-report-csv");
      if (rp) rp.href = `/report/print?${repQs}`;
      if (rc) rc.href = `/api/report/export.csv?${repQs}`;
      setText("topbar-refresh-label", effM === "replay" ? "Archive Replay" : (effM === "live" ? "Live Synced" : "Live Unavailable"));

      renderTrendSvg(u.recent_trends, u.weekly_forecasts, iv);
      setText("fc-trend-note", u.uncertainty_regime_note || "");
      renderWindows(u.service_window_availability);
      renderHourly(u.lower_risk_windows);

      const pBody = document.getElementById("fc-pol-tbody");
      C.clear(pBody);
      (u.pollutant_details || []).forEach((r) => {
        const tr = C.el("tr");
        tr.appendChild(C.el("td", "", `${r.pollutant} (${r.unit})`));
        tr.appendChild(C.el("td", "", r.observed_concentration != null ? String(r.observed_concentration) : "—"));
        tr.appendChild(C.el("td", "", r.predicted_concentration != null ? String(r.predicted_concentration) : "—"));
        tr.appendChild(C.el("td", "", r.sub_index != null ? String(r.sub_index) : "—"));
        tr.appendChild(C.el("td", "muted-note", r.forecast_status_label));
        tr.appendChild(C.el("td", "muted-note", r.health_note));
        pBody.appendChild(tr);
      });

      const rBody = document.getElementById("fc-rev-tbody");
      C.clear(rBody);
      if (!rev.revisions || !rev.revisions.length) {
        const tr = C.el("tr");
        const td = C.el("td", "muted-note", "No immutable revision entries logged for this city yet.");
        td.colSpan = 6;
        tr.appendChild(td);
        rBody.appendChild(tr);
      } else {
        rev.revisions.slice(0, 20).forEach((rv) => {
          const tr = C.el("tr");
          tr.appendChild(C.el("td", "", String(rv.issued_at_ist || rv.issued_at_utc || "").slice(0, 19)));
          tr.appendChild(C.el("td", "", rv.target_date || "--"));
          tr.appendChild(C.el("td", "", rv.model_version || "--"));
          tr.appendChild(C.el("td", "", rv.predicted_aqi != null ? `${rv.predicted_aqi} (${rv.interval_low}–${rv.interval_high})` : "—"));
          tr.appendChild(C.el("td", "", rv.actual_aqi != null ? `${rv.actual_aqi} (Δ ${rv.error_pred_minus_actual})` : "Pending"));
          tr.appendChild(C.el("td", "muted-note", rv.data_source || "--"));
          rBody.appendChild(tr);
        });
      }
    } catch (e) {
      if (e && e.name === "AbortError") return;
      setText("fc-today-cat", "Unavailable");
      setText("fc-pred-cat", "Error loading forecast");
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    const qs = new URLSearchParams(window.location.search);
    const modeSel = document.getElementById("fc-mode");
    const qMode = qs.get("mode");
    if (modeSel && (qMode === "replay" || qMode === "live")) modeSel.value = qMode;

    const locs = C.parseLocations();
    locsRef = locs;
    const stSel = document.getElementById("fc-state");
    const cSel = document.getElementById("fc-city");
    if (locs && stSel && cSel) {
      C.wireSearchableStateCity(locs, stSel, cSel, qs.get("city") || "Delhi", loadForecast, {
        ariaLabel: "Search and select city",
        placeholder: "Search city…",
      });
      setText("fc-today-city", C.formatLocationHeading(locs, cSel.value || "Delhi"));
    }
    document.getElementById("fc-search-btn")?.addEventListener("click", () => {
      if (cSel && cSel._asCombo) {
        const prev = cSel.value;
        const res = cSel._asCombo.submitQuery();
        if (res && res.ok && res.city === prev) loadForecast();
      } else {
        loadForecast();
      }
    });
    ["fc-mode"].forEach((id) => document.getElementById(id)?.addEventListener("change", loadForecast));
    ["fc-activity", "fc-duration", "fc-profile"].forEach((id) => {
      document.getElementById(id)?.addEventListener("change", () => {
        const city = document.getElementById("fc-city")?.value || "Delhi";
        const mode = document.getElementById("fc-mode")?.value || "live";
        loadCanonicalAdvisory(city, mode, document.getElementById("fc-pred-interval")?.textContent || "");
      });
    });
    document.querySelectorAll('#fc-multi-profiles input[type="checkbox"]').forEach((el) => {
      el.addEventListener("change", () => {
        const city = document.getElementById("fc-city")?.value || "Delhi";
        const mode = document.getElementById("fc-mode")?.value || "live";
        loadCanonicalAdvisory(city, mode, document.getElementById("fc-pred-interval")?.textContent || "");
      });
    });
    document.getElementById("fc-wx-retry")?.addEventListener("click", () => {
      loadWeatherIndependent(document.getElementById("fc-city")?.value || "Delhi", document.getElementById("fc-mode")?.value || "live");
    });
    loadForecast();
  });
})();
