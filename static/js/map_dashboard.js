/**
 * AirSeva Phase 1 — Interactive India AQI Map & Docked Bento Forecast Controller.
 * Offline India SVG outline + /api/map/snapshot real telemetry + floating SVG pollutant orbs
 * + semi-circular AQI gauge + tabbed Recent/7-Day/Windows/Drivers charts + stateless advisory.
 * Zero external CDNs; zero innerHTML; zero inline styles (strict CSP style-src 'self' safe).
 */
(function () {
  "use strict";

  const C = window.AirSevaCommon;
  if (!C) return;

  const MAP_W = 760;
  const MAP_H = 640;
  const LON_MIN = 66.2;
  const LON_MAX = 99.0;
  const LAT_MIN = 5.6;
  const LAT_MAX = 36.8;
  const COS_LAT = Math.cos((22 * Math.PI) / 180);

  const POLL_BREAKS = {
    AQI: [50, 100, 200, 300, 400],
    "PM2.5": [30, 60, 90, 120, 250],
    PM10: [50, 100, 250, 350, 430],
    NO2: [40, 80, 180, 280, 400],
    O3: [50, 100, 168, 208, 748],
    SO2: [40, 80, 380, 800, 1600],
    CO: [1, 2, 10, 17, 34],
  };

  const LABEL_PRIORITY = new Set([
    "Delhi", "Mumbai", "Bengaluru", "Kolkata", "Chennai", "Hyderabad",
    "Ahmedabad", "Jaipur", "Lucknow", "Patna", "Guwahati", "Bhopal",
    "Amritsar", "Thiruvananthapuram", "Visakhapatnam", "Aizawl",
  ]);

  const DEFAULT_ORBS = new Set(["PM2.5", "PM10", "NO2", "O3"]);

  const state = {
    locations: null,
    outlineRings: [],
    snapshot: null,
    currentForecast: null,
    selectedCity: "Delhi",
    activeOrbs: new Set(DEFAULT_ORBS),
    showHalos: true,
    showLabels: true,
    clusterEnabled: true,
    mapLayerMode: "observed", // "observed" | "forecast" | "playback"
    playbackFrame: null,
    isFullscreen: false,
    colorMetric: "AQI",
    zoom: 1,
    panX: 0,
    panY: 0,
    dragging: false,
    dragStart: null,
    activePointers: new Map(),
    pinchStartDist: 0,
    pinchStartZoom: 1,
    pinchMid: null,
    dashReqSeq: 0,
    dashAbort: null,
    winReqSeq: 0,
    winAbort: null,
    snapReqSeq: 0,
  };

  // Compute aspect-preserving equirectangular projection inside viewBox
  const rawW = (LON_MAX - LON_MIN) * COS_LAT;
  const rawH = LAT_MAX - LAT_MIN;
  const scale = Math.min((MAP_W - 60) / rawW, (MAP_H - 44) / rawH);
  const offX = (MAP_W - rawW * scale) / 2;
  const offY = (MAP_H - rawH * scale) / 2;

  function project(lon, lat) {
    return [
      offX + (lon - LON_MIN) * COS_LAT * scale,
      offY + (LAT_MAX - lat) * scale,
    ];
  }

  function toneForValue(val, metric) {
    if (val === null || val === undefined || !isFinite(Number(val))) return "grey";
    const v = Number(val);
    const b = POLL_BREAKS[metric] || POLL_BREAKS.AQI;
    if (v <= b[0]) return "green";
    if (v <= b[1]) return "teal";
    if (v <= b[2]) return "yellow";
    if (v <= b[3]) return "orange";
    if (v <= b[4]) return "red";
    return "severe";
  }

  function badgeToneForAqi(aqi) {
    const t = toneForValue(aqi, "AQI");
    if (t === "green" || t === "teal") return "green";
    if (t === "yellow") return "yellow";
    if (t === "orange") return "orange";
    if (t === "red" || t === "severe") return "red";
    return "grey";
  }

  function provenanceClass(obsType, srcStr) {
    const s = `${obsType || ""} ${srcStr || ""}`.toLowerCase();
    if (s.includes("replay") || s.includes("historical")) return "tag-pill replay";
    if (s.includes("observed") || s.includes("rt-cpcb") || s.includes("realtime_cpcb")) return "tag-pill obs";
    if (s.includes("modeled") || s.includes("cams")) return "tag-pill modeled";
    return "tag-pill";
  }

  function fmtUnit(poll) {
    return poll === "CO" ? "mg/m³" : "µg/m³";
  }

  function fmtPollLabel(poll) {
    if (poll === "NO2") return "NO₂";
    if (poll === "SO2") return "SO₂";
    if (poll === "O3") return "O₃";
    return poll;
  }

  function applyMapTransform() {
    const vp = document.getElementById("map-viewport");
    if (!vp) return;
    const cx = MAP_W / 2;
    const cy = MAP_H / 2;
    const tx = cx + state.panX - cx * state.zoom;
    const ty = cy + state.panY - cy * state.zoom;
    vp.setAttribute("transform", `translate(${tx.toFixed(1)},${ty.toFixed(1)}) scale(${state.zoom.toFixed(3)})`);
    renderSelectedOrbs();
  }

  function hubScreenPos(lon, lat) {
    const [x, y] = project(lon, lat);
    const cx = MAP_W / 2;
    const cy = MAP_H / 2;
    return [
      cx + state.panX + (x - cx) * state.zoom,
      cy + state.panY + (y - cy) * state.zoom,
    ];
  }

  function focusCity(city, zoomLevel) {
    const hubs = (state.snapshot && state.snapshot.hubs) || {};
    const reg = (state.locations && state.locations.registry) || {};
    const meta = hubs[city] || reg[city];
    if (!meta || meta.lat === undefined || meta.lon === undefined) return;
    const [x, y] = project(meta.lon, meta.lat);
    state.zoom = Math.max(1, Math.min(4.2, zoomLevel || state.zoom || 1.45));
    state.panX = (MAP_W / 2 - x) * state.zoom * 0.65;
    state.panY = (MAP_H / 2 - y) * state.zoom * 0.65;
    // Clamp pan slightly so India stays framed
    state.panX = Math.max(-340 * state.zoom, Math.min(340 * state.zoom, state.panX));
    state.panY = Math.max(-280 * state.zoom, Math.min(280 * state.zoom, state.panY));
    applyMapTransform();
  }

  function resetMapView() {
    state.zoom = 1;
    state.panX = 0;
    state.panY = 0;
    applyMapTransform();
  }

  function renderGraticuleAndLand() {
    const grat = document.getElementById("layer-graticule");
    const land = document.getElementById("layer-land");
    if (!grat || !land) return;
    C.clear(grat);
    C.clear(land);

    [10, 15, 20, 25, 30, 35].forEach((lat) => {
      const [x1, y] = project(LON_MIN, lat);
      const [x2] = project(LON_MAX, lat);
      grat.appendChild(C.svgEl("line", { x1, y1: y, x2, y2: y, class: "map-graticule" }));
      grat.appendChild(C.svgEl("text", { x: x1 + 6, y: y - 4, class: "map-grat-label" }, `${lat}°N`));
    });
    [70, 75, 80, 85, 90, 95].forEach((lon) => {
      const [x, y1] = project(lon, LAT_MAX);
      const [, y2] = project(lon, LAT_MIN);
      grat.appendChild(C.svgEl("line", { x1: x, y1, x2: x, y2, class: "map-graticule" }));
      grat.appendChild(C.svgEl("text", { x: x + 4, y: y2 - 6, class: "map-grat-label" }, `${lon}°E`));
    });

    state.outlineRings.forEach((ring) => {
      if (!ring || ring.length < 3) return;
      const d = ring.map((pt, idx) => {
        const [px, py] = project(pt[0], pt[1]);
        return `${idx === 0 ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`;
      }).join(" ") + " Z";
      land.appendChild(C.svgEl("path", { d, class: "india-land" }));
    });
  }

  function hubMetricVal(hub) {
    if (!hub) return null;
    if (state.mapLayerMode === "forecast") {
      const fc = hub.forecast;
      return fc && fc.predicted_aqi !== null && fc.predicted_aqi !== undefined ? fc.predicted_aqi : null;
    }
    if (!hub.available) return null;
    if (state.colorMetric === "AQI") return hub.aqi;
    const c = hub.concentrations || {};
    return c[state.colorMetric] !== undefined ? c[state.colorMetric] : null;
  }

  function activeHubMap() {
    if (state.mapLayerMode === "playback" && state.playbackFrame && state.playbackFrame.hubs) {
      return state.playbackFrame.hubs;
    }
    return (state.snapshot && state.snapshot.hubs) || {};
  }

  function activeMetricKey() {
    return state.mapLayerMode === "forecast" ? "AQI" : state.colorMetric;
  }

  function renderMapHubs() {
    const halosG = document.getElementById("layer-halos");
    const hubsG = document.getElementById("layer-hubs");
    const labelsG = document.getElementById("layer-labels");
    if (!halosG || !hubsG || !labelsG) return;
    C.clear(halosG);
    C.clear(hubsG);
    C.clear(labelsG);

    const hubs = activeHubMap();
    const metricKey = activeMetricKey();
    const stateFilter = document.getElementById("dash-state") ? document.getElementById("dash-state").value : "";
    const allHubs = Object.values(hubs);

    // Deterministic screen-space clustering when zoomed out (never averages AQI; shows max severity ring)
    const shouldCluster = state.clusterEnabled && state.zoom < 1.24;
    const clusters = [];
    if (shouldCluster) {
      const thresholdPx = 30;
      const used = new Set();
      for (let i = 0; i < allHubs.length; i++) {
        const h = allHubs[i];
        if (used.has(h.city)) continue;
        const [hx, hy] = hubScreenPos(h.lon, h.lat);
        const members = [h];
        used.add(h.city);
        for (let j = i + 1; j < allHubs.length; j++) {
          const other = allHubs[j];
          if (used.has(other.city)) continue;
          const [ox, oy] = hubScreenPos(other.lon, other.lat);
          if (Math.hypot(ox - hx, oy - hy) <= thresholdPx) {
            members.push(other);
            used.add(other.city);
          }
        }
        clusters.push(members);
      }
    } else {
      allHubs.forEach((h) => clusters.push([h]));
    }

    clusters.forEach((members) => {
      if (members.length > 1 && !members.some((m) => m.city === state.selectedCity)) {
        const avgLon = members.reduce((s, m) => s + Number(m.lon), 0) / members.length;
        const avgLat = members.reduce((s, m) => s + Number(m.lat), 0) / members.length;
        const [cx, cy] = project(avgLon, avgLat);
        const vals = members.map((m) => hubMetricVal(m)).filter((v) => v !== null && isFinite(Number(v))).map(Number);
        const maxVal = vals.length ? Math.max(...vals) : null;
        const tone = toneForValue(maxVal, metricKey);
        const names = members.map((m) => m.city).join(", ");
        const cg = C.svgEl("g", {
          class: "hub-cluster",
          role: "button",
          tabindex: "0",
          "aria-label": `Cluster of ${members.length} cities (${names}). Click to zoom in.`,
        });
        cg.appendChild(C.svgEl("title", {}, `${names} — max ${metricKey}: ${maxVal !== null ? Math.round(maxVal) : "N/A"} (zoom to expand)`));
        cg.appendChild(C.svgEl("circle", { cx, cy, r: 12.5, class: `cluster-ring tone-${tone}` }));
        cg.appendChild(C.svgEl("circle", { cx, cy, r: 9.5, class: `cluster-core tone-${tone}` }));
        cg.appendChild(C.svgEl("text", { x: cx, y: cy + 3.4, class: "cluster-count" }, String(members.length)));
        const expand = (ev) => {
          if (ev) ev.stopPropagation();
          state.zoom = Math.min(4.2, Math.max(1.55, state.zoom * 1.7));
          state.panX = (MAP_W / 2 - cx) * state.zoom * 0.72;
          state.panY = (MAP_H / 2 - cy) * state.zoom * 0.72;
          applyMapTransform();
          renderMapHubs();
        };
        cg.addEventListener("click", expand);
        cg.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); expand(ev); }
        });
        hubsG.appendChild(cg);
        return;
      }

      members.forEach((hub) => {
        const [x, y] = project(hub.lon, hub.lat);
        const val = hubMetricVal(hub);
        const tone = toneForValue(val, metricKey);
        const isSelected = hub.city === state.selectedCity;
        const inSelectedState = !stateFilter || hub.state === stateFilter;

        if (state.showHalos && val !== null) {
          const norm = metricKey === "AQI"
            ? Math.max(0.25, Math.min(1.2, Number(val) / 280))
            : Math.max(0.25, Math.min(1.1, Number(val) / ((POLL_BREAKS[metricKey] || [100, 200, 300])[2] || 150)));
          const rOuter = 18 + norm * 28;
          const rInner = 10 + norm * 14;
          halosG.appendChild(C.svgEl("circle", { cx: x, cy: y, r: rOuter.toFixed(1), class: `aqi-halo tone-${tone}${state.mapLayerMode === "forecast" ? " is-fcst-halo" : ""}` }));
          if (isSelected) {
            halosG.appendChild(C.svgEl("circle", { cx: x, cy: y, r: rInner.toFixed(1), class: `aqi-halo tone-${tone}` }));
          }
        }

        const modeLbl = state.mapLayerMode === "forecast" ? "Forecast +1d" : (state.mapLayerMode === "playback" ? `Archive ${state.playbackFrame?.date || ""}` : metricKey);
        const valTxt = val !== null ? `${modeLbl} ${val}` : (state.mapLayerMode === "forecast" ? "No logged forecast" : "No record");
        const g = C.svgEl("g", {
          class: "hub-group",
          role: "button",
          tabindex: "0",
          "aria-label": `${hub.city}, ${hub.state}: ${valTxt}`,
        });
        g.appendChild(C.svgEl("title", {}, `${hub.city}, ${hub.state} — ${valTxt}${hub.delta_from_compare != null ? ` (Δ ${hub.delta_from_compare >= 0 ? "+" : ""}${hub.delta_from_compare} vs ${hub.compare_date})` : ""}`));
        if (isSelected) {
          g.appendChild(C.svgEl("circle", { cx: x, cy: y, r: 10, class: "hub-pulse" }));
          g.appendChild(C.svgEl("circle", { cx: x, cy: y, r: 9.5, class: "hub-ring-selected" }));
        }
        const dotR = isSelected ? 6.8 : val !== null ? 5.2 : 4.2;
        const dotCls = `hub-dot tone-${tone}${state.mapLayerMode === "forecast" ? " is-fcst-pin" : ""}${!isSelected && !inSelectedState ? " is-dimmed" : ""}`;
        g.appendChild(C.svgEl("circle", { cx: x, cy: y, r: dotR, class: dotCls }));

        const choose = (ev) => {
          if (ev) ev.stopPropagation();
          selectCityFromMap(hub.city);
        };
        g.addEventListener("click", choose);
        g.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            choose(ev);
          }
        });
        hubsG.appendChild(g);

        if (state.showLabels && (isSelected || LABEL_PRIORITY.has(hub.city) || state.zoom >= 1.65)) {
          const flipLeft = hub.lon > 89 || hub.city === "Bengaluru" || hub.city === "Ahmedabad" || hub.city === "Jaipur";
          const anchor = flipLeft ? "end" : "start";
          const dx = flipLeft ? -9 : 9;
          const text = isSelected && val !== null ? `${hub.city} (${Math.round(Number(val))})` : hub.city;
          labelsG.appendChild(C.svgEl("text", { x: x + dx, y: y + 3, "text-anchor": anchor, class: "hub-label" }, text));
        }
      });
    });

    renderSelectedOrbs();
  }

  function renderSelectedOrbs() {
    const orbsG = document.getElementById("layer-orbs");
    if (!orbsG) return;
    C.clear(orbsG);

    const hubs = activeHubMap();
    const hub = hubs[state.selectedCity];
    if (state.mapLayerMode === "playback") return; // Keep historical playback canvas uncluttered
    const fcst = state.currentForecast && state.currentForecast.city === state.selectedCity ? state.currentForecast : null;
    const inst = (fcst && fcst.current_instant) || {};

    // Prefer genuine fresh hub snapshot concentrations, fall back to active /api/forecast/tomorrow current_instant
    const concs = (hub && hub.available && hub.concentrations && Object.keys(hub.concentrations).length)
      ? hub.concentrations
      : (inst.pollutants || {});
    const subs = (hub && hub.available && hub.sub_indices) || {};
    const domPoll = (hub && hub.available && hub.dominant_pollutant) || inst.dominant_pollutant || null;

    if (!hub || !Object.keys(concs).length) return;
    const activeList = Array.from(state.activeOrbs).filter((p) => concs[p] !== undefined && concs[p] !== null && isFinite(Number(concs[p])));
    if (!activeList.length) return;

    const [hx, hy] = hubScreenPos(hub.lon, hub.lat);
    // Keep orbs clear of Ahmedabad, Patna/east clusters, and HUD pills
    const offsets = [
      { dx: -150, dy: -72 },
      { dx: 152, dy: -46 },
      { dx: -140, dy: 98 },
      { dx: 128, dy: 124 },
      { dx: -190, dy: 18 },
      { dx: 192, dy: -98 },
    ];
    const [ax, ay] = hubScreenPos(72.57, 23.02); // Ahmedabad anchor for gentle repulsion

    const subVals = activeList.map((p) => Number(subs[p] || 0));
    const maxSub = Math.max(1, ...subVals);

    const placed = activeList.slice(0, 6).map((poll, i) => {
      const val = Number(concs[poll]);
      const si = subs[poll] !== undefined && subs[poll] !== null ? Math.round(Number(subs[poll])) : null;
      const isDom = domPoll === poll;
      const r = isDom ? 48 : (si !== null ? Math.round(41 + (si / maxSub) * 6) : 43);
      const off = offsets[i] || { dx: 0, dy: -96 };
      return {
        poll, val, si, isDom, r,
        ox: Math.max(r + 16, Math.min(MAP_W - r - 16, hx + off.dx)),
        oy: Math.max(r + 64, Math.min(MAP_H - r - 56, hy + off.dy)),
      };
    });

    // Pairwise repulsion solver prevents overlapping orbs near southern/coastal hubs (e.g. Kochi)
    for (let iter = 0; iter < 6; iter++) {
      for (let i = 0; i < placed.length; i++) {
        for (let j = i + 1; j < placed.length; j++) {
          const a = placed[i], b = placed[j];
          const dx = b.ox - a.ox;
          const dy = b.oy - a.oy;
          const dist = Math.hypot(dx, dy) || 0.01;
          const minDist = a.r + b.r + 14;
          if (dist < minDist) {
            const push = (minDist - dist) / 2;
            const nx = dx / dist, ny = dy / dist;
            a.ox -= nx * push; a.oy -= ny * push;
            b.ox += nx * push; b.oy += ny * push;
          }
        }
      }
      placed.forEach((p) => {
        // Gently repel orbs from Ahmedabad label zone when Delhi/west hub is selected
        if (Math.abs(p.ox - (ax - 36)) < p.r + 56 && Math.abs(p.oy - ay) < p.r + 22) {
          p.oy = ay - p.r - 36;
        }
        p.ox = Math.max(p.r + 16, Math.min(MAP_W - p.r - 16, p.ox));
        p.oy = Math.max(p.r + 64, Math.min(MAP_H - p.r - 56, p.oy));
      });
    }

    placed.forEach(({ poll, val, si, isDom, r, ox, oy }) => {

      orbsG.appendChild(C.svgEl("line", { x1: hx, y1: hy, x2: ox, y2: oy, class: "orb-leader" }));

      const g = C.svgEl("g", {
        class: isDom ? "orb-node is-dom" : "orb-node",
        role: "button",
        tabindex: "0",
        "aria-label": `Color map by ${poll}: ${val} ${fmtUnit(poll)}`,
      });
      g.appendChild(C.svgEl("circle", { cx: ox, cy: oy, r, class: "orb-circle" }));

      // Non-overlapping 4-row vertical stack verified for r >= 41
      const badgeText = isDom ? "DOM" : (si !== null ? `SI ${si}` : "OBS");
      g.appendChild(C.svgEl("rect", { x: ox - 21, y: oy - 32, width: 42, height: 13, rx: 6.5, class: "orb-badge-bg" }));
      g.appendChild(C.svgEl("text", { x: ox, y: oy - 23, class: "orb-badge-txt" }, badgeText));
      g.appendChild(C.svgEl("text", { x: ox, y: oy - 6, class: "orb-title" }, fmtPollLabel(poll)));

      const valText = val >= 100 ? val.toFixed(1) : (val < 1 ? val.toFixed(2) : val.toFixed(1));
      g.appendChild(C.svgEl("text", { x: ox, y: oy + 12, class: "orb-val" }, valText));
      g.appendChild(C.svgEl("text", { x: ox, y: oy + 25, class: "orb-unit" }, fmtUnit(poll)));

      g.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.colorMetric = poll;
        const metricSel = document.getElementById("map-metric-select");
        if (metricSel) metricSel.value = poll;
        renderMapHubs();
      });
      orbsG.appendChild(g);
    });
  }

  function renderArcGauge(wrapId, progId, catId, aqiVal, catLabel, isPredicted) {
    const wrap = document.getElementById(wrapId);
    const prog = document.getElementById(progId);
    const catPill = document.getElementById(catId);
    if (!wrap) return;
    C.clear(wrap);

    const hasVal = aqiVal !== null && aqiVal !== undefined && isFinite(Number(aqiVal));
    const num = hasVal ? Math.max(0, Math.min(500, Number(aqiVal))) : 0;
    const pct = num / 500;

    if (prog) {
      prog.setAttribute("value", hasVal ? Math.round(num) : 0);
      prog.setAttribute("aria-valuetext", hasVal ? `${num} AQI, ${catLabel || ""}` : "AQI unavailable");
    }

    const cx = 125;
    const cy = 112;
    const r = 86;
    const startDeg = 140;
    const sweepDeg = 260;

    function polar(deg, radOverride) {
      const rr = radOverride || r;
      const rad = (deg * Math.PI) / 180;
      return [cx + rr * Math.cos(rad), cy + rr * Math.sin(rad)];
    }

    function arcPath(a0, a1, radOverride) {
      const [sx, sy] = polar(a0, radOverride);
      const [ex, ey] = polar(a1, radOverride);
      const large = Math.abs(a1 - a0) > 180 ? 1 : 0;
      const rr = radOverride || r;
      return `M${sx.toFixed(1)},${sy.toFixed(1)} A${rr},${rr} 0 ${large} 1 ${ex.toFixed(1)},${ey.toFixed(1)}`;
    }

    const svg = C.svgEl("svg", { viewBox: "0 0 250 182", class: "arc-gauge-svg", "aria-hidden": "true" });
    if (isPredicted) {
      svg.appendChild(C.svgEl("path", { d: arcPath(startDeg, startDeg + sweepDeg, 97), class: "arc-pred-guide" }));
    }
    svg.appendChild(C.svgEl("path", { d: arcPath(startDeg, startDeg + sweepDeg), class: "arc-track" }));

    if (hasVal) {
      const endDeg = startDeg + sweepDeg * Math.max(0.02, pct);
      svg.appendChild(C.svgEl("path", { d: arcPath(startDeg, endDeg), class: "arc-fill" }));
      const [bx, by] = polar(endDeg);
      svg.appendChild(C.svgEl("circle", { cx: bx, cy: by, r: 7.5, class: isPredicted ? "arc-bead-pred" : "arc-bead" }));
    }

    svg.appendChild(C.svgEl("text", { x: cx, y: cy + 2, class: "arc-val" }, hasVal ? (num >= 100 ? Math.round(num) : num.toFixed(1)) : "—"));
    svg.appendChild(C.svgEl("text", { x: cx, y: cy + 22, class: "arc-sub" }, isPredicted ? "PREDICTED NAQI" : "CPCB NAQI / 500"));
    wrap.appendChild(svg);

    if (catPill) {
      const tone = hasVal ? badgeToneForAqi(num) : "grey";
      catPill.className = `arc-cat-pill rec-${tone}`;
      catPill.textContent = hasVal ? (catLabel || (isPredicted ? "Predicted" : "Recorded")) : "Unavailable";
    }
  }

  function renderRangeBar(container, pred, low, high) {
    if (!container) return;
    C.clear(container);
    if (pred === null || pred === undefined || low === null || high === null) return;
    const W = 340, H = 48, ml = 12, mr = 12, iw = W - ml - mr;
    const sx = (v) => ml + (Math.max(0, Math.min(500, Number(v))) / 500) * iw;
    const lo = Number(low), hi = Number(high), pt = Number(pred);
    const crossed = [100, 200, 300, 400].filter((t) => lo <= t && hi > t);
    const svg = C.svgEl("svg", {
      viewBox: `0 0 ${W} ${H}`,
      class: "range-bar-svg",
      role: "img",
      "aria-label": `80% nominal conformal prediction interval ${lo} to ${hi}, central prediction ${pt}${crossed.length ? `, crosses CPCB threshold ${crossed.join(", ")}` : ""}`,
    });
    // CPCB category band backing strips (subtle semantic scale 0–500)
    const segs = [
      [0, 50, "rb-seg-good"], [50, 100, "rb-seg-sat"], [100, 200, "rb-seg-mod"],
      [200, 300, "rb-seg-poor"], [300, 400, "rb-seg-vpoor"], [400, 500, "rb-seg-sev"],
    ];
    segs.forEach(([a, b, cls]) => {
      svg.appendChild(C.svgEl("rect", { x: sx(a), y: 15, width: Math.max(1, sx(b) - sx(a)), height: 8, class: cls }));
    });
    // Boundary ticks at 100, 200, 300, 400
    [100, 200, 300, 400].forEach((t) => {
      const isCross = crossed.includes(t);
      svg.appendChild(C.svgEl("line", {
        x1: sx(t), y1: isCross ? 7 : 12, x2: sx(t), y2: 27,
        class: isCross ? "rb-cross-line" : "rb-bound-line",
      }));
      if (isCross) {
        svg.appendChild(C.svgEl("text", { x: sx(t), y: 6, "text-anchor": "middle", class: "rb-cross-lbl" }, `>${t}`));
      }
    });
    const xL = sx(lo), xH = sx(hi), xP = sx(pt);
    svg.appendChild(C.svgEl("rect", { x: xL, y: 13, width: Math.max(4, xH - xL), height: 12, rx: 6, class: crossed.length ? "rb-band is-crossing" : "rb-band" }));
    svg.appendChild(C.svgEl("line", { x1: xL, y1: 11, x2: xL, y2: 27, class: "rb-cap" }));
    svg.appendChild(C.svgEl("line", { x1: xH, y1: 11, x2: xH, y2: 27, class: "rb-cap" }));
    svg.appendChild(C.svgEl("circle", { cx: xP, cy: 19, r: 5.5, class: "rb-point" }));
    [0, 100, 200, 300, 400, 500].forEach((tk) => {
      svg.appendChild(C.svgEl("text", { x: sx(tk), y: 40, "text-anchor": "middle", class: "rb-tick" }, tk));
    });
    container.appendChild(svg);
    const note = C.el("div", `rb-caption${crossed.length ? " is-crossing" : ""}`);
    note.textContent = crossed.length
      ? `Spans CPCB boundary ${crossed.join(", ")} • Nominal 80% calibration coverage (not a guarantee; ~60% empirical >300).`
      : "Nominal 80% calibration coverage (2024) — not an individual guarantee; Severe (>300) empirical coverage is lower (~60%).";
    container.appendChild(note);
  }

  function renderPollGrid(container, dictObj, domPoll) {
    if (!container) return;
    C.clear(container);
    ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"].forEach((k) => {
      const val = dictObj && dictObj[k];
      const chip = C.el("div", domPoll === k ? "poll-chip is-dom" : "poll-chip");
      chip.appendChild(C.el("span", "poll-lbl", domPoll === k ? `${fmtPollLabel(k)} · DOM` : fmtPollLabel(k)));
      chip.appendChild(C.el("strong", "", val === null || val === undefined ? "N/A" : `${val} ${fmtUnit(k)}`));
      container.appendChild(chip);
    });
  }

  function renderRecentAndBridgeSvg(trends, predPoint) {
    const wrap = document.getElementById("curr-trend-svg");
    const readout = document.getElementById("curr-trend-readout");
    if (!wrap) return;
    C.clear(wrap);

    const pts = (trends || []).slice(-12).map((r) => ({
      date: String(r.date || ""),
      val: r.AQI !== undefined ? r.AQI : r.aqi,
      kind: "Recorded/Modeled",
    })).filter((p) => p.val !== null && p.val !== undefined && isFinite(Number(p.val)));

    const allPts = [...pts];
    if (predPoint && predPoint.val !== null && isFinite(Number(predPoint.val))) {
      allPts.push({ date: predPoint.date, val: Number(predPoint.val), kind: `Forecast (+1d, 80% [${predPoint.low}–${predPoint.high}])` });
    }
    if (allPts.length < 2) {
      wrap.appendChild(C.el("p", "muted-note", "Insufficient history points for trend curve."));
      return;
    }

    const maxY = Math.max(200, Math.ceil(Math.max(...allPts.map((p) => Number(p.val)), Number(predPoint && predPoint.high || 0)) / 50) * 50);
    const W = 680, H = 215, ml = 38, mr = 22, mt = 18, mb = 30;
    const iw = W - ml - mr, ih = H - mt - mb;
    const sx = (i) => ml + (i / Math.max(1, allPts.length - 1)) * iw;
    const sy = (v) => mt + ih - (Math.max(0, Math.min(maxY, Number(v))) / maxY) * ih;
    const svg = C.svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "dash-svg", role: "img", "aria-label": "Recent daily AQI trend bridged to tomorrow prediction" });

    [0, Math.round(maxY / 2), maxY].forEach((t) => {
      svg.appendChild(C.svgEl("line", { x1: ml, y1: sy(t), x2: W - mr, y2: sy(t), class: "chart-grid-line" }));
      svg.appendChild(C.svgEl("text", { x: ml - 6, y: sy(t) + 3, "text-anchor": "end", class: "chart-tick" }, t));
    });
    if (maxY >= 300) {
      svg.appendChild(C.svgEl("line", { x1: ml, y1: sy(300), x2: W - mr, y2: sy(300), class: "chart-ref-line" }));
      svg.appendChild(C.svgEl("text", { x: ml + 6, y: sy(300) - 5, class: "chart-tick" }, "AQI 300 High-Risk"));
    }

    if (pts.length >= 2) {
      const lineD = pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(p.val).toFixed(1)}`).join(" ");
      const areaD = `${lineD} L${sx(pts.length - 1).toFixed(1)},${mt + ih} L${sx(0).toFixed(1)},${mt + ih} Z`;
      svg.appendChild(C.svgEl("path", { d: areaD, class: "chart-area-teal" }));
      svg.appendChild(C.svgEl("path", { d: lineD, class: "chart-line-teal", fill: "none" }));
    }

    if (predPoint && pts.length >= 1) {
      const lastIdx = pts.length - 1;
      const fcstIdx = allPts.length - 1;
      svg.appendChild(C.svgEl("line", {
        x1: sx(lastIdx), y1: sy(pts[lastIdx].val),
        x2: sx(fcstIdx), y2: sy(predPoint.val),
        class: "fcst-line-future",
      }));
      if (predPoint.low !== null && predPoint.high !== null) {
        svg.appendChild(C.svgEl("line", { x1: sx(fcstIdx), y1: sy(predPoint.low), x2: sx(fcstIdx), y2: sy(predPoint.high), class: "chart-err-whisker" }));
        svg.appendChild(C.svgEl("line", { x1: sx(fcstIdx) - 5, y1: sy(predPoint.low), x2: sx(fcstIdx) + 5, y2: sy(predPoint.low), class: "chart-err-whisker" }));
        svg.appendChild(C.svgEl("line", { x1: sx(fcstIdx) - 5, y1: sy(predPoint.high), x2: sx(fcstIdx) + 5, y2: sy(predPoint.high), class: "chart-err-whisker" }));
      }
    }

    allPts.forEach((p, i) => {
      const isPred = i >= pts.length;
      const dot = C.svgEl("circle", {
        cx: sx(i), cy: sy(p.val), r: isPred ? 6 : 3.8,
        class: isPred ? "fcst-dot-pred" : "chart-dot-teal",
        tabindex: "0",
      });
      const show = () => {
        if (readout) readout.textContent = `${p.date} — ${p.kind}: ${p.val} AQI`;
      };
      dot.addEventListener("mouseenter", show);
      dot.addEventListener("focus", show);
      svg.appendChild(dot);

      if (i === 0 || i === allPts.length - 1 || i === Math.floor(allPts.length / 2)) {
        const anchor = i === 0 ? "start" : i === allPts.length - 1 ? "end" : "middle";
        const lbl = isPred ? `${p.date.slice(5)}*` : p.date.slice(5);
        svg.appendChild(C.svgEl("text", { x: sx(i), y: H - 8, "text-anchor": anchor, class: "chart-tick" }, lbl));
      }
    });

    wrap.appendChild(svg);
    if (readout) {
      readout.textContent = predPoint
        ? `${pts.length} daily history points + dashed bridge to ${predPoint.date}* (${predPoint.val} AQI, 80% [${predPoint.low}–${predPoint.high}]).`
        : `${pts.length} daily history points shown. Hover dots to inspect.`;
    }
  }

  function renderWeeklyBandSvg(weekly) {
    const wrap = document.getElementById("weekly-whisker-svg");
    const readout = document.getElementById("weekly-readout");
    if (!wrap) return;
    C.clear(wrap);
    if (!weekly || !weekly.length) return;

    const maxY = Math.max(200, Math.ceil(Math.max(...weekly.map((w) => Number((w.prediction_interval && w.prediction_interval.high) || w.predicted_aqi || 100))) / 50) * 50);
    const W = 680, H = 210, ml = 40, mr = 20, mt = 18, mb = 32;
    const iw = W - ml - mr, ih = H - mt - mb;
    const sy = (v) => mt + ih - (Math.max(0, Math.min(maxY, Number(v))) / maxY) * ih;
    const slot = iw / weekly.length;
    const cxAt = (i) => ml + i * slot + slot / 2;
    const svg = C.svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "dash-svg", role: "img", "aria-label": "7-day AQI forecast with 80% split-conformal uncertainty band" });

    [0, Math.round(maxY / 2), maxY].forEach((t) => {
      svg.appendChild(C.svgEl("line", { x1: ml, y1: sy(t), x2: W - mr, y2: sy(t), class: "chart-grid-line" }));
      svg.appendChild(C.svgEl("text", { x: ml - 6, y: sy(t) + 3, "text-anchor": "end", class: "chart-tick" }, t));
    });
    if (maxY >= 300) {
      svg.appendChild(C.svgEl("line", { x1: ml, y1: sy(300), x2: W - mr, y2: sy(300), class: "chart-ref-line" }));
    }

    // Continuous 80% conformal band polygon
    const topPts = weekly.map((w, i) => `${cxAt(i).toFixed(1)},${sy(Number((w.prediction_interval && w.prediction_interval.high) ?? w.predicted_aqi)).toFixed(1)}`);
    const botPts = weekly.slice().reverse().map((w, ri) => {
      const i = weekly.length - 1 - ri;
      return `${cxAt(i).toFixed(1)},${sy(Number((w.prediction_interval && w.prediction_interval.low) ?? w.predicted_aqi)).toFixed(1)}`;
    });
    svg.appendChild(C.svgEl("polygon", { points: [...topPts, ...botPts].join(" "), class: "fcst-band-poly" }));

    const lineD = weekly.map((w, i) => `${i === 0 ? "M" : "L"}${cxAt(i).toFixed(1)},${sy(Number(w.predicted_aqi)).toFixed(1)}`).join(" ");
    svg.appendChild(C.svgEl("path", { d: lineD, class: "chart-line-teal", fill: "none" }));

    weekly.forEach((w, i) => {
      const cx = cxAt(i);
      const iv = w.prediction_interval || {};
      const lo = Number(iv.low !== undefined ? iv.low : w.predicted_aqi);
      const hi = Number(iv.high !== undefined ? iv.high : w.predicted_aqi);
      const pred = Number(w.predicted_aqi);

      svg.appendChild(C.svgEl("line", { x1: cx, y1: sy(lo), x2: cx, y2: sy(hi), class: "chart-err-whisker" }));
      const dot = C.svgEl("circle", { cx, cy: sy(pred), r: 5.2, class: "fcst-dot-pred", tabindex: "0" });
      const show = () => {
        if (readout) readout.textContent = `${w.weekday} ${w.target_date} — Predicted: ${pred} AQI (80% Band: ${lo}–${hi}, ${w.cpcb_category})`;
      };
      dot.addEventListener("mouseenter", show);
      dot.addEventListener("focus", show);
      svg.appendChild(dot);
      svg.appendChild(C.svgEl("text", { x: cx, y: H - 10, "text-anchor": "middle", class: "chart-tick" }, `+${i + 1}d ${w.target_date.slice(5)}`));
    });
    wrap.appendChild(svg);
  }

  function renderForecastDeck(data) {
    state.currentForecast = data;
    const city = data.city;
    const loc = (state.locations && state.locations.registry && state.locations.registry[city]) || {};

    document.getElementById("bento-city-name").textContent = C.formatLocationHeading(state.locations, city);
    document.getElementById("bento-state-sub").textContent = `City-level model (${loc.station_count || 0} ref stns)`;

    // Coverage toolbar
    document.getElementById("coverage-badge").textContent = loc.coverage_label || "Unknown Coverage";
    let evalNote = "Personal health inputs are never stored.";
    if (loc.city_evaluation) {
      const ce = loc.city_evaluation;
      const acc = ce.acc_general !== undefined && ce.acc_general !== null ? ce.acc_general : ce.accuracy_general_pct;
      const skill = ce.skill_vs_persistence_pct !== undefined && ce.skill_vs_persistence_pct !== null ? ce.skill_vs_persistence_pct : ce.skill_pct;
      const parts = [];
      if (ce.mae !== undefined && ce.mae !== null) parts.push(`MAE ${ce.mae}`);
      if (ce.rmse !== undefined && ce.rmse !== null) parts.push(`RMSE ${ce.rmse}`);
      if (acc !== undefined && acc !== null) parts.push(`Acc ${acc}%${skill !== undefined && skill !== null ? ` (Skill ${skill}%)` : ""}`);
      if (parts.length) evalNote = `Held-out ${parts.join(" | ")}`;
    }
    document.getElementById("coverage-detail").textContent = evalNote;

    // Compact crisp freshness pill (full verbose note on hover title — keeps map unobstructed!)
    const dq = data.data_quality || {};
    const cutoffShort = (data.observation_cutoff_ist || data.latest_observation_timestamp || "Unavailable").slice(0, 16).replace("T", " ");
    const shortSrc = state.mode === "replay"
      ? `Replay ${cutoffShort.slice(0, 10)}`
      : `RT-CPCB/CAMS • ${cutoffShort.slice(11, 16) || cutoffShort} IST`;
    const statusTextEl = document.getElementById("dash-status-text");
    statusTextEl.textContent = shortSrc;
    const statusBanner = document.getElementById("dash-status-banner");
    if (statusBanner) {
      statusBanner.title = `${data.source_label || data.data_source} • Reliability: ${dq.reliability_status || "Unknown"}${dq.status_note ? ` (${dq.status_note})` : ""}`;
    }
    const srcPill = document.getElementById("dash-source-pill");
    srcPill.className = provenanceClass(data.observation_type, data.data_source);
    const obsShort = (data.observation_type || data.data_source || "unknown")
      .replace("historical_cpcb_ground_replay", "replay")
      .replace("modeled_atmospheric_estimate", "modeled")
      .replace("observed_ground_cpcb_realtime", "observed");
    srcPill.textContent = obsShort;

    const modePill = document.getElementById("tt-mode-pill");
    if (modePill) {
      modePill.className = state.mode === "replay" ? "tag-pill replay" : "tag-pill obs";
      modePill.textContent = state.mode === "replay" ? "Historical Replay (Research)" : "Live Operational";
    }
    const errBar = document.getElementById("tt-error-bar");
    const errTxt = document.getElementById("tt-error-text");

    // Today Gauge & Metadata (concise human-readable provenance label, zero raw snake_case clutter)
    const obsTag = document.getElementById("curr-obs-type");
    obsTag.className = provenanceClass(data.observation_type, data.data_source);
    const prettyObs = {
      modeled_atmospheric_estimate: "CAMS Proxy",
      observed_ground_cpcb_realtime: "CPCB Ground",
      historical_cpcb_ground_replay: "Archive Replay",
      unavailable: "Unavailable",
    };
    obsTag.textContent = prettyObs[data.observation_type] || (data.observation_type || "Unavailable").replace(/_/g, " ");
    obsTag.title = data.observation_type || "";
    const currHeading = document.getElementById("curr-card-heading");
    const currKicker = document.getElementById("curr-card-kicker");
    const inst = data.current_instant || {};
    const isReplayAvail = data.observation_type === "historical_cpcb_ground_replay" || (
      (data.mode === "replay" || state.mode === "replay") &&
      inst.aqi !== null && inst.aqi !== undefined
    );
    if (currHeading) {
      currHeading.textContent = data.observation_type === "observed_ground_cpcb_realtime"
        ? "Current Observed AQI"
        : data.observation_type === "modeled_atmospheric_estimate"
          ? "Current AQI Estimate"
          : isReplayAvail
            ? "Historical Reference AQI"
            : "Current AQI Unavailable";
    }
    if (currKicker) {
      currKicker.textContent = data.observation_type === "observed_ground_cpcb_realtime"
        ? "Live CPCB Ground"
        : data.observation_type === "modeled_atmospheric_estimate"
          ? "Modeled CAMS Proxy"
          : isReplayAvail
            ? "Archive Replay (Not Live)"
            : "Snapshot Unavailable";
    }

    // Transparently explain Map Pin vs Dashboard Card AQI differences (never modifying either value!)
    const diffBox = document.getElementById("obs-source-diff");
    const diffTitle = document.getElementById("obs-source-diff-title");
    const diffBody = document.getElementById("obs-source-diff-body");
    if (diffBox && diffTitle && diffBody) {
      const hubSnap = (state.snapshot && state.snapshot.hubs && state.snapshot.hubs[city]) || null;
      const mapAqi = hubSnap && hubSnap.available && hubSnap.aqi !== null ? Number(hubSnap.aqi) : null;
      const dashAqi = inst.aqi !== null && inst.aqi !== undefined ? Number(inst.aqi) : null;
      const mapTs = hubSnap && hubSnap.last_update_ist ? String(hubSnap.last_update_ist).slice(11, 16) : "";
      const mapStns = hubSnap && hubSnap.station_count ? `${hubSnap.station_count}-stn ` : "";
      if (mapAqi !== null && dashAqi !== null && Math.abs(mapAqi - dashAqi) >= 10) {
        diffBox.className = "source-diff-note is-divergent";
        diffTitle.textContent = `Map Pin (${Math.round(mapAqi)}) vs. Card (${Math.round(dashAqi)}) — Different Sources`;
        diffBody.textContent = state.mode === "replay"
          ? `Map pin shows ${Math.round(mapAqi)} AQI archive reading; card uses ${Math.round(dashAqi)} AQI replay cutoff. Neither value is altered.`
          : `Map pin: ${Math.round(mapAqi)} AQI (cached ${mapStns}CPCB snapshot${mapTs ? `, ${mapTs} IST` : ""}). Card: ${Math.round(dashAqi)} AQI (${prettyObs[data.observation_type] || "live feed"}). Gridded models smooth local spikes; neither value is altered.`;
      } else if (mapAqi !== null && dashAqi !== null) {
        diffBox.className = "source-diff-note";
        diffTitle.textContent = "Sources Aligned";
        diffBody.textContent = `Map pin (${Math.round(mapAqi)}) and dashboard card (${Math.round(dashAqi)}) agree within 10 AQI.`;
      } else {
        diffBox.className = "source-diff-note";
        diffTitle.textContent = "Source Transparency";
        diffBody.textContent = `Card displays ${prettyObs[data.observation_type] || "latest available source"} (${data.source_label || data.data_source || "unavailable"}).`;
      }
    }
    renderArcGauge("curr-aqi-arc", "curr-aqi-progress", "curr-cat-text", inst.aqi, inst.category, false);
    document.getElementById("curr-blh-val").textContent =
      inst.boundary_layer_height_m !== null && inst.boundary_layer_height_m !== undefined
        ? `${inst.boundary_layer_height_m} m`
        : "N/A";
    document.getElementById("curr-dom-sub").textContent = inst.dominant_pollutant ? fmtPollLabel(inst.dominant_pollutant) : "N/A";
    document.getElementById("curr-ts-short").textContent = cutoffShort;
    const srcShortEl = document.getElementById("curr-src-short");
    if (srcShortEl) {
      srcShortEl.textContent = (data.data_source || "N/A")
        .replace("realtime_cpcb_plus_cams_ctm", "RT-CPCB + CAMS")
        .replace("open_meteo_cams_and_forecast", "Open-Meteo CAMS")
        .replace("open_meteo_cams_and_weather", "Open-Meteo CAMS")
        .replace("cpcb_historical_replay", "XKDR CPCB");
    }

    renderPollGrid(document.getElementById("curr-pollutants-grid"), inst.pollutants || {}, inst.dominant_pollutant);

    // Tomorrow Predicted Gauge, Expected Change Spine & Uncertainty
    let predPoint = null;
    const deltaPill = document.getElementById("tt-delta-pill");
    const deltaArrow = document.getElementById("tt-delta-arrow");
    const deltaVal = document.getElementById("tt-delta-val");
    const catShift = document.getElementById("tt-cat-shift");
    const issuedShort = (data.forecast_issued_at_ist || data.forecast_issued_at || cutoffShort || "--").slice(0, 16).replace("T", " ");

    if (!data.available) {
      if (errBar && errTxt) {
        errBar.removeAttribute("hidden");
        const why = (data.data_quality && data.data_quality.status_note) || data.mode_explanation || "insufficient or unavailable validated telemetry";
        errTxt.textContent = `Tomorrow forecast unavailable for ${city}: ${why} (No fabricated fallback; switch to Historical Replay for archived data.)`;
      }
      document.getElementById("fcst-target-date").textContent = `Target: ${data.target_date || "--"}`;
      renderArcGauge("pred-aqi-arc", "pred-aqi-progress", "pred-cat-text", null, "Unavailable", true);
      document.getElementById("pred-interval-text").textContent = "Refused — insufficient data";
      document.getElementById("pred-hr-prob").textContent = "--";
      document.getElementById("fcst-dom-short").textContent = "--";
      document.getElementById("fcst-issued-short").textContent = issuedShort;
      document.getElementById("pred-model-short").textContent = "None";
      document.getElementById("pred-thresh-note").textContent = "No fallback";
      if (deltaPill) deltaPill.className = "delta-pill tone-flat";
      if (deltaArrow) deltaArrow.textContent = "—";
      if (deltaVal) deltaVal.textContent = "N/A";
      if (catShift) catShift.textContent = "Prediction unavailable";
      renderRangeBar(document.getElementById("pred-range-bar"), null, null, null);
      renderPollGrid(document.getElementById("fcst-pollutants-grid"), {}, null);
      document.getElementById("fcst-dom-pollutant").textContent = "Cannot identify tomorrow dominant pollutant.";
      document.getElementById("shap-summary-text").textContent = "SHAP explanation unavailable without valid prediction.";
      C.clear(document.getElementById("shap-local-list"));
    } else {
      if (errBar) errBar.setAttribute("hidden", "");
      const iv = data.prediction_interval || {};
      const pf = data.pollutant_forecasts || {};
      predPoint = { date: data.target_date, val: data.predicted_aqi, low: iv.low ?? null, high: iv.high ?? null };
      document.getElementById("fcst-target-date").textContent = `Target: ${data.target_date}`;
      renderArcGauge("pred-aqi-arc", "pred-aqi-progress", "pred-cat-text", data.predicted_aqi, data.cpcb_category.category, true);
      document.getElementById("pred-interval-text").textContent = `${iv.coverage_pct}% Conformal: ${iv.low} – ${iv.high}`;
      renderRangeBar(document.getElementById("pred-range-bar"), data.predicted_aqi, iv.low, iv.high);
      document.getElementById("pred-hr-prob").textContent = `${data.probabilities.high}%`;
      document.getElementById("fcst-dom-short").textContent = pf.predicted_dominant_pollutant ? fmtPollLabel(pf.predicted_dominant_pollutant) : "N/A";
      document.getElementById("fcst-issued-short").textContent = issuedShort;
      document.getElementById("pred-model-short").textContent = (data.model_version || "V3.8.1").replace("airseva-", "");
      document.getElementById("pred-thresh-note").textContent = `${data.threshold_profile} (t=${data.high_risk_threshold})`;

      const hasCur = inst.aqi !== null && inst.aqi !== undefined && isFinite(Number(inst.aqi));
      if (hasCur) {
        const diff = Number(data.predicted_aqi) - Number(inst.aqi);
        const sign = diff > 0 ? "+" : "";
        if (deltaVal) deltaVal.textContent = `${sign}${diff.toFixed(1)} AQI`;
        if (diff <= -5) {
          if (deltaPill) deltaPill.className = "delta-pill tone-better";
          if (deltaArrow) deltaArrow.textContent = "↓";
        } else if (diff >= 5) {
          if (deltaPill) deltaPill.className = "delta-pill tone-worse";
          if (deltaArrow) deltaArrow.textContent = "↑";
        } else {
          if (deltaPill) deltaPill.className = "delta-pill tone-flat";
          if (deltaArrow) deltaArrow.textContent = "→";
        }
        const c1 = inst.category || "--";
        const c2 = data.cpcb_category.category || "--";
        if (catShift) catShift.textContent = c1 === c2 ? `Remains ${c2}` : `${c1} → ${c2}`;
      } else {
        if (deltaPill) deltaPill.className = "delta-pill tone-flat";
        if (deltaArrow) deltaArrow.textContent = "→";
        if (deltaVal) deltaVal.textContent = "—";
        if (catShift) catShift.textContent = "Today unavailable";
      }

      renderPollGrid(document.getElementById("fcst-pollutants-grid"), pf.concentrations || {}, pf.predicted_dominant_pollutant);
      document.getElementById("fcst-dom-pollutant").textContent =
        `Predicted Dominant Pollutant: ${pf.predicted_dominant_pollutant || "None"} (${pf.basis || ""})`;

      const sh = data.shap_explanation || {};
      document.getElementById("shap-summary-text").textContent = sh.natural_language_summary || "";
      const shapList = document.getElementById("shap-local-list");
      C.clear(shapList);
      const contribs = sh.top_contributions || [];
      const maxAbs = Math.max(1, ...contribs.map((x) => Math.abs(Number(x.shap_contribution_aqi || 0))));
      contribs.forEach((item) => {
        const row = C.el("div", `shap-item ${item.direction}`);
        row.appendChild(C.el("span", "", `${item.feature} = ${item.feature_value}`));
        const mini = C.svgEl("svg", { viewBox: "0 0 100 8", preserveAspectRatio: "none", class: "shap-mini-svg" });
        const pct = Math.max(3, (Math.abs(Number(item.shap_contribution_aqi || 0)) / maxAbs) * 100);
        mini.appendChild(C.svgEl("rect", { x: 0, y: 0, width: pct.toFixed(1), height: 8, rx: 3, class: item.direction === "increases_aqi" ? "chart-bar-red" : "chart-bar-green" }));
        row.appendChild(mini);
        const sign = item.shap_contribution_aqi >= 0 ? "+" : "";
        row.appendChild(C.el("span", "shap-val", `${sign}${item.shap_contribution_aqi} AQI`));
        shapList.appendChild(row);
      });
    }

    renderRecentAndBridgeSvg(data.recent_trends || [], predPoint);

    // 7-Day outlook
    const alt = data.alternative_day || {};
    document.getElementById("dash-alt-day").textContent = alt.message || "Alternative day outlook unavailable.";
    renderWeeklyBandSvg(data.weekly_forecasts || []);
    const wkEl = document.getElementById("dash-weekly-grid");
    C.clear(wkEl);
    (data.weekly_forecasts || []).forEach((w) => {
      const card = C.el("div", "horizon-tile");
      card.appendChild(C.el("span", "hz-day", `${w.weekday.slice(0, 3)} ${w.target_date.slice(5)}`));
      card.appendChild(C.el("strong", "hz-aqi", w.predicted_aqi));
      const iv = w.prediction_interval || {};
      card.appendChild(C.el("small", "", `${iv.low ?? "--"}–${iv.high ?? "--"}`));
      card.appendChild(C.el("small", "hz-cat", `${w.cpcb_category}${w.validated_enabled ? "" : " (Low Skill)"}`));
      wkEl.appendChild(card);
    });

    // Advisory Card + 4-Step Risk Level Meter + Sync Mode/Activity Controls
    const adv = data.advisory || {};
    const canonAdv = data.canonical_advisory || {};
    const canonRec = canonAdv.recommendation || {};
    const cKey = canonRec.tone || adv.color_key || "grey";
    document.getElementById("advisory-card").dataset.color = cKey;
    const badge = document.getElementById("adv-rec-badge");
    badge.className = `rec-badge rec-${cKey}`;
    badge.textContent = canonRec.friendly_label || canonRec.label || adv.recommendation || "Insufficient information to recommend.";
    const riskMeter = document.getElementById("adv-risk-meter");
    const riskLabel = document.getElementById("adv-risk-label");
    const levelMap = { green: ["low", "Low"], yellow: ["moderate", "Moderate"], orange: ["elevated", "Elevated"], red: ["high", "High"], grey: ["unknown", "Uncertain"] };
    const [lvlKey, lvlTxt] = levelMap[cKey] || levelMap.grey;
    if (riskMeter) riskMeter.dataset.level = lvlKey;
    if (riskLabel) riskLabel.textContent = lvlTxt;
    const provTag = canonAdv.provisional_pollution_only ? " • PROVISIONAL (weather unavailable/pending)" : "";
    document.getElementById("adv-profile-pill").textContent =
      `${adv.health_profile || ""} • ${adv.activity || ""} (${adv.duration_minutes || 30}m, ${adv.intensity || ""})${canonAdv.decision_drivers?.primary_driver ? " • Driver: " + String(canonAdv.decision_drivers.primary_driver).replace(/_/g, " ") : ""}${provTag}`;
    document.getElementById("adv-reason-text").textContent = canonAdv.why_concerning || adv.reason || "";
    document.getElementById("adv-pollutant-note").textContent = adv.pollutant_explanation || "";
    document.getElementById("adv-vulnerability-note").textContent = adv.personalized_vulnerability || "";
    document.getElementById("adv-reconciliation-note").textContent = adv.reconciliation_note || "";
    C.populateBullets(document.getElementById("adv-effects-list"), adv.potential_health_effects || []);
    C.populateBullets(document.getElementById("adv-precautions-list"), adv.precautions || []);
    document.getElementById("adv-disclaimer").textContent = `${canonAdv.safety_boundary ? canonAdv.safety_boundary + " " : ""}${adv.medical_disclaimer || ""}`.trim();
    syncAdvisoryControls();

    // Populate "Explain My Recommendation" expandable panel (ML SHAP vs Rule-Based)
    const expRoot = document.getElementById("adv-explain-body");
    if (expRoot && data.explanation_breakdown) {
      renderExplainBreakdown(expRoot, data.explanation_breakdown);
    }

    // Update printable report & CSV export links on Dashboard
    const repQs = new URLSearchParams({
      city: data.city || state.selectedCity,
      mode: state.mode,
      health_profile: document.getElementById("dash-profile")?.value || "healthy_adult",
      activity: document.getElementById("dash-activity")?.value || "general_outdoor",
      duration: document.getElementById("dash-duration")?.value || "30",
      intensity: document.getElementById("dash-intensity")?.value || "",
    }).toString();
    const pLink = document.getElementById("dash-report-print");
    const cLink = document.getElementById("dash-report-csv");
    if (pLink) pLink.href = `/report/print?${repQs}`;
    if (cLink) cLink.href = `/api/report/export.csv?${repQs}`;

    renderSelectedOrbs();
  }

  function renderExplainBreakdown(container, exp) {
    C.clear(container);
    const ml = (exp && exp.ml_forecast_explanation) || {};
    const rl = (exp && exp.rule_based_advisory_explanation) || {};
    const grid = C.el("div", "explain-split");

    const mlBox = C.el("div", "explain-col");
    mlBox.appendChild(C.el("h4", "", "A. ML Forecast Explanation (Statistical Model)"));
    const mlList = C.el("ul", "bullet-list compact");
    mlList.appendChild(C.el("li", "", `Model: ${ml.model_version || "--"} (${ml.forecast_horizon || "day_plus_1"}, issued ${String(ml.issued_at_ist || "--").slice(0, 16)})`));
    mlList.appendChild(C.el("li", "", `Predicted AQI: ${ml.predicted_aqi ?? "--"} (High-Risk prob: ${ml.high_risk_prob_pct ?? "--"}%)`));
    mlList.appendChild(C.el("li", "", ml.interval_note || "Interval unavailable."));
    if (ml.feature_parity && ml.feature_parity.expected) {
      mlList.appendChild(C.el("li", "", `Input feature parity: ${ml.feature_parity.present ?? "--"} / ${ml.feature_parity.expected} (${ml.feature_parity.coverage_pct ?? "--"}%)`));
    }
    if (ml.shap_summary) mlList.appendChild(C.el("li", "", `TreeSHAP: ${ml.shap_summary}`));
    mlBox.appendChild(mlList);
    if (Array.isArray(ml.top_shap_drivers) && ml.top_shap_drivers.length) {
      const chipRow = C.el("div", "explain-chips");
      ml.top_shap_drivers.forEach((d) => {
        const sgn = Number(d.shap_contribution_aqi) >= 0 ? "+" : "";
        chipRow.appendChild(C.el("span", "tag-pill", `${d.feature}: ${sgn}${d.shap_contribution_aqi}`));
      });
      mlBox.appendChild(chipRow);
    }

    const rlBox = C.el("div", "explain-col");
    rlBox.appendChild(C.el("h4", "", "B. Rule-Based Advisory Explanation (Deterministic Policy)"));
    const rlList = C.el("ul", "bullet-list compact");
    rlList.appendChild(C.el("li", "", `Decision: ${rl.action_label || rl.recommendation || "--"} (${rl.recommendation || "--"})`));
    rlList.appendChild(C.el("li", "", `AQI Band: ${rl.aqi_severity_band || "--"} • Dominant pollutant: ${rl.dominant_pollutant || "Unconfirmed"}`));
    rlList.appendChild(C.el("li", "", `Activity inputs: ${rl.activity || "--"}, ${rl.duration_minutes ?? "--"} min, ${rl.intensity || "--"} intensity`));
    rlList.appendChild(C.el("li", "", `Health profile: ${rl.health_profile || "--"}`));
    rlList.appendChild(C.el("li", "", rl.uncertainty_crosses_threshold ? `Uncertainty crosses CPCB threshold(s): ${(rl.crossed_thresholds || []).join(", ")}` : "Prediction interval stays within primary CPCB threshold band."));
    rlList.appendChild(C.el("li", "", `Source reliability: ${rl.source_reliability || "--"} • Freshness: ${rl.data_freshness || "--"}`));
    rlList.appendChild(C.el("li", "", rl.reconciliation_note || rl.policy_basis || ""));
    rlBox.appendChild(rlList);

    grid.appendChild(mlBox);
    grid.appendChild(rlBox);
    container.appendChild(grid);
  }

  async function refreshSeparateWindows(preloaded2300) {
    const city = state.selectedCity;
    const mode = state.mode;
    const reqId = ++state.winReqSeq;
    if (state.winAbort) state.winAbort.abort();
    state.winAbort = new AbortController();
    const signal = state.winAbort.signal;

    const urls = [
      { id: "0600", url: `/api/forecast/morning?city=${encodeURIComponent(city)}&mode=${mode}` },
      { id: "1200", url: `/api/forecast/intraday?city=${encodeURIComponent(city)}&mode=${mode}` },
    ];
    if (!preloaded2300) {
      urls.unshift({ id: "2300", url: `/api/forecast/tomorrow?city=${encodeURIComponent(city)}&mode=${mode}` });
    }
    urls.forEach((w) => {
      const m = document.getElementById(`win-${w.id}-meta`);
      if (m) m.textContent = `Refreshing ${city} (${mode})…`;
    });

    const settled = await Promise.all(urls.map(async (w) => {
      try {
        const resp = await fetch(w.url, { signal });
        return { id: w.id, ok: true, data: await resp.json() };
      } catch (err) {
        if (err && err.name === "AbortError") return { id: w.id, aborted: true };
        return { id: w.id, ok: false, error: err.message };
      }
    }));
    if (preloaded2300) settled.unshift({ id: "2300", ok: true, data: preloaded2300 });

    if (reqId !== state.winReqSeq) return;
    settled.forEach((res) => {
      if (res.aborted) return;
      const aqiEl = document.getElementById(`win-${res.id}-aqi`);
      const metaEl = document.getElementById(`win-${res.id}-meta`);
      if (!res.ok) {
        if (metaEl) metaEl.textContent = `Request failed: ${res.error}`;
        return;
      }
      const j = res.data;
      const isUnexecWindow = (j.model_executed === false && j.feature_contract_audit);
      const refFc = j.reference_next_day_forecast || {};
      if (aqiEl) {
        if (!j.available) aqiEl.textContent = "Unavailable";
        else if (isUnexecWindow) aqiEl.textContent = "Parity Unmet";
        else aqiEl.textContent = `${j.predicted_aqi} AQI`;
      }
      const iv = (isUnexecWindow ? refFc.prediction_interval : j.prediction_interval) || {};
      const audit = j.v39_clean_service_audit || null;
      if (metaEl) {
        if (!j.available) {
          metaEl.textContent = "Insufficient/unavailable telemetry — zero fallback.";
        } else if (isUnexecWindow) {
          const fc = j.feature_contract_audit;
          const refTxt = refFc.predicted_aqi != null ? ` • 23:00 Ref: ${refFc.predicted_aqi} AQI` : "";
          metaEl.textContent = `${fc.model_label} not run live (${fc.present_features}/${fc.expected_features} feats, ${fc.coverage_pct}%)${refTxt}`;
        } else {
          const modelNote = audit && audit.version ? `Clean Audit: ${audit.version} (${audit.features_count}f)` : `Model: ${j.model_version || ""}`;
          metaEl.textContent = `Target: ${j.target_date} • 80% [${iv.low}–${iv.high}] • ${modelNote} • Mode: ${mode}`;
        }
      }
    });
  }

  async function refreshDashboard() {
    const city = document.getElementById("dash-city").value;
    state.selectedCity = city;
    state.mode = document.getElementById("dash-mode").value;
    const prof = document.getElementById("dash-profile").value;
    const act = document.getElementById("dash-activity").value;
    const dur = document.getElementById("dash-duration").value || 30;
    const inten = document.getElementById("dash-intensity").value;

    const params = new URLSearchParams({ city, mode: state.mode, health_profile: prof, activity: act, duration: dur });
    if (inten) params.set("intensity", inten);

    renderMapHubs();
    const reqId = ++state.dashReqSeq;
    if (state.dashAbort) state.dashAbort.abort();
    state.dashAbort = new AbortController();
    document.getElementById("dash-status-text").textContent = `Fetching forecast for ${city} (${state.mode})…`;
    const tb = document.getElementById("topbar-refresh-label");
    if (tb) tb.textContent = "Loading…";

    try {
      const resp = await fetch(`/api/forecast/tomorrow?${params.toString()}`, { signal: state.dashAbort.signal });
      const data = await resp.json();
      if (reqId !== state.dashReqSeq) return;
      renderForecastDeck(data);
      if (tb) tb.textContent = state.mode === "replay" ? "Archive Replay" : (data.available ? "Live Synced" : "Unavailable");
      refreshSeparateWindows(data);
      loadShadowStatus();
    } catch (err) {
      if (err && err.name === "AbortError") return;
      if (reqId !== state.dashReqSeq) return;
      document.getElementById("dash-status-text").textContent = "Request failed";
      if (tb) tb.textContent = "Unavailable";
      const errBar = document.getElementById("tt-error-bar");
      const errTxt = document.getElementById("tt-error-text");
      if (errBar && errTxt) {
        errBar.removeAttribute("hidden");
        errTxt.textContent = `Unable to load forecast for ${city}: ${err.message}. No fallback values displayed.`;
      }
    }
  }

  async function loadShadowStatus() {
    const el = document.getElementById("shadow-challenger-text");
    if (!el) return;
    try {
      const r = await fetch("/api/prospective/comparison");
      if (!r.ok) { el.textContent = "V3.12 Residual shadow log unavailable."; return; }
      const j = await r.json();
      const sc = j.shadow_counts || {};
      const row = (j.recent_shadow_sample || []).find((x) => x.city === state.selectedCity);
      if (row) {
        el.textContent = `Shadow only (not active): V3.8.1 ${row.v381_pred_aqi} vs V3.12 ${row.v312_pred_aqi} for ${row.target_date_ist} (${row.parity_status}; ${sc.verified_live_pairs || 0}/${sc.pending_pairs || 0} live verified).`;
      } else {
        el.textContent = `Shadow challenger V3.12 frozen (${sc.verified_live_pairs || 0} live verified / ${sc.pending_pairs || 0} pending across hubs).`;
      }
    } catch (err) {
      el.textContent = "V3.12 Residual shadow status unavailable.";
    }
  }

  function syncAdvisoryControls() {
    const profSel = document.getElementById("dash-profile");
    const actSel = document.getElementById("dash-activity");
    const isSensitive = profSel && profSel.value !== "healthy_adult";
    document.getElementById("adv-mode-general")?.setAttribute("aria-pressed", isSensitive ? "false" : "true");
    document.getElementById("adv-mode-sensitive")?.setAttribute("aria-pressed", isSensitive ? "true" : "false");
    const curAct = actSel ? actSel.value : "general_outdoor";
    document.querySelectorAll("[data-activity]").forEach((btn) => {
      btn.setAttribute("aria-pressed", btn.getAttribute("data-activity") === curAct ? "true" : "false");
    });
  }

  function wireAdvisoryControls() {
    const profSel = document.getElementById("dash-profile");
    const actSel = document.getElementById("dash-activity");
    const detailsEl = document.getElementById("adv-tune-details");

    document.getElementById("adv-mode-general")?.addEventListener("click", () => {
      if (profSel) profSel.value = "healthy_adult";
      syncAdvisoryControls();
      refreshDashboard();
    });
    document.getElementById("adv-mode-sensitive")?.addEventListener("click", () => {
      if (profSel && profSel.value === "healthy_adult") profSel.value = "asthma";
      if (detailsEl) detailsEl.open = true;
      syncAdvisoryControls();
      refreshDashboard();
    });
    document.querySelectorAll("[data-activity]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (actSel) actSel.value = btn.getAttribute("data-activity");
        syncAdvisoryControls();
        refreshDashboard();
      });
    });
    document.getElementById("tt-retry-btn")?.addEventListener("click", refreshDashboard);
  }

  async function loadMapSnapshot(mode) {
    const effMode = mode === "replay" ? "replay" : "live";
    const seq = ++state.snapReqSeq;
    try {
      const r = await fetch(`/api/map/snapshot?mode=${encodeURIComponent(effMode)}`);
      const j = await r.json();
      if (seq !== state.snapReqSeq) return;
      state.snapshot = j;
      const counter = document.getElementById("map-hub-counter");
      if (counter) {
        counter.textContent = `${j.available_hubs}/${j.total_hubs} hubs ${effMode === "replay" ? "archived" : "live"} • Updated ${(j.latest_timestamp_ist || "N/A").slice(0, 16).replace("T", " ")}`;
      }
      renderMapHubs();
    } catch (err) {
      const counter = document.getElementById("map-hub-counter");
      if (counter) counter.textContent = `Map snapshot unavailable: ${err.message}`;
    }
  }

  function selectCityFromMap(city) {
    const reg = (state.locations && state.locations.registry) || {};
    const info = reg[city];
    if (!info) return;
    const citySel = document.getElementById("dash-city");
    if (citySel && citySel._asCombo) {
      citySel._asCombo.selectCity(city, false);
    } else {
      const stateSel = document.getElementById("dash-state");
      if (stateSel && stateSel.value !== info.state) {
        stateSel.value = info.state;
        stateSel.dispatchEvent(new Event("change", { bubbles: false }));
      }
      if (citySel) citySel.value = city;
    }
    state.selectedCity = city;
    refreshDashboard();
  }

  async function runCityComparison() {
    const mode = document.getElementById("dash-mode").value;
    const active = Array.from(document.querySelectorAll("[data-cmp-city][aria-pressed='true']")).map((b) => b.getAttribute("data-cmp-city"));
    const tbody = document.getElementById("compare-table-body");
    const svgWrap = document.getElementById("compare-svg-wrap");
    if (!active.length) {
      C.clear(tbody);
      const tr = C.el("tr");
      const td = C.el("td", "muted-note", "Select at least 1 city above.");
      td.colSpan = 8;
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }
    C.clear(tbody);
    const lTr = C.el("tr");
    const lTd = C.el("td", "muted-note", `Fetching ${active.length} cities (${mode} mode)…`);
    lTd.colSpan = 8;
    lTr.appendChild(lTd);
    tbody.appendChild(lTr);

    const results = await Promise.all(active.map(async (city) => {
      try {
        const r = await fetch(`/api/forecast/tomorrow?city=${encodeURIComponent(city)}&mode=${mode}`);
        return await r.json();
      } catch (err) {
        return { city, available: false, error: err.message };
      }
    }));

    C.clear(tbody);
    const valid = [];
    results.forEach((d) => {
      const tr = C.el("tr");
      tr.appendChild(C.el("th", "", d.city || "--"));
      tr.appendChild(C.el("td", "", d.observation_type || d.data_source || "unavailable"));
      tr.appendChild(C.el("td", "", d.target_date || "--"));
      tr.appendChild(C.el("td", "", d.forecast_issued_at_ist || d.latest_observation_timestamp || "--"));
      tr.appendChild(C.el("td", "", d.available ? `${d.predicted_aqi}` : "Unavailable"));
      const iv = d.prediction_interval || {};
      tr.appendChild(C.el("td", "", d.available ? `${iv.low}–${iv.high}` : "--"));
      tr.appendChild(C.el("td", "", d.available && d.pollutant_forecasts ? (d.pollutant_forecasts.predicted_dominant_pollutant || "--") : "--"));
      tr.appendChild(C.el("td", "", d.available && d.cpcb_category ? d.cpcb_category.category : "--"));
      tbody.appendChild(tr);
      if (d.available && isFinite(Number(d.predicted_aqi))) valid.push(d);
    });

    C.clear(svgWrap);
    if (!valid.length) {
      svgWrap.appendChild(C.el("p", "muted-note", "No valid forecasts returned for selected cities."));
      return;
    }
    const maxY = Math.max(200, Math.ceil(Math.max(...valid.map((d) => Number((d.prediction_interval && d.prediction_interval.high) || d.predicted_aqi))) / 50) * 50);
    const W = 680, H = 195, ml = 42, mr = 16, mt = 24, mb = 32;
    const iw = W - ml - mr, ih = H - mt - mb;
    const sy = (v) => mt + ih - (Math.max(0, Math.min(maxY, Number(v))) / maxY) * ih;
    const slot = iw / valid.length;
    const svg = C.svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "dash-svg", role: "img", "aria-label": "Supported city AQI comparison bar chart" });
    [0, Math.round(maxY / 2), maxY].forEach((t) => {
      svg.appendChild(C.svgEl("line", { x1: ml, y1: sy(t), x2: W - mr, y2: sy(t), class: "chart-grid-line" }));
      svg.appendChild(C.svgEl("text", { x: ml - 6, y: sy(t) + 3, "text-anchor": "end", class: "chart-tick" }, t));
    });
    if (maxY >= 300) {
      svg.appendChild(C.svgEl("line", { x1: ml, y1: sy(300), x2: W - mr, y2: sy(300), class: "chart-ref-line" }));
    }
    valid.forEach((d, i) => {
      const bw = Math.min(64, slot * 0.52);
      const bx = ml + i * slot + (slot - bw) / 2;
      const val = Number(d.predicted_aqi);
      svg.appendChild(C.svgEl("rect", { x: bx, y: sy(val), width: bw, height: mt + ih - sy(val), rx: 4, class: "chart-bar-teal" }));
      const iv = d.prediction_interval || {};
      let labelTopY = sy(val);
      if (iv.low !== undefined && iv.high !== undefined) {
        const cx = bx + bw / 2;
        const yLo = sy(iv.low);
        const yHi = sy(iv.high);
        svg.appendChild(C.svgEl("line", { x1: cx, y1: yLo, x2: cx, y2: yHi, class: "chart-err-whisker" }));
        svg.appendChild(C.svgEl("line", { x1: cx - 5, y1: yLo, x2: cx + 5, y2: yLo, class: "chart-err-whisker" }));
        svg.appendChild(C.svgEl("line", { x1: cx - 5, y1: yHi, x2: cx + 5, y2: yHi, class: "chart-err-whisker" }));
        labelTopY = Math.min(labelTopY, yHi);
      }
      svg.appendChild(C.svgEl("text", { x: bx + bw / 2, y: Math.max(12, labelTopY - 7), "text-anchor": "middle", class: "chart-tick" }, val));
      svg.appendChild(C.svgEl("text", { x: bx + bw / 2, y: H - 10, "text-anchor": "middle", class: "chart-tick" }, d.city));
    });
    svgWrap.appendChild(svg);
  }

  function wireForecastTabs() {
    const tabMap = [
      ["tab-recent", "panel-recent"],
      ["tab-week", "panel-week"],
      ["tab-drivers", "panel-drivers"],
    ];
    const activate = (activeTabId) => {
      tabMap.forEach(([tid, pid]) => {
        const tab = document.getElementById(tid);
        const panel = document.getElementById(pid);
        const isSel = tid === activeTabId;
        if (tab) {
          tab.setAttribute("aria-selected", isSel ? "true" : "false");
          if (isSel) tab.scrollIntoView({ block: "nearest", inline: "nearest" });
        }
        if (panel) {
          if (isSel) {
            panel.removeAttribute("hidden");
            panel.setAttribute("tabindex", "0");
          } else {
            panel.setAttribute("hidden", "until-found");
            panel.removeAttribute("tabindex");
          }
        }
      });
    };
    tabMap.forEach(([tid, pid], idx) => {
      const tab = document.getElementById(tid);
      const panel = document.getElementById(pid);
      if (tab) {
        tab.addEventListener("click", () => activate(tid));
        tab.addEventListener("keydown", (ev) => {
          if (ev.key === "ArrowRight") {
            const next = tabMap[(idx + 1) % tabMap.length][0];
            activate(next);
            document.getElementById(next)?.focus();
          } else if (ev.key === "ArrowLeft") {
            const prev = tabMap[(idx - 1 + tabMap.length) % tabMap.length][0];
            activate(prev);
            document.getElementById(prev)?.focus();
          }
        });
      }
      if (panel) {
        panel.addEventListener("beforematch", () => activate(tid));
      }
    });
  }

  function wireMapInteractions() {
    const svg = document.getElementById("india-map-svg");
    const mapCard = document.querySelector(".bento-map-card");
    if (!svg) return;

    function clampPan() {
      const limX = Math.max(120, 360 * state.zoom);
      const limY = Math.max(100, 290 * state.zoom);
      state.panX = Math.max(-limX, Math.min(limX, state.panX));
      state.panY = Math.max(-limY, Math.min(limY, state.panY));
    }

    // Standard cross-browser Pointer Events drag-to-pan + 2-finger touch pinch-to-zoom
    svg.addEventListener("pointerdown", (ev) => {
      if (ev.target.closest(".hub-group, .orb-node, .hub-cluster")) return;
      state.activePointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
      svg.setPointerCapture(ev.pointerId);
      if (state.activePointers.size === 2) {
        const pts = Array.from(state.activePointers.values());
        state.pinchStartDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y) || 1;
        state.pinchStartZoom = state.zoom;
        state.dragging = false;
      } else if (state.activePointers.size === 1) {
        state.dragging = true;
        state.dragStart = { x: ev.clientX, y: ev.clientY, px: state.panX, py: state.panY };
        svg.classList.add("is-panning");
      }
    });
    svg.addEventListener("pointermove", (ev) => {
      if (!state.activePointers.has(ev.pointerId)) return;
      state.activePointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
      if (state.activePointers.size === 2) {
        const pts = Array.from(state.activePointers.values());
        const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y) || 1;
        state.zoom = Math.max(0.95, Math.min(4.2, state.pinchStartZoom * (dist / state.pinchStartDist)));
        if (state.zoom <= 1.02) { state.panX = 0; state.panY = 0; }
        clampPan();
        applyMapTransform();
        renderMapHubs();
        return;
      }
      if (!state.dragging || !state.dragStart) return;
      const rect = svg.getBoundingClientRect();
      const kx = MAP_W / Math.max(1, rect.width);
      const ky = MAP_H / Math.max(1, rect.height);
      state.panX = state.dragStart.px + (ev.clientX - state.dragStart.x) * kx;
      state.panY = state.dragStart.py + (ev.clientY - state.dragStart.y) * ky;
      clampPan();
      applyMapTransform();
    });
    const endDrag = (ev) => {
      state.activePointers.delete(ev.pointerId);
      if (state.activePointers.size < 2) state.pinchStartDist = 0;
      if (state.activePointers.size === 0) {
        state.dragging = false;
        state.dragStart = null;
        svg.classList.remove("is-panning");
      }
    };
    svg.addEventListener("pointerup", endDrag);
    svg.addEventListener("pointercancel", endDrag);

    // Smooth wheel zoom when holding Ctrl/Cmd (trackpad pinch), fullscreen, or already zoomed in
    svg.addEventListener("wheel", (ev) => {
      if (!(ev.ctrlKey || ev.metaKey || state.isFullscreen || state.zoom > 1.02)) return;
      ev.preventDefault();
      const factor = Math.exp(-ev.deltaY * 0.0022);
      state.zoom = Math.max(0.95, Math.min(4.2, state.zoom * factor));
      if (state.zoom <= 1.02) { state.panX = 0; state.panY = 0; }
      clampPan();
      applyMapTransform();
      renderMapHubs();
    }, { passive: false });

    document.getElementById("map-zoom-in")?.addEventListener("click", () => {
      state.zoom = Math.min(4.2, state.zoom * 1.28);
      clampPan();
      applyMapTransform();
      renderMapHubs();
    });
    document.getElementById("map-zoom-out")?.addEventListener("click", () => {
      state.zoom = Math.max(0.95, state.zoom / 1.28);
      if (state.zoom <= 1.02) { state.panX = 0; state.panY = 0; }
      applyMapTransform();
      renderMapHubs();
    });
    document.getElementById("map-zoom-reset")?.addEventListener("click", () => {
      resetMapView();
      renderMapHubs();
    });

    // Fullscreen mode with CSS fallback if Fullscreen API blocked
    const fsBtn = document.getElementById("map-fs-btn");
    const syncFsUi = () => {
      const active = document.fullscreenElement === mapCard || Boolean(mapCard && mapCard.classList.contains("is-fs-fallback"));
      state.isFullscreen = active;
      if (fsBtn) {
        fsBtn.setAttribute("aria-pressed", active ? "true" : "false");
        fsBtn.setAttribute("aria-label", active ? "Exit fullscreen map" : "Fullscreen map");
        fsBtn.title = active ? "Exit fullscreen (Esc)" : "Fullscreen map";
      }
    };
    fsBtn?.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      if (!mapCard) return;
      const inFs = document.fullscreenElement === mapCard || mapCard.classList.contains("is-fs-fallback");
      if (inFs) {
        if (document.fullscreenElement === mapCard && document.exitFullscreen) {
          try { await Promise.race([document.exitFullscreen(), new Promise((r) => setTimeout(r, 200))]); } catch (e) {}
        }
        mapCard.classList.remove("is-fs-fallback");
      } else if (document.fullscreenEnabled && mapCard.requestFullscreen) {
        try {
          await Promise.race([
            mapCard.requestFullscreen(),
            new Promise((_, rej) => setTimeout(() => rej(new Error("fs-timeout")), 220)),
          ]);
        } catch (e) {
          mapCard.classList.add("is-fs-fallback");
        }
        if (document.fullscreenElement !== mapCard) {
          mapCard.classList.add("is-fs-fallback");
        }
      } else {
        mapCard.classList.add("is-fs-fallback");
      }
      syncFsUi();
    });
    document.addEventListener("fullscreenchange", syncFsUi);
    window.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && mapCard && mapCard.classList.contains("is-fs-fallback")) {
        ev.preventDefault();
        mapCard.classList.remove("is-fs-fallback");
        syncFsUi();
      }
    }, true);

    // Observed vs Forecast mode toggle on map chrome
    const obsBtn = document.getElementById("map-layer-obs");
    const fcstBtn = document.getElementById("map-layer-fcst");
    const setLayer = (mode) => {
      state.mapLayerMode = mode;
      if (obsBtn) obsBtn.setAttribute("aria-pressed", mode === "observed" ? "true" : "false");
      if (fcstBtn) fcstBtn.setAttribute("aria-pressed", mode === "forecast" ? "true" : "false");
      const counter = document.getElementById("map-hub-counter");
      if (counter && mode === "forecast") {
        const hubs = (state.snapshot && state.snapshot.hubs) || {};
        const nFc = Object.values(hubs).filter((h) => h.forecast && h.forecast.predicted_aqi != null).length;
        counter.textContent = `${nFc}/${Object.keys(hubs).length} hubs have logged +1d forecast`;
      } else if (counter && mode === "observed" && state.snapshot) {
        counter.textContent = `${state.snapshot.available_hubs}/${state.snapshot.total_hubs} hubs ${state.mode === "replay" ? "archived" : "live"}`;
      }
      renderMapHubs();
      document.dispatchEvent(new CustomEvent("airseva:map-layer-change", { detail: { mode } }));
    };
    obsBtn?.addEventListener("click", () => {
      state.playbackFrame = null;
      setLayer("observed");
    });
    fcstBtn?.addEventListener("click", () => {
      state.playbackFrame = null;
      setLayer("forecast");
    });

    // Export lightweight map control API for map_playback.js (zero duplication)
    window.AirSevaMapAPI = {
      setPlaybackFrame(frame) {
        state.playbackFrame = frame;
        state.mapLayerMode = "playback";
        if (obsBtn) obsBtn.setAttribute("aria-pressed", "false");
        if (fcstBtn) fcstBtn.setAttribute("aria-pressed", "false");
        renderMapHubs();
      },
      clearPlaybackFrame() {
        state.playbackFrame = null;
        setLayer("observed");
      },
      selectCity: selectCityFromMap,
      getSelectedCity: () => state.selectedCity,
      renderMapHubs,
    };
    document.getElementById("map-search-go")?.addEventListener("click", () => {
      const citySel = document.getElementById("dash-city");
      const showInvalid = (bad) => {
        const errBar = document.getElementById("tt-error-bar");
        const errTxt = document.getElementById("tt-error-text");
        if (errBar && errTxt) {
          errBar.removeAttribute("hidden");
          errTxt.textContent = `"${bad}" is not one of the 27 supported AirSeva monitoring hubs yet. Choose a city from the dropdown or click a map pin.`;
        }
      };
      if (citySel && citySel._asCombo) {
        const res = citySel._asCombo.submitQuery(showInvalid);
        if (res && res.ok && res.city) {
          document.getElementById("tt-error-bar")?.setAttribute("hidden", "");
          state.selectedCity = res.city;
          focusCity(res.city, 1.5);
        }
        return;
      }
      focusCity(state.selectedCity, 1.5);
    });
  }

  function wireViewOptions() {
    const toggleBtn = document.getElementById("vo-toggle");
    const panel = document.getElementById("vo-panel");
    const setOpen = (open) => {
      if (!toggleBtn || !panel) return;
      toggleBtn.setAttribute("aria-expanded", open ? "true" : "false");
      if (open) panel.removeAttribute("hidden");
      else panel.setAttribute("hidden", "");
    };
    // Keep layers collapsed inside compact bento map card; user clicks Layers to open
    setOpen(false);
    toggleBtn?.addEventListener("click", () => {
      setOpen(toggleBtn.getAttribute("aria-expanded") !== "true");
    });

    const syncEye = (btn) => {
      const eye = btn.querySelector(".vo-eye");
      if (eye) eye.textContent = btn.getAttribute("aria-pressed") === "true" ? "●" : "○";
    };

    document.querySelectorAll("[data-orb-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.getAttribute("data-orb-toggle");
        const on = btn.getAttribute("aria-pressed") !== "true";
        btn.setAttribute("aria-pressed", on ? "true" : "false");
        if (on) state.activeOrbs.add(key);
        else state.activeOrbs.delete(key);
        syncEye(btn);
        renderSelectedOrbs();
      });
    });

    document.getElementById("vo-halo-toggle")?.addEventListener("click", (ev) => {
      const btn = ev.currentTarget;
      state.showHalos = !state.showHalos;
      btn.setAttribute("aria-pressed", state.showHalos ? "true" : "false");
      syncEye(btn);
      renderMapHubs();
    });
    document.getElementById("vo-labels-toggle")?.addEventListener("click", (ev) => {
      const btn = ev.currentTarget;
      state.showLabels = !state.showLabels;
      btn.setAttribute("aria-pressed", state.showLabels ? "true" : "false");
      syncEye(btn);
      renderMapHubs();
    });
    document.getElementById("map-metric-select")?.addEventListener("change", (ev) => {
      state.colorMetric = ev.target.value;
      renderMapHubs();
    });
    document.getElementById("dash-mode")?.addEventListener("change", async () => {
      const nextMode = document.getElementById("dash-mode").value;
      state.mode = nextMode;
      await loadMapSnapshot(nextMode);
      refreshDashboard();
    });
    document.getElementById("vo-reset-btn")?.addEventListener("click", () => {
      state.activeOrbs = new Set(DEFAULT_ORBS);
      state.showHalos = true;
      state.showLabels = true;
      state.colorMetric = "AQI";
      state.clusterEnabled = true;
      document.querySelectorAll("[data-orb-toggle]").forEach((btn) => {
        const on = DEFAULT_ORBS.has(btn.getAttribute("data-orb-toggle"));
        btn.setAttribute("aria-pressed", on ? "true" : "false");
        syncEye(btn);
      });
      ["vo-halo-toggle", "vo-labels-toggle"].forEach((id) => {
        const b = document.getElementById(id);
        if (b) { b.setAttribute("aria-pressed", "true"); syncEye(b); }
      });
      const metricSel = document.getElementById("map-metric-select");
      if (metricSel) metricSel.value = "AQI";
      resetMapView();
      renderMapHubs();
    });
    document.getElementById("vo-apply-btn")?.addEventListener("click", () => {
      renderMapHubs();
      if (window.innerWidth < 1060) setOpen(false);
    });
  }

  document.addEventListener("DOMContentLoaded", async () => {
    state.locations = C.parseLocations();
    if (!state.locations) return;

    const stateSel = document.getElementById("dash-state");
    const citySel = document.getElementById("dash-city");
    C.wireSearchableStateCity(state.locations, stateSel, citySel, "Delhi", () => {
      state.selectedCity = citySel.value;
      document.getElementById("bento-city-name").textContent = C.formatLocationHeading(state.locations, citySel.value);
      refreshDashboard();
    }, {
      compact: true,
      ariaLabel: "Search and select city",
      placeholder: "Search city…",
      onInvalid: (bad) => {
        const errBar = document.getElementById("tt-error-bar");
        const errTxt = document.getElementById("tt-error-text");
        if (errBar && errTxt) {
          errBar.removeAttribute("hidden");
          errTxt.textContent = `"${bad}" is not one of the 27 supported AirSeva monitoring hubs yet.`;
        }
      },
    });
    if (citySel && citySel.value) {
      state.selectedCity = citySel.value;
      document.getElementById("bento-city-name").textContent = C.formatLocationHeading(state.locations, citySel.value);
    }

    ["dash-profile", "dash-activity", "dash-duration", "dash-intensity"].forEach((id) => {
      document.getElementById(id)?.addEventListener("change", refreshDashboard);
    });

    document.getElementById("btn-refresh-windows")?.addEventListener("click", refreshSeparateWindows);
    document.querySelectorAll("[data-cmp-city]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cur = btn.getAttribute("aria-pressed") === "true";
        btn.setAttribute("aria-pressed", cur ? "false" : "true");
      });
    });
    document.getElementById("btn-run-compare")?.addEventListener("click", runCityComparison);

    wireForecastTabs();
    wireMapInteractions();
    wireViewOptions();
    wireAdvisoryControls();

    // Load offline India outline JSON (zero external CDN)
    try {
      const resp = await fetch("/static/data/india_outline.json");
      const json = await resp.json();
      state.outlineRings = json.rings || [];
    } catch (err) {
      state.outlineRings = [];
    }
    renderGraticuleAndLand();
    await loadMapSnapshot(state.mode === "replay" ? "replay" : "live");
    refreshDashboard();
  });
})();
