/**
 * AirSeva — Dynamic Human Risk Avatar Engine (Custom Editorial SVG).
 * Smoothly interpolates face color, rising red severity coverage, eyebrows,
 * eyes, and mouth purely from genuine backend 0–500 CPCB AQI data.
 *
 * Scientific & CSP safeguards:
 * - Zero fabricated medical/lung-damage percentages (labels % strictly as AQI scale share).
 * - Zero innerHTML and zero inline style attributes (strict CSP style-src 'self' safe).
 * - Advisory warnings beneath avatars come directly from backend advisory engine.
 */
(function () {
  "use strict";
  const C = window.AirSevaCommon;
  if (!C) return;

  const BANDS = [
    { max: 50, key: "good", label: "Good", base: "#065f46", mid: "#10b981", hi: "#34d399", ink: "#052e23" },
    { max: 100, key: "sat", label: "Satisfactory", base: "#3f6212", mid: "#84cc16", hi: "#a3e635", ink: "#1a2e05" },
    { max: 200, key: "mod", label: "Moderate", base: "#854d0e", mid: "#eab308", hi: "#facc15", ink: "#2f1b04" },
    { max: 300, key: "poor", label: "Poor", base: "#9a3412", mid: "#f97316", hi: "#fb923c", ink: "#381205" },
    { max: 400, key: "vpoor", label: "Very Poor", base: "#991b1b", mid: "#ef4444", hi: "#f87171", ink: "#350909" },
    { max: 500, key: "sev", label: "Severe", base: "#7f1d1d", mid: "#dc2626", hi: "#f43f5e", ink: "#2a050d" },
  ];

  const UNAVAIL = { key: "na", label: "Data Unavailable", base: "#334155", mid: "#64748b", hi: "#94a3b8", ink: "#0f172a" };

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }
  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function resolveBand(aqi) {
    if (aqi === null || aqi === undefined || Number.isNaN(Number(aqi))) return UNAVAIL;
    const v = clamp(Number(aqi), 0, 500);
    for (let i = 0; i < BANDS.length; i++) {
      if (v <= BANDS[i].max) return BANDS[i];
    }
    return BANDS[BANDS.length - 1];
  }

  function buildFaceSvg(prefix) {
    const gradId = `${prefix}-sev-grad`;
    const clipId = `${prefix}-face-clip`;

    const svg = C.svgEl("svg", {
      viewBox: "0 0 110 118",
      class: "risk-avatar-svg",
      role: "img",
      "aria-label": "Neutral air quality indicator avatar awaiting data",
    });
    svg.appendChild(C.svgEl("title", { id: `${prefix}-title` }, "Air quality status unavailable"));

    const defs = C.svgEl("defs");
    // Rising severity gradient inside face silhouette (bottom -> top)
    const lg = C.svgEl("linearGradient", { id: gradId, x1: "0%", y1: "100%", x2: "0%", y2: "0%" });
    lg.appendChild(C.svgEl("stop", { id: `${prefix}-st0`, offset: "0%", "stop-color": UNAVAIL.base }));
    lg.appendChild(C.svgEl("stop", { id: `${prefix}-st1`, offset: "45%", "stop-color": UNAVAIL.mid }));
    lg.appendChild(C.svgEl("stop", { id: `${prefix}-st2`, offset: "62%", "stop-color": "#475569" }));
    lg.appendChild(C.svgEl("stop", { id: `${prefix}-st3`, offset: "100%", "stop-color": "#334155" }));
    defs.appendChild(lg);

    const clip = C.svgEl("clipPath", { id: clipId });
    clip.appendChild(C.svgEl("path", { d: "M31 44 C31 24 41 15 55 15 C69 15 79 24 79 44 C79 62 72 79 55 83 C38 79 31 62 31 44 Z" }));
    defs.appendChild(clip);
    svg.appendChild(defs);

    // Subtle halo ring behind bust
    svg.appendChild(C.svgEl("circle", {
      id: `${prefix}-halo`, cx: 55, cy: 52, r: 46,
      fill: "none", stroke: "#475569", "stroke-width": 1.6, opacity: 0.35, class: "av-morph",
    }));

    // Minimalist shoulders / bust contour
    svg.appendChild(C.svgEl("path", {
      id: `${prefix}-shoulders`,
      d: "M24 114 C25 97 38 89 48 87 L48 79 L62 79 L62 87 C72 89 85 97 86 114 Z",
      fill: "#334155", opacity: 0.72, class: "av-morph",
    }));

    // Minimal sculpted hair/crown contour behind head (editorial, non-cartoon)
    svg.appendChild(C.svgEl("path", {
      d: "M29 44 C29 20 40 11 55 11 C70 11 81 20 81 44 C79 32 72 24 55 24 C38 24 31 32 29 44 Z",
      fill: "#1e293b", opacity: 0.85,
    }));

    // Ears
    svg.appendChild(C.svgEl("ellipse", { id: `${prefix}-ear-l`, cx: 30, cy: 48, rx: 3.4, ry: 6.2, fill: UNAVAIL.mid, opacity: 0.8, class: "av-morph" }));
    svg.appendChild(C.svgEl("ellipse", { id: `${prefix}-ear-r`, cx: 80, cy: 48, rx: 3.4, ry: 6.2, fill: UNAVAIL.mid, opacity: 0.8, class: "av-morph" }));

    // Sculpted face silhouette with dynamic rising severity fill
    svg.appendChild(C.svgEl("path", {
      id: `${prefix}-face`,
      d: "M31 44 C31 24 41 15 55 15 C69 15 79 24 79 44 C79 62 72 79 55 83 C38 79 31 62 31 44 Z",
      fill: `url(#${gradId})`,
      stroke: "rgba(255,255,255,0.16)",
      "stroke-width": 1.1,
    }));

    // Facial hair / hairline top shadow inside face clip for crisp editorial depth
    const faceInner = C.svgEl("g", { "clip-path": `url(#${clipId})` });
    faceInner.appendChild(C.svgEl("path", {
      d: "M29 31 C36 22 47 21 55 21 C64 21 74 22 81 31 L81 12 L29 12 Z",
      fill: "rgba(7,10,15,0.22)",
    }));
    // Subtle cheek tension tint fading in strictly under Poor/Very Poor/Severe
    faceInner.appendChild(C.svgEl("ellipse", { id: `${prefix}-cheek-l`, cx: 40, cy: 56, rx: 7, ry: 4.5, fill: "#dc2626", opacity: 0, class: "av-morph" }));
    faceInner.appendChild(C.svgEl("ellipse", { id: `${prefix}-cheek-r`, cx: 70, cy: 56, rx: 7, ry: 4.5, fill: "#dc2626", opacity: 0, class: "av-morph" }));
    svg.appendChild(faceInner);

    // Subtle nose bridge line
    svg.appendChild(C.svgEl("path", {
      id: `${prefix}-nose`,
      d: "M55 46 L53.5 56 Q55 57.5 56.5 56",
      fill: "none", stroke: UNAVAIL.ink, "stroke-width": 1.6, "stroke-linecap": "round", opacity: 0.48,
    }));

    // Eyebrows (continuously morphed from relaxed to furrowed discomfort)
    svg.appendChild(C.svgEl("path", {
      id: `${prefix}-brow-l`,
      d: "M39 40 Q44.5 38 49 40",
      fill: "none", stroke: UNAVAIL.ink, "stroke-width": 2.2, "stroke-linecap": "round", class: "av-morph",
    }));
    svg.appendChild(C.svgEl("path", {
      id: `${prefix}-brow-r`,
      d: "M61 40 Q65.5 38 71 40",
      fill: "none", stroke: UNAVAIL.ink, "stroke-width": 2.2, "stroke-linecap": "round", class: "av-morph",
    }));

    // Eyes (calm rounded -> subtly narrowed/strained at high AQI)
    svg.appendChild(C.svgEl("ellipse", { id: `${prefix}-eye-l`, cx: 44.5, cy: 46.5, rx: 3.1, ry: 3.1, fill: UNAVAIL.ink, class: "av-morph" }));
    svg.appendChild(C.svgEl("ellipse", { id: `${prefix}-eye-r`, cx: 65.5, cy: 46.5, rx: 3.1, ry: 3.1, fill: UNAVAIL.ink, class: "av-morph" }));
    // Subtle lower-lid strain marks (fade in smoothly above Moderate)
    svg.appendChild(C.svgEl("path", {
      id: `${prefix}-lid-l`, d: "M41.5 51.2 Q44.5 52.2 47.5 51.2",
      fill: "none", stroke: UNAVAIL.ink, "stroke-width": 1.1, "stroke-linecap": "round", opacity: 0, class: "av-morph",
    }));
    svg.appendChild(C.svgEl("path", {
      id: `${prefix}-lid-r`, d: "M62.5 51.2 Q65.5 52.2 68.5 51.2",
      fill: "none", stroke: UNAVAIL.ink, "stroke-width": 1.1, "stroke-linecap": "round", opacity: 0, class: "av-morph",
    }));

    // Mouth (gentle relaxed smile -> neutral -> uncomfortable frown)
    svg.appendChild(C.svgEl("path", {
      id: `${prefix}-mouth`,
      d: "M47 65 Q55 65 63 65",
      fill: "none", stroke: UNAVAIL.ink, "stroke-width": 2.4, "stroke-linecap": "round", class: "av-morph",
    }));

    // Tiny forehead tension furrow lines appearing only in Very Poor / Severe
    svg.appendChild(C.svgEl("path", {
      id: `${prefix}-crease`,
      d: "M52.5 34.5 L52.5 37.5 M57.5 34.5 L57.5 37.5",
      fill: "none", stroke: UNAVAIL.ink, "stroke-width": 1.1, "stroke-linecap": "round", opacity: 0, class: "av-morph",
    }));

    return svg;
  }

  function buildSeverityBarSvg(prefix) {
    const svg = C.svgEl("svg", {
      viewBox: "0 0 300 14",
      class: "risk-avatar-sev-svg",
      role: "img",
      "aria-label": "0 to 500 AQI severity progress bar",
    });
    svg.appendChild(C.svgEl("rect", { x: 0, y: 3, width: 300, height: 8, rx: 4, fill: "rgba(148,163,184,0.18)" }));
    svg.appendChild(C.svgEl("rect", { id: `${prefix}-bar-fill`, x: 0, y: 3, width: 0, height: 8, rx: 4, fill: UNAVAIL.mid, class: "risk-avatar-sev-fill" }));
    // Official CPCB breakpoint ticks at 100, 200, 300, 400
    [100, 200, 300, 400].forEach((val) => {
      const x = (val / 500) * 300;
      svg.appendChild(C.svgEl("line", { x1: x, y1: 1, x2: x, y2: 13, stroke: "rgba(15,23,42,0.55)", "stroke-width": 1.2 }));
    });
    return svg;
  }

  function mountAvatar(prefix, containerId, barId) {
    const box = document.getElementById(containerId);
    const barBox = document.getElementById(barId);
    if (box && !box.firstChild) box.appendChild(buildFaceSvg(prefix));
    if (barBox && !barBox.firstChild) barBox.appendChild(buildSeverityBarSvg(prefix));
  }

  function updateAvatar(prefix, aqi, labelOverride) {
    const band = resolveBand(aqi);
    const hasData = band.key !== "na";
    const val = hasData ? clamp(Number(aqi), 0, 500) : null;
    const t = hasData ? val / 500 : 0; // 0..1 fraction of 0–500 AQI scale
    const pct = hasData ? Math.round(t * 100) : null;

    // 1. Text readouts (explicitly labeled as % of the AQI scale, NEVER illness risk)
    const aqiEl = document.getElementById(`${prefix}-aqi-val`);
    const pctEl = document.getElementById(`${prefix}-scale-pct`);
    if (aqiEl) aqiEl.textContent = hasData ? String(Math.round(val)) : "—";
    if (pctEl) pctEl.textContent = hasData ? `${pct}% of 0–500 AQI scale` : "Scale position unavailable";

    // 2. Progressive severity fill rising smoothly from bottom to top of face
    const fillStop = hasData ? clamp(36 + t * 68, 36, 100) : 0;
    const topBlend = hasData ? Math.min(100, fillStop + 14) : 100;
    const st0 = document.getElementById(`${prefix}-st0`);
    const st1 = document.getElementById(`${prefix}-st1`);
    const st2 = document.getElementById(`${prefix}-st2`);
    const st3 = document.getElementById(`${prefix}-st3`);
    if (st0 && st1 && st2 && st3) {
      if (!hasData) {
        st0.setAttribute("stop-color", "#475569");
        st1.setAttribute("stop-color", "#64748b");
        st1.setAttribute("offset", "50%");
        st2.setAttribute("stop-color", "#64748b");
        st2.setAttribute("offset", "70%");
        st3.setAttribute("stop-color", "#475569");
      } else {
        st0.setAttribute("stop-color", band.base);
        st1.setAttribute("stop-color", band.mid);
        st1.setAttribute("offset", `${Math.round(fillStop)}%`);
        st2.setAttribute("stop-color", t >= 0.72 ? band.hi : "#475569");
        st2.setAttribute("offset", `${Math.round(topBlend)}%`);
        st3.setAttribute("stop-color", t >= 0.85 ? band.mid : "#334155");
      }
    }

    const halo = document.getElementById(`${prefix}-halo`);
    if (halo) {
      halo.setAttribute("stroke", band.mid);
      halo.setAttribute("opacity", hasData ? String((0.28 + t * 0.42).toFixed(2)) : "0.24");
    }
    const shoulders = document.getElementById(`${prefix}-shoulders`);
    if (shoulders) shoulders.setAttribute("fill", hasData ? band.base : "#334155");
    ["ear-l", "ear-r"].forEach((k) => {
      const ear = document.getElementById(`${prefix}-${k}`);
      if (ear) ear.setAttribute("fill", hasData ? band.mid : "#64748b");
    });

    // Subtle red cheek flush only at elevated pollution (>200 AQI)
    const cheekOp = hasData && val > 200 ? clamp((val - 200) / 300, 0, 1) * 0.32 : 0;
    ["cheek-l", "cheek-r"].forEach((k) => {
      const ch = document.getElementById(`${prefix}-${k}`);
      if (ch) ch.setAttribute("opacity", cheekOp.toFixed(2));
    });

    // 3. Continuous, minimalist editorial expression morphing
    const expT = hasData ? t : 0.22; // Neutral calm when data unavailable
    const browOuterY = lerp(38.8, 37.0, expT);
    const browInnerY = lerp(38.6, 41.6, expT);
    const browArchY = lerp(36.8, 40.4, expT);
    const bL = document.getElementById(`${prefix}-brow-l`);
    const bR = document.getElementById(`${prefix}-brow-r`);
    if (bL) {
      bL.setAttribute("d", `M39 ${browOuterY.toFixed(1)} Q44 ${browArchY.toFixed(1)} 49 ${browInnerY.toFixed(1)}`);
      bL.setAttribute("stroke", band.ink);
    }
    if (bR) {
      bR.setAttribute("d", `M61 ${browInnerY.toFixed(1)} Q66 ${browArchY.toFixed(1)} 71 ${browOuterY.toFixed(1)}`);
      bR.setAttribute("stroke", band.ink);
    }

    const eyeRy = hasData ? lerp(3.3, 1.9, clamp((t - 0.1) / 0.9, 0, 1)) : 2.6;
    const eyeRx = hasData ? lerp(3.1, 3.6, t) : 3.0;
    ["eye-l", "eye-r"].forEach((k) => {
      const eye = document.getElementById(`${prefix}-${k}`);
      if (eye) {
        eye.setAttribute("ry", eyeRy.toFixed(2));
        eye.setAttribute("rx", eyeRx.toFixed(2));
        eye.setAttribute("fill", band.ink);
      }
    });

    const lidOp = hasData && t > 0.4 ? clamp((t - 0.4) / 0.5, 0, 1) * 0.48 : 0;
    ["lid-l", "lid-r"].forEach((k) => {
      const lid = document.getElementById(`${prefix}-${k}`);
      if (lid) {
        lid.setAttribute("opacity", lidOp.toFixed(2));
        lid.setAttribute("stroke", band.ink);
      }
    });

    // Mouth: gentle relaxed smile (+5.5) -> straight (0) -> uncomfortable downturn (-9.5)
    const mCurve = hasData ? lerp(5.5, -9.5, clamp(t * 1.15, 0, 1)) : 0;
    const mSideY = hasData ? lerp(64.5, 67.2, clamp(t, 0, 1)) : 65.5;
    const mCtrlY = 65.0 + mCurve;
    const mouth = document.getElementById(`${prefix}-mouth`);
    if (mouth) {
      mouth.setAttribute("d", `M46.5 ${mSideY.toFixed(1)} Q55 ${mCtrlY.toFixed(1)} 63.5 ${mSideY.toFixed(1)}`);
      mouth.setAttribute("stroke", band.ink);
    }

    const nose = document.getElementById(`${prefix}-nose`);
    if (nose) nose.setAttribute("stroke", band.ink);

    const crease = document.getElementById(`${prefix}-crease`);
    if (crease) {
      const cOp = hasData && t > 0.62 ? clamp((t - 0.62) / 0.35, 0, 1) * 0.45 : 0;
      crease.setAttribute("opacity", cOp.toFixed(2));
      crease.setAttribute("stroke", band.ink);
    }

    // 4. Update SVG 0–500 severity progress bar
    const fillRect = document.getElementById(`${prefix}-bar-fill`);
    if (fillRect) {
      fillRect.setAttribute("width", hasData ? (t * 300).toFixed(1) : "0");
      fillRect.setAttribute("fill", band.mid);
    }

    // 5. Accessible description & tooltip
    const desc = hasData
      ? `${labelOverride || "Air quality"} avatar: ${Math.round(val)} AQI (${band.label}, ${pct}% of the 0–500 AQI scale).`
      : `${labelOverride || "Air quality"} avatar: reliable AQI data unavailable.`;
    const tNode = document.getElementById(`${prefix}-title`);
    if (tNode) tNode.textContent = desc;
    const svgRoot = tNode ? tNode.parentNode : null;
    if (svgRoot) svgRoot.setAttribute("aria-label", desc);
  }

  function populateRecCard(prefix, recObj, metaText, whyText, miniItems) {
    const box = document.getElementById(`${prefix}-rec-box`);
    const t = document.getElementById(`${prefix}-adv-title`);
    const s = document.getElementById(`${prefix}-adv-sub`);
    const w = document.getElementById(`${prefix}-why`);
    const ul = document.getElementById(`${prefix}-prec`);
    const tone = (recObj && recObj.tone) || "grey";
    if (box) box.className = `risk-avatar-adv-line tone-${tone}`;
    if (t) t.textContent = (recObj && (recObj.friendly_label || recObj.label)) || "Insufficient information to recommend.";
    if (s) s.textContent = metaText || "";
    if (w) w.textContent = whyText ? `Why? ${whyText}` : "";
    if (ul) {
      while (ul.firstChild) ul.removeChild(ul.firstChild);
      (miniItems || []).slice(0, 2).forEach((item) => {
        const li = document.createElement("li");
        li.textContent = String(item);
        ul.appendChild(li);
      });
    }
  }

  let activeCtrl = null;
  let activeSeq = 0;

  async function refreshAvatars() {
    const city = document.getElementById("dash-city")?.value || "Delhi";
    const mode = document.getElementById("dash-mode")?.value || "live";
    const prof = document.getElementById("dash-profile")?.value || "healthy_adult";
    const act = document.getElementById("dash-activity")?.value || "general_outdoor";
    const dur = document.getElementById("dash-duration")?.value || "30";
    const inten = document.getElementById("dash-intensity")?.value || "";

    const seq = ++activeSeq;
    if (activeCtrl) activeCtrl.abort();
    activeCtrl = new AbortController();

    const q = new URLSearchParams({ city, mode, health_profile: prof, activity: act, duration: dur });
    if (inten) q.set("intensity", inten);

    try {
      const res = await fetch(`/api/forecast/unified?${q.toString()}`, { signal: activeCtrl.signal });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const u = await res.json();
      if (seq !== activeSeq) return;

      const canonAdv = u.canonical_advisory || {};
      const adv = u.advisory || {};

      // Today Avatar — driven strictly by canonical 5-tier Layer 2 engine (zero AQI-only shortcut!)
      const curAqi = u.current_observed_aqi;
      const curLabel = u.observation_type === "observed_ground_cpcb_realtime"
        ? "Current observed"
        : u.observation_type === "modeled_atmospheric_estimate"
          ? "Current AQI estimate"
          : "Historical reference";
      updateAvatar("av-today", curAqi, curLabel);
      const curRec = canonAdv.current_recommendation || { tone: "grey", friendly_label: "Insufficient information to recommend." };
      const curSrcTag = u.observation_type === "observed_ground_cpcb_realtime"
        ? "CPCB Ground"
        : u.observation_type === "modeled_atmospheric_estimate"
          ? "CAMS Proxy"
          : u.observation_type === "historical_cpcb_ground_replay"
            ? "Archive Replay"
            : "Unavailable";
      const curFlags = [curSrcTag];
      if (curRec.freshness_status === "stale") curFlags.push("Stale data");
      if (curRec.provisional_pollution_only) curFlags.push("Weather unavailable (provisional)");
      const curItems = [].concat((curRec.health_concerns || []).slice(0, 1), (curRec.practical_precautions || []).slice(0, 1));
      populateRecCard("av-today", curRec, curFlags.join(" • "), curRec.why_short || "", curItems);

      // Tomorrow Avatar — strictly backend predicted_aqi + canonical 5-tier Layer 2 engine!
      const predAqi = u.available ? u.predicted_aqi : null;
      updateAvatar("av-pred", predAqi, "Tomorrow predicted");
      const predRec = u.available
        ? (canonAdv.recommendation || { tone: "grey", friendly_label: "Insufficient information to recommend." })
        : { tone: "grey", friendly_label: "Insufficient information to recommend." };
      const predFlags = [adv.health_profile || "Selected profile"];
      if (predRec.borderline_interval) predFlags.push("Borderline interval");
      if (canonAdv.provisional_pollution_only) predFlags.push("Weather unavailable (provisional)");
      if (u.data_freshness === "stale") predFlags.push("Stale input");
      const predItems = [].concat(
        (canonAdv.health_concerns || []).slice(0, 1),
        (canonAdv.practical_precautions || []).slice(0, 1)
      );
      populateRecCard(
        "av-pred",
        predRec,
        predFlags.join(" • "),
        u.available ? (canonAdv.why_short || "") : "Tomorrow forecast unavailable — no fallback displayed.",
        u.available ? predItems : []
      );
    } catch (e) {
      if (e && e.name === "AbortError") return;
      if (seq !== activeSeq) return;
      updateAvatar("av-today", null, "Current AQI estimate");
      updateAvatar("av-pred", null, "Tomorrow predicted");
      populateRecCard("av-today", { tone: "grey" }, "Data unavailable", "Unable to load current snapshot.", []);
      populateRecCard("av-pred", { tone: "grey" }, "Data unavailable", "Unable to load forecast right now.", []);
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    mountAvatar("av-today", "av-today-mount", "av-today-bar");
    mountAvatar("av-pred", "av-pred-mount", "av-pred-bar");
    updateAvatar("av-today", null, "Today observed");
    updateAvatar("av-pred", null, "Tomorrow predicted");

    ["dash-state", "dash-city", "dash-mode", "dash-profile", "dash-activity", "dash-duration", "dash-intensity"].forEach((id) => {
      document.getElementById(id)?.addEventListener("change", () => setTimeout(refreshAvatars, 20));
    });
    document.querySelectorAll("[data-activity], #adv-mode-general, #adv-mode-sensitive").forEach((btn) => {
      btn.addEventListener("click", () => setTimeout(refreshAvatars, 30));
    });
    setTimeout(refreshAvatars, 80);
  });
})();
