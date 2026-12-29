/**
 * AirSeva Phase 9 — Intelligent Activity Planner, Lower-Risk Windows, Pollutant Status,
 * Forecast Revision Tracking & .ics Calendar Reminder Export (zero innerHTML).
 */
(function () {
  "use strict";
  const C = window.AirSevaCommon;
  if (!C) return;

  const PLANS_KEY = "airseva_saved_plans_v1";

  function readPlans() {
    try {
      const arr = JSON.parse(localStorage.getItem(PLANS_KEY) || "[]");
      return Array.isArray(arr) ? arr : [];
    } catch (e) { return []; }
  }
  function savePlans(arr) {
    try { localStorage.setItem(PLANS_KEY, JSON.stringify(arr.slice(0, 15))); } catch (e) {}
  }

  function renderSavedPlans() {
    const root = document.getElementById("p9-saved-plans");
    if (!root) return;
    C.clear(root);
    const plans = readPlans();
    if (!plans.length) {
      root.appendChild(C.el("p", "muted-note", "No saved activity plans yet. Plans stay strictly inside your browser's local storage."));
      return;
    }
    plans.forEach((pl, idx) => {
      const row = C.el("div", "saved-plan-row");
      row.appendChild(C.el("span", "", `${pl.date} · ${pl.city} · ${pl.activityLabel} (${pl.duration}m, ${pl.intensity || "default"}, ${pl.profile}) — ${pl.recommendation || "Saved"}`));
      const rm = C.el("button", "pb-btn", "Remove");
      rm.type = "button";
      rm.addEventListener("click", () => {
        const next = readPlans().filter((_, i) => i !== idx);
        savePlans(next);
        renderSavedPlans();
      });
      row.appendChild(rm);
      root.appendChild(row);
    });
  }

  function renderExplainPanel(exp) {
    const root = document.getElementById("p9-explain-body");
    if (!root) return;
    C.clear(root);
    if (!exp) {
      root.appendChild(C.el("p", "muted-note", "Explanation breakdown unavailable for this date."));
      return;
    }
    const ml = exp.ml_forecast_explanation || {};
    const rl = exp.rule_based_advisory_explanation || {};
    const grid = C.el("div", "explain-split");
    const boxA = C.el("div", "explain-col");
    boxA.appendChild(C.el("h4", "", "A. ML Forecast Explanation"));
    const ulA = C.el("ul", "bullet-list compact");
    ulA.appendChild(C.el("li", "", `Model: ${ml.model_version || "--"} · Target: ${ml.target_date || "--"}`));
    ulA.appendChild(C.el("li", "", `Predicted AQI: ${ml.predicted_aqi ?? "--"} (High-Risk prob: ${ml.high_risk_prob_pct ?? "--"}%)`));
    ulA.appendChild(C.el("li", "", ml.interval_note || "Interval unavailable."));
    if (ml.shap_summary) ulA.appendChild(C.el("li", "", `TreeSHAP: ${ml.shap_summary}`));
    boxA.appendChild(ulA);

    const boxB = C.el("div", "explain-col");
    boxB.appendChild(C.el("h4", "", "B. Rule-Based Advisory Explanation"));
    const ulB = C.el("ul", "bullet-list compact");
    ulB.appendChild(C.el("li", "", `Decision: ${rl.action_label || "--"} (${rl.recommendation || "--"})`));
    ulB.appendChild(C.el("li", "", `AQI Band: ${rl.aqi_severity_band || "--"} · Dominant: ${rl.dominant_pollutant || "Unconfirmed"}`));
    ulB.appendChild(C.el("li", "", `Inputs: ${rl.activity || "--"}, ${rl.duration_minutes ?? "--"} min, ${rl.intensity || "--"} · Profile: ${rl.health_profile || "--"}`));
    ulB.appendChild(C.el("li", "", `Reliability: ${rl.source_reliability || "--"} · Freshness: ${rl.data_freshness || "--"}`));
    ulB.appendChild(C.el("li", "", rl.reconciliation_note || rl.policy_basis || ""));
    boxB.appendChild(ulB);
    grid.appendChild(boxA);
    grid.appendChild(boxB);
    root.appendChild(grid);
  }

  async function runSimulatorCompare() {
    const p = selectedParams();
    const grid = document.getElementById("p9-sim-grid");
    if (!grid) return;
    C.clear(grid);
    grid.appendChild(C.el("p", "muted-note", "Comparing activity scenarios…"));
    const presets = [
      `${p.activity}:${p.duration}:${p.intensity || ""}`,
      `walking:20:low`,
      `jogging:60:vigorous`,
    ].join(",");
    const q = new URLSearchParams({ city: p.city, mode: p.mode, health_profile: p.profile, items: presets });
    if (p.date) q.set("date", p.date);
    try {
      const res = await fetch(`/api/activity/compare?${q.toString()}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      C.clear(grid);
      (data.scenarios || []).forEach((sc, i) => {
        const card = C.el("div", `sim-card tone-${sc.color_key || "grey"}`);
        card.appendChild(C.el("span", "eyebrow", i === 0 ? "Selected Activity" : `Alternative Preset ${i}`));
        card.appendChild(C.el("strong", "", `${sc.activity_label} · ${sc.duration_minutes} min (${sc.intensity})`));
        card.appendChild(C.el("span", `rec-badge rec-${sc.color_key || "grey"}`, sc.recommendation));
        card.appendChild(C.el("small", "muted-note", sc.action_label || ""));
        card.appendChild(C.el("p", "muted-note", sc.reason || ""));
        if (sc.uncertainty_note) card.appendChild(C.el("small", "muted-note", sc.uncertainty_note));
        grid.appendChild(card);
      });
    } catch (e) {
      C.clear(grid);
      grid.appendChild(C.el("p", "muted-note", "Unable to compare activities right now."));
    }
  }

  function selectedParams() {
    const city = document.getElementById("pl-city")?.value || "Delhi";
    const mode = document.getElementById("pl-mode")?.value || "live";
    const profile = document.getElementById("pl-profile")?.value || "healthy_adult";
    const activity = document.getElementById("pl-activity")?.value || "general_outdoor";
    const duration = document.getElementById("pl-duration")?.value || "30";
    const intensity = document.getElementById("pl-intensity")?.value || "";
    const dateEl = document.getElementById("pi-date");
    const rawDate = dateEl && /^\d{4}-\d{2}-\d{2}/.test((dateEl.textContent || "").trim())
      ? dateEl.textContent.trim().slice(0, 10)
      : "";
    return { city, mode, profile, activity, duration, intensity, date: rawDate };
  }

  function updateIcsLink(p, fallbackDate) {
    const link = document.getElementById("p9-ics-link");
    if (!link) return;
    const tgt = p.date || fallbackDate || "";
    if (!tgt) {
      link.setAttribute("aria-disabled", "true");
      link.removeAttribute("href");
      return;
    }
    link.removeAttribute("aria-disabled");
    const q = new URLSearchParams({
      city: p.city,
      date: tgt,
      mode: p.mode,
      health_profile: p.profile,
      activity: p.activity,
      duration: p.duration,
      intensity: p.intensity,
    });
    link.href = `/api/calendar/export.ics?${q.toString()}`;
  }

  function renderWindows(lr) {
    const wrap = document.getElementById("p9-windows-wrap");
    const note = document.getElementById("p9-windows-note");
    if (!wrap) return;
    C.clear(wrap);
    if (!lr || !lr.available) {
      wrap.appendChild(C.el("p", "muted-note", (lr && lr.reason) || "Hourly modeled windows unavailable in this mode."));
      if (note) note.textContent = "Status: unavailable (no fabricated hourly curves).";
      return;
    }
    if (note) note.textContent = lr.disclaimer || "Modeled CAMS hourly average proxy — not daily CPCB NAQI.";
    const grid = C.el("div", "p9-win-grid");
    (lr.windows || []).forEach((w) => {
      const card = C.el("div", `p9-win-card${w.relative_rank === 1 ? " is-best" : ""}`);
      card.appendChild(C.el("strong", "", w.label));
      if (w.available) {
        card.appendChild(C.el("div", "p9-win-val", `~${w.proxy_index} proxy (${w.proxy_category})`));
        card.appendChild(C.el("small", "muted-note", `PM2.5: ${w.pm25_mean ?? "--"} · PM10: ${w.pm10_mean ?? "--"} · O3: ${w.o3_mean ?? "--"} · NO2: ${w.no2_mean ?? "--"}`));
        if (w.weather_label || w.temp_mean_c != null || w.rain_prob_max_pct != null) {
          card.appendChild(C.el("small", "muted-note", `Weather: ${w.weather_label || "—"} · ${w.temp_mean_c != null ? w.temp_mean_c + "°C" : "—"} · Wind ${w.wind_mean_kmh != null ? w.wind_mean_kmh + " km/h" : "—"} · Rain prob ${w.rain_prob_max_pct != null ? Math.round(w.rain_prob_max_pct) + "%" : "—"}`));
        }
        if (w.weather_hazard) card.appendChild(C.el("span", "tag-pill", `Weather hazard: ${w.weather_hazard.replace(/_/g, " ")}`));
        if (w.relative_rank === 1) card.appendChild(C.el("span", "tag-pill", "Comparatively lower proxy"));
      } else {
        card.appendChild(C.el("span", "muted-note", w.note || "Unavailable"));
      }
      grid.appendChild(card);
    });
    wrap.appendChild(grid);
  }

  function renderPollutantTable(rows) {
    const tbody = document.getElementById("p9-pol-tbody");
    if (!tbody) return;
    C.clear(tbody);
    if (!rows || !rows.length) {
      const tr = C.el("tr");
      const td = C.el("td", "muted-note", "Pollutant details unavailable.");
      td.colSpan = 5;
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }
    rows.forEach((r) => {
      const tr = C.el("tr");
      tr.appendChild(C.el("td", "", `${r.pollutant} (${r.unit})`));
      tr.appendChild(C.el("td", "", r.observed_concentration != null ? String(r.observed_concentration) : "—"));
      tr.appendChild(C.el("td", "", r.predicted_concentration != null ? String(r.predicted_concentration) : "—"));
      tr.appendChild(C.el("td", "", r.sub_index != null ? String(r.sub_index) : "—"));
      tr.appendChild(C.el("td", "muted-note", r.forecast_status_label || r.forecast_status));
      tbody.appendChild(tr);
    });
  }

  function renderRevisions(revs) {
    const tbody = document.getElementById("p9-rev-tbody");
    if (!tbody) return;
    C.clear(tbody);
    if (!revs || !revs.length) {
      const tr = C.el("tr");
      const td = C.el("td", "muted-note", "No immutable revision entries recorded for this city/date yet.");
      td.colSpan = 5;
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }
    revs.forEach((rv) => {
      const tr = C.el("tr");
      tr.appendChild(C.el("td", "", String(rv.issued_at_ist || rv.issued_at_utc || "").slice(0, 19)));
      tr.appendChild(C.el("td", "", rv.model_version || "--"));
      tr.appendChild(C.el("td", "", rv.predicted_aqi != null ? `${rv.predicted_aqi} (${rv.interval_low}–${rv.interval_high})` : "--"));
      tr.appendChild(C.el("td", "", rv.actual_aqi != null ? `${rv.actual_aqi} (Δ ${rv.error_pred_minus_actual})` : "Pending"));
      tr.appendChild(C.el("td", "muted-note", rv.data_source || "--"));
      tbody.appendChild(tr);
    });
  }

  async function refreshPlan() {
    const p = selectedParams();
    const banner = document.getElementById("p9-action-label");
    const reasonEl = document.getElementById("p9-plan-reason");
    const uncEl = document.getElementById("p9-unc-alert");
    const altsEl = document.getElementById("p9-alts-list");
    const metaEl = document.getElementById("p9-plan-meta");
    if (!banner) return;

    const q = new URLSearchParams({
      city: p.city, mode: p.mode, health_profile: p.profile,
      activity: p.activity, duration: p.duration,
    });
    if (p.intensity) q.set("intensity", p.intensity);
    if (p.date) q.set("date", p.date);
    updateIcsLink(p, "");

    try {
      const res = await fetch(`/api/activity/plan?${q.toString()}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const adv = data.plan_advisory || {};
      const L1_CANON = {
        "GO OUTDOORS": "Outdoor activity looks reasonable",
        "GO WITH CAUTION": "Proceed with precautions",
        "LIMIT OUTDOOR ACTIVITIES": "Reduce duration or postpone",
        "STAY INDOORS IF POSSIBLE": "Prefer a cleaner indoor alternative",
        "DATA UNAVAILABLE / UNCERTAIN": "Insufficient information to advise",
      };
      banner.textContent = L1_CANON[adv.recommendation] || adv.action_label || adv.recommendation || "Insufficient information to advise";
      if (reasonEl) reasonEl.textContent = adv.reason || "--";
      if (metaEl) metaEl.textContent = `Date: ${data.selected_date} · Source: ${data.provenance} · Model: ${data.model_version} · Reliability: ${adv.source_reliability || (data.data_quality || {}).reliability_status || "--"}`;
      if (uncEl) {
        if (adv.uncertainty_note) {
          uncEl.textContent = adv.uncertainty_note;
          uncEl.hidden = false;
        } else {
          uncEl.hidden = true;
        }
      }
      if (altsEl) C.populateBullets(altsEl, adv.activity_alternatives || []);
      renderExplainPanel(data.explanation_breakdown);
      updateIcsLink(p, data.selected_date);
      const repQs = new URLSearchParams({
        city: p.city, mode: p.mode, health_profile: p.profile,
        activity: p.activity, duration: p.duration, intensity: p.intensity,
      }).toString();
      const rp = document.getElementById("p9-report-print");
      const rc = document.getElementById("p9-report-csv");
      if (rp) rp.href = `/report/print?${repQs}`;
      if (rc) rc.href = `/api/report/export.csv?${repQs}`;
      window._lastAirSevaPlanRec = adv.recommendation || "";
      window._lastAirSevaPlanDate = data.selected_date || "";
      renderWindows(data.lower_risk_windows);
      renderPollutantTable(data.pollutant_details);
      renderRevisions(data.revisions);
    } catch (e) {
      banner.textContent = "Unable to load activity plan right now.";
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    const qs = new URLSearchParams(window.location.search);
    const qMode = qs.get("mode");
    const modeSel = document.getElementById("pl-mode");
    if (modeSel && (qMode === "replay" || qMode === "live")) {
      modeSel.value = qMode;
    }
    document.addEventListener("airseva:planner-submitted", () => {
      setTimeout(() => { refreshPlan(); runSimulatorCompare(); refreshExposureProxy(); }, 60);
    });
    document.getElementById("p9-refresh-plan")?.addEventListener("click", refreshPlan);
    document.getElementById("p9-sim-run")?.addEventListener("click", runSimulatorCompare);
    document.getElementById("p9-save-plan-btn")?.addEventListener("click", () => {
      const p = selectedParams();
      const actSel = document.getElementById("pl-activity");
      const actLabel = actSel && actSel.selectedOptions[0] ? actSel.selectedOptions[0].textContent : p.activity;
      const entry = {
        city: p.city,
        date: p.date || window._lastAirSevaPlanDate || "next-day",
        activity: p.activity,
        activityLabel: actLabel,
        duration: p.duration,
        intensity: p.intensity,
        profile: p.profile,
        recommendation: window._lastAirSevaPlanRec || "",
      };
      const cur = readPlans();
      savePlans([entry, ...cur]);
      renderSavedPlans();
    });
    renderSavedPlans();
    initExposureDiary();
    setTimeout(() => { refreshPlan(); runSimulatorCompare(); refreshExposureProxy(); }, 350);
  });

  // ── Phase 11: Optional Local Exposure Diary (Zero Server Storage / Zero innerHTML) ──
  const DIARY_KEY = "airseva_exposure_diary_v1";

  function readDiary() {
    try {
      const arr = JSON.parse(localStorage.getItem(DIARY_KEY) || "[]");
      return Array.isArray(arr) ? arr : [];
    } catch (e) { return []; }
  }
  function writeDiary(arr) {
    try { localStorage.setItem(DIARY_KEY, JSON.stringify(arr.slice(0, 50))); } catch (e) {}
  }

  function renderDiaryEntries() {
    const root = document.getElementById("ed-entries-list");
    if (!root) return;
    C.clear(root);
    const items = readDiary();
    if (!items.length) {
      root.appendChild(C.el("p", "muted-note", "No local exposure diary entries yet. Entries stay strictly in this browser."));
      return;
    }
    items.forEach((it, idx) => {
      const row = C.el("div", "hi-diary-row");
      const txt = `${it.date} · ${it.city} · ${it.activityLabel} (${it.duration} min)${it.note ? " — " + it.note : ""}`;
      row.appendChild(C.el("span", "", txt));
      const rm = C.el("button", "pb-btn", "Delete");
      rm.type = "button";
      rm.addEventListener("click", () => {
        writeDiary(readDiary().filter((_, i) => i !== idx));
        renderDiaryEntries();
      });
      row.appendChild(rm);
      root.appendChild(row);
    });
  }

  async function refreshExposureProxy() {
    const box = document.getElementById("ed-proxy-summary");
    if (!box) return;
    const city = document.getElementById("pl-city")?.value || "Delhi";
    try {
      const res = await fetch(`/api/health/exposure-proxy?city=${encodeURIComponent(city)}&days=30`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const p = await res.json();
      C.clear(box);
      if (!p.available) {
        box.textContent = p.note || "Historical exposure proxy unavailable.";
        return;
      }
      const w7 = p.window_7d || {};
      const w30 = p.window_30d || {};
      box.appendChild(C.el(
        "p",
        "muted-note",
        `${city} (archive latest ${p.archive_latest_date}) — Last 7 obs days: mean ${w7.mean_aqi ?? "—"} AQI, >200 Poor+: ${w7.poor_or_worse_days_gt200 ?? "—"} · Last 30 obs days: mean ${w30.mean_aqi ?? "—"} AQI, >200 Poor+: ${w30.poor_or_worse_days_gt200 ?? "—"}, >300 High-Risk: ${w30.high_risk_days_gt300 ?? "—"}, longest >200 streak: ${w30.max_consecutive_poor_days ?? "—"}d.`
      ));
      box.appendChild(C.el("small", "muted-note", p.disclaimer || ""));
    } catch (e) {
      box.textContent = "Unable to load observed exposure proxy right now.";
    }
  }

  function initExposureDiary() {
    const dtInput = document.getElementById("ed-date");
    if (dtInput && !dtInput.value) {
      dtInput.value = new Date().toISOString().slice(0, 10);
    }
    const consentEl = document.getElementById("ed-consent");
    const statusEl = document.getElementById("ed-status");
    document.getElementById("pl-city")?.addEventListener("change", () => setTimeout(refreshExposureProxy, 150));

    document.getElementById("ed-add-btn")?.addEventListener("click", () => {
      if (!consentEl || !consentEl.checked) {
        if (statusEl) statusEl.textContent = "Please check the local-storage consent box before saving an entry.";
        return;
      }
      const city = document.getElementById("pl-city")?.value || "Delhi";
      const date = (document.getElementById("ed-date")?.value || new Date().toISOString().slice(0, 10)).slice(0, 10);
      const actSel = document.getElementById("ed-activity");
      const activity = actSel?.value || "walking";
      const activityLabel = (actSel && actSel.selectedOptions[0]) ? actSel.selectedOptions[0].textContent : activity;
      const duration = Math.max(5, Math.min(720, Number(document.getElementById("ed-duration")?.value || 30)));
      const note = (document.getElementById("ed-note")?.value || "").trim().slice(0, 80);
      writeDiary([{ city, date, activity, activityLabel, duration, note }, ...readDiary()]);
      const noteEl = document.getElementById("ed-note");
      if (noteEl) noteEl.value = "";
      renderDiaryEntries();
      if (statusEl) statusEl.textContent = "Saved locally in your browser (never uploaded).";
    });

    document.getElementById("ed-clear-btn")?.addEventListener("click", () => {
      try { localStorage.removeItem(DIARY_KEY); } catch (e) {}
      renderDiaryEntries();
      if (statusEl) statusEl.textContent = "All local diary entries deleted.";
    });

    renderDiaryEntries();
  }
})();
