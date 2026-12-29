/**
 * AirSeva Phase 11+ — Multi-Condition Environmental Health Intelligence 360° Controller.
 * Supports multi-select profiles, "No Known Condition", "Not Sure", searchable extensible
 * "Other Health Condition" input, ambiguity/spelling confirmation prompts, unsupported-evidence
 * transparency, optional consent-gated localStorage persistence, zero innerHTML, zero inline styles.
 */
(function () {
  "use strict";
  const C = window.AirSevaCommon;
  if (!C) return;

  const COND_STORE_KEY = "airseva_health_conditions_v1";
  let KB = null;
  let lastAssessment = null;
  let selectedOrgan = "lungs";
  let selectedPollutant = "PM2.5";
  let searchTimer = null;
  let activeSugIdx = -1;
  let assessAbort = null;
  let assessSeq = 0;

  // Stateless in-memory state (persisted locally ONLY if user checks optional consent box)
  const state = {
    noKnown: false,
    notSure: false,
    customConditions: [],    // raw strings added via "Other Health Condition"
    confirmedIds: [],        // explicitly confirmed extended/candidate KB IDs
    rejectedTerms: [],       // raw strings user explicitly rejected suggestion for
  };

  function parseKb() {
    const n = document.getElementById("hiKbData");
    if (!n) return null;
    try { return JSON.parse(n.textContent || "{}"); } catch (e) { return null; }
  }

  function selectedCheckboxProfiles() {
    return Array.from(document.querySelectorAll('input[name="hi-profile"]:checked')).map((i) => i.value);
  }

  function maybePersistLocal() {
    const consent = document.getElementById("hi-save-consent");
    if (!consent || !consent.checked) return;
    try {
      localStorage.setItem(COND_STORE_KEY, JSON.stringify({
        noKnown: state.noKnown,
        notSure: state.notSure,
        profiles: selectedCheckboxProfiles(),
        customConditions: state.customConditions,
        confirmedIds: state.confirmedIds,
        rejectedTerms: state.rejectedTerms,
      }));
    } catch (e) {}
  }

  function restoreLocalIfConsented() {
    try {
      const saved = JSON.parse(localStorage.getItem(COND_STORE_KEY) || "null");
      if (!saved || typeof saved !== "object") return;
      const consent = document.getElementById("hi-save-consent");
      if (consent) consent.checked = true;
      state.noKnown = Boolean(saved.noKnown);
      state.notSure = Boolean(saved.notSure);
      state.customConditions = Array.isArray(saved.customConditions) ? saved.customConditions.slice(0, 10) : [];
      state.confirmedIds = Array.isArray(saved.confirmedIds) ? saved.confirmedIds.slice(0, 20) : [];
      state.rejectedTerms = Array.isArray(saved.rejectedTerms) ? saved.rejectedTerms.slice(0, 20) : [];
      const nk = document.getElementById("hi-opt-no-known");
      const ns = document.getElementById("hi-opt-not-sure");
      if (nk) nk.checked = state.noKnown;
      if (ns) ns.checked = state.notSure;
      const profSet = new Set(Array.isArray(saved.profiles) ? saved.profiles : []);
      document.querySelectorAll('input[name="hi-profile"]').forEach((el) => {
        el.checked = profSet.has(el.value);
      });
      if (state.customConditions.length || state.confirmedIds.length) {
        const oth = document.getElementById("hi-opt-other");
        const pnl = document.getElementById("hi-other-panel");
        if (oth) oth.checked = true;
        if (pnl) pnl.hidden = false;
      }
    } catch (e) {}
  }

  function syncMutualExclusivity(source) {
    const nk = document.getElementById("hi-opt-no-known");
    const ns = document.getElementById("hi-opt-not-sure");
    const oth = document.getElementById("hi-opt-other");
    const pnl = document.getElementById("hi-other-panel");

    if (source === "no_known" && nk && nk.checked) {
      state.noKnown = true;
      state.notSure = false;
      state.customConditions = [];
      state.confirmedIds = [];
      state.rejectedTerms = [];
      if (ns) ns.checked = false;
      if (oth) oth.checked = false;
      if (pnl) pnl.hidden = true;
      document.querySelectorAll('input[name="hi-profile"]').forEach((el) => { el.checked = false; });
    } else if (source === "not_sure" && ns && ns.checked) {
      state.notSure = true;
      state.noKnown = false;
      if (nk) nk.checked = false;
    } else if (source === "specific") {
      if (nk && nk.checked && (selectedCheckboxProfiles().length || state.customConditions.length || state.confirmedIds.length)) {
        nk.checked = false;
        state.noKnown = false;
      }
      if (source === "specific" && ns && !ns.checked) state.notSure = false;
    } else {
      state.noKnown = Boolean(nk && nk.checked);
      state.notSure = Boolean(ns && ns.checked);
    }
    maybePersistLocal();
  }

  function renderOrganDetail(organId) {
    selectedOrgan = organId;
    const bs = (KB && KB.body_systems || []).find((b) => b.id === organId);
    if (!bs) return;
    document.querySelectorAll("[data-organ]").forEach((el) => {
      el.classList.toggle("is-selected", el.getAttribute("data-organ") === organId);
    });
    document.querySelectorAll(".hi-organ-pill").forEach((b) => {
      b.setAttribute("aria-pressed", b.getAttribute("data-organ-pill") === organId ? "true" : "false");
    });
    document.getElementById("hi-organ-title").textContent = bs.label;
    document.getElementById("hi-organ-how").textContent = bs.how_affected;
    document.getElementById("hi-organ-polls").textContent = `Supported pollutants: ${(bs.supported_pollutants || []).join(", ")}`;
    const relEl = document.getElementById("hi-organ-rel");
    if (relEl) {
      const aff = (lastAssessment && lastAssessment.affected_body_systems) || [];
      const match = aff.find((x) => x.id === organId);
      if (match) {
        relEl.textContent = `Relevant to your selected profile: ${match.relevance || "linked via confirmed condition/pollutant evidence (educational only — not a diagnosis or organ damage scan)."}`;
        relEl.hidden = false;
      } else {
        relEl.hidden = true;
        relEl.textContent = "";
      }
    }
    C.populateBullets(document.getElementById("hi-organ-short"), bs.short_term || []);
    C.populateBullets(document.getElementById("hi-organ-long"), bs.long_term || []);
    C.populateBullets(document.getElementById("hi-organ-prev"), bs.prevention || []);
    document.getElementById("hi-organ-refs").textContent = `Sources: ${(bs.refs || []).join(" · ")}`;
  }

  function selectPrimaryBodySystem(affectedSystems, checkedProfiles) {
    const ids = (affectedSystems || []).map((b) => b.id);
    if (!ids.length) return;
    const pSet = new Set(checkedProfiles || []);
    let primary = ids[0];
    if (pSet.has("cardiovascular") || pSet.has("hypertension") || pSet.has("heart_failure")) {
      if (ids.includes("heart")) primary = "heart";
    } else if (pSet.has("asthma") || pSet.has("copd_chronic_lung") || pSet.has("respiratory")) {
      if (ids.includes("lungs")) primary = "lungs";
    } else if (pSet.has("respiratory_allergies")) {
      if (ids.includes("nose_throat")) primary = "nose_throat";
    } else if (pSet.has("pregnant") && ids.includes("pregnancy")) {
      primary = "pregnancy";
    } else if (pSet.has("children") && ids.includes("child_lungs")) {
      primary = "child_lungs";
    }
    renderOrganDetail(primary);
  }

  function highlightOrgans(highlightedIds) {
    const set = new Set(highlightedIds || []);
    document.querySelectorAll("[data-organ]").forEach((el) => {
      el.classList.toggle("is-highlighted", set.has(el.getAttribute("data-organ")));
    });
  }

  function renderKbDetail(sym) {
    selectedPollutant = sym;
    document.querySelectorAll(".hi-kb-btn").forEach((b) => {
      b.setAttribute("aria-pressed", b.getAttribute("data-kb-sym") === sym ? "true" : "false");
    });
    const item = (KB && KB.pollutants || []).find((p) => p.symbol === sym);
    const box = document.getElementById("hi-kb-detail");
    if (!box || !item) return;
    C.clear(box);
    box.appendChild(C.el("h3", "", `${item.formula} — ${item.name} (${item.claim_id})`));
    box.appendChild(C.el("p", "muted-note", `${item.description} Unit: ${item.unit}. Rule: ${item.averaging_rule}.`));
    box.appendChild(C.el("small", "tag-pill", `Evidence: ${item.evidence_strength} · Reviewed ${item.review_date}`));
    const cols = C.el("div", "hi-two-col");
    const c1 = C.el("div");
    c1.appendChild(C.el("h4", "subsec-title", "Short-Term Potential Effects"));
    const u1 = C.el("ul", "bullet-list compact");
    (item.short_term_effects || []).forEach((s) => u1.appendChild(C.el("li", "", s)));
    c1.appendChild(u1);
    c1.appendChild(C.el("h4", "subsec-title", "Common Sources"));
    const uS = C.el("ul", "bullet-list compact");
    (item.sources || []).forEach((s) => uS.appendChild(C.el("li", "", s)));
    c1.appendChild(uS);

    const c2 = C.el("div");
    c2.appendChild(C.el("h4", "subsec-title", "Long-Term Population Associations"));
    const u2 = C.el("ul", "bullet-list compact");
    (item.long_term_associations || []).forEach((s) => u2.appendChild(C.el("li", "", s)));
    c2.appendChild(u2);
    c2.appendChild(C.el("h4", "subsec-title", "Exposure-Reduction Advice"));
    const uR = C.el("ul", "bullet-list compact");
    (item.exposure_reduction || []).forEach((s) => uR.appendChild(C.el("li", "", s)));
    c2.appendChild(uR);
    cols.appendChild(c1);
    cols.appendChild(c2);
    box.appendChild(cols);
    box.appendChild(C.el("p", "muted-note", `Sources: ${(item.references || []).map((r) => `${r.org} (${r.year})`).join(" · ")} — Limitations: ${item.limitations}`));
  }

  function renderProxy(proxy) {
    const box = document.getElementById("hi-proxy-box");
    if (!box) return;
    C.clear(box);
    if (!proxy || !proxy.available) {
      box.appendChild(C.el("p", "muted-note", (proxy && proxy.note) || "Historical exposure proxy unavailable."));
      return;
    }
    const w7 = proxy.window_7d || {};
    const w30 = proxy.window_30d || {};
    const ul = C.el("ul", "bullet-list compact");
    ul.appendChild(C.el("li", "", `Last 7 observed days: mean ${w7.mean_aqi ?? "—"} AQI, max ${w7.max_aqi ?? "—"}, >200 Poor+ days: ${w7.poor_or_worse_days_gt200 ?? "—"}`));
    ul.appendChild(C.el("li", "", `Last 30 observed days: mean ${w30.mean_aqi ?? "—"} AQI, max ${w30.max_aqi ?? "—"}, >200 Poor+ days: ${w30.poor_or_worse_days_gt200 ?? "—"}, >300 High-Risk: ${w30.high_risk_days_gt300 ?? "—"}, longest >200 streak: ${w30.max_consecutive_poor_days ?? "—"} days`));
    ul.appendChild(C.el("li", "", `Archive latest observation: ${proxy.archive_latest_date}`));
    box.appendChild(ul);
    box.appendChild(C.el("p", "non-clinical-note", proxy.disclaimer));
  }

  function renderResolutionUI(res) {
    const chipsBox = document.getElementById("hi-entered-chips");
    const confirmBox = document.getElementById("hi-confirm-area");
    const urgentEl = document.getElementById("hi-urgent-inline");
    if (chipsBox) C.clear(chipsBox);
    if (confirmBox) C.clear(confirmBox);
    if (urgentEl) {
      if (res.urgent_symptom_alert) {
        urgentEl.textContent = res.urgent_symptom_alert;
        urgentEl.hidden = false;
      } else {
        urgentEl.hidden = true;
      }
    }
    const cr = res.condition_resolution || {};
    if (chipsBox) {
      if (cr.special_selection === "no_known_condition") {
        chipsBox.appendChild(C.el("span", "hi-chip", "No Known Condition"));
      }
      if (cr.not_sure_active) {
        chipsBox.appendChild(C.el("span", "hi-chip", "Not Sure (cautious baseline)"));
      }
      (cr.confirmed || []).forEach((c) => {
        if (c.match_type === "default") return;
        if (cr.special_selection === "no_known_condition" && c.id === "healthy_adult") return;
        const chip = C.el("span", "hi-chip is-confirmed", `${c.label} · ${c.evidence_status}`);
        const rm = C.el("button", "hi-chip-rm", "×");
        rm.type = "button";
        rm.setAttribute("aria-label", `Remove ${c.label}`);
        rm.addEventListener("click", () => {
          state.confirmedIds = state.confirmedIds.filter((id) => id !== c.id);
          state.customConditions = state.customConditions.filter((x) => x.toLowerCase() !== (c.matched_from || "").toLowerCase() && x !== c.id);
          const cb = document.querySelector(`input[name="hi-profile"][value="${c.id}"]`);
          if (cb) cb.checked = false;
          maybePersistLocal();
          runAssessment();
        });
        chip.appendChild(rm);
        chipsBox.appendChild(chip);
      });
      (cr.unsupported_or_insufficient || []).forEach((u) => {
        const chip = C.el("span", "hi-chip is-unsupported", `${u.raw_input} · unsupported / general guidance`);
        const rm = C.el("button", "hi-chip-rm", "×");
        rm.type = "button";
        rm.setAttribute("aria-label", `Remove ${u.raw_input}`);
        rm.addEventListener("click", () => {
          state.customConditions = state.customConditions.filter((x) => x !== u.raw_input);
          state.rejectedTerms = state.rejectedTerms.filter((x) => x !== u.raw_input);
          maybePersistLocal();
          runAssessment();
        });
        chip.appendChild(rm);
        chipsBox.appendChild(chip);
      });
    }

    if (confirmBox) {
      (cr.needs_confirmation || []).forEach((item) => {
        const box = C.el("div", "hi-confirm-box");
        box.appendChild(C.el("strong", "", `Confirmation needed for "${item.raw_input}"`));
        box.appendChild(C.el("p", "muted-note", item.reason || "Please confirm which condition applies."));
        const btns = C.el("div", "p9-btn-row");
        (item.candidates || []).forEach((cand) => {
          const b = C.el("button", "btn btn-primary toolbar-btn", `Confirm: ${cand.label}`);
          b.type = "button";
          b.addEventListener("click", () => {
            if (!state.confirmedIds.includes(cand.id)) state.confirmedIds.push(cand.id);
            state.customConditions = state.customConditions.filter((x) => x !== item.raw_input);
            maybePersistLocal();
            runAssessment();
          });
          btns.appendChild(b);
        });
        const rej = C.el("button", "btn btn-secondary toolbar-btn", "Not this — keep general guidance");
        rej.type = "button";
        rej.addEventListener("click", () => {
          if (!state.rejectedTerms.includes(item.raw_input)) state.rejectedTerms.push(item.raw_input);
          maybePersistLocal();
          runAssessment();
        });
        btns.appendChild(rej);
        box.appendChild(btns);
        confirmBox.appendChild(box);
      });
    }
  }

  function renderConditionMatrix(matrix) {
    const grid = document.getElementById("hi-matrix-grid");
    if (!grid) return;
    C.clear(grid);
    if (!matrix || !matrix.length) {
      grid.appendChild(C.el("p", "muted-note", "No confirmed condition-specific pollutant matrix entries yet. General CPCB guidance applies."));
      return;
    }
    matrix.forEach((m) => {
      const card = C.el("div", "hi-matrix-card");
      const head = C.el("div", "hi-matrix-head");
      head.appendChild(C.el("strong", "", m.condition_label));
      head.appendChild(C.el("span", "tag-pill", `${m.evidence_status} evidence`));
      card.appendChild(head);
      if (!(m.pollutant_links || []).length) {
        card.appendChild(C.el("p", "muted-note", "No reviewed pollutant-specific links recorded."));
      } else {
        m.pollutant_links.forEach((pl) => {
          const row = C.el("div", "hi-pol-row");
          const rh = C.el("div", "hi-pol-row-head");
          const domTag = pl.is_predicted_dominant ? " · Pred. Dominant" : (pl.is_current_dominant ? " · Curr. Dominant" : "");
          rh.appendChild(C.el("strong", "", `${pl.formula}${domTag}`));
          const availTxt = pl.available_now
            ? (pl.observed_value != null ? `Available: ${pl.observed_value} ${pl.unit}` : "Dominant in feed")
            : (pl.supported_in_city_model ? "Not in current snapshot" : "Not in automated feed");
          rh.appendChild(C.el("span", "tag-pill", `${pl.strength} · ${availTxt}`));
          row.appendChild(rh);
          row.appendChild(C.el("span", "muted-note", pl.mechanism));
          card.appendChild(row);
        });
      }
      if (m.limitations) card.appendChild(C.el("small", "muted-note", `Limitation: ${m.limitations}`));
      if ((m.references || []).length) {
        const refRow = C.el("div", "hi-ref-links");
        m.references.forEach((r) => {
          const a = C.el("a", "", `${r.org} (${r.year})`);
          a.href = r.url;
          a.target = "_blank";
          a.rel = "noopener noreferrer";
          refRow.appendChild(a);
        });
        card.appendChild(refRow);
      }
      grid.appendChild(card);
    });
  }

  function applyLangDraft(code) {
    const tr = (KB && KB.translations && KB.translations[code]) || (KB && KB.translations && KB.translations.en) || {};
    const status = document.getElementById("hi-trans-status");
    if (status) status.textContent = code === "en" ? "EN Source Draft" : `${code.toUpperCase()} Draft (Pending Review)`;
    const stT = document.getElementById("hi-st-title");
    const ltT = document.getElementById("hi-lt-title");
    const emL = document.getElementById("hi-emerg-line");
    if (stT && tr.short_term_title) stT.textContent = tr.short_term_title;
    if (ltT && tr.long_term_title) ltT.textContent = tr.long_term_title;
    if (emL && tr.emergency_prefix) emL.textContent = `${tr.emergency_prefix} ${(KB.emergency_escalation || {}).medical_boundary_note || ""}`;
  }

  function hideSuggestions() {
    const ul = document.getElementById("hi-cond-suggestions");
    const inp = document.getElementById("hi-cond-search");
    if (ul) { ul.hidden = true; C.clear(ul); }
    if (inp) inp.setAttribute("aria-expanded", "false");
    activeSugIdx = -1;
  }

  function addCustomCondition(text, confirmedId) {
    const nk = document.getElementById("hi-opt-no-known");
    if (nk) nk.checked = false;
    state.noKnown = false;
    if (confirmedId) {
      if (!state.confirmedIds.includes(confirmedId)) state.confirmedIds.push(confirmedId);
    } else {
      const cleaned = (text || "").trim().slice(0, 80);
      if (!cleaned) return;
      if (!state.customConditions.some((x) => x.toLowerCase() === cleaned.toLowerCase())) {
        state.customConditions = [...state.customConditions, cleaned].slice(0, 10);
      }
      state.rejectedTerms = state.rejectedTerms.filter((x) => x.toLowerCase() !== cleaned.toLowerCase());
    }
    const inp = document.getElementById("hi-cond-search");
    if (inp) inp.value = "";
    hideSuggestions();
    maybePersistLocal();
    runAssessment();
  }

  async function runConditionSearch(query) {
    const ul = document.getElementById("hi-cond-suggestions");
    const inp = document.getElementById("hi-cond-search");
    if (!ul || !inp) return;
    try {
      const res = await fetch(`/api/health/conditions/search?q=${encodeURIComponent(query)}&limit=10`);
      if (!res.ok) return;
      const data = await res.json();
      C.clear(ul);
      activeSugIdx = -1;
      const items = data.results || [];
      if (!items.length && query.trim()) {
        const li = C.el("li");
        const btn = C.el("button", "hi-sug-btn", `Use "${query.trim()}" as custom condition (general guidance if unsupported)`);
        btn.type = "button";
        btn.addEventListener("click", () => addCustomCondition(query.trim(), null));
        li.appendChild(btn);
        ul.appendChild(li);
      } else {
        items.forEach((it) => {
          const li = C.el("li");
          li.setAttribute("role", "option");
          const btn = C.el("button", "hi-sug-btn");
          btn.type = "button";
          btn.appendChild(C.el("span", "", it.label));
          const tag = it.requires_confirmation ? "Confirm match" : `${it.evidence_status} · ${(it.supported_pollutants || []).slice(0, 3).join(", ")}`;
          btn.appendChild(C.el("small", "muted-note", tag));
          btn.addEventListener("click", () => {
            if (it.requires_confirmation) addCustomCondition(query.trim(), null);
            else addCustomCondition(it.label, it.id);
          });
          li.appendChild(btn);
          ul.appendChild(li);
        });
      }
      ul.hidden = false;
      inp.setAttribute("aria-expanded", "true");
    } catch (e) {
      hideSuggestions();
    }
  }

  async function runAssessment() {
    const city = document.getElementById("hi-city")?.value || "Delhi";
    const mode = document.getElementById("hi-mode")?.value || "live";
    const act = document.getElementById("hi-activity")?.value || "walking";
    const dur = Number(document.getElementById("hi-duration")?.value || 30);
    const lang = document.getElementById("hi-lang-select")?.value || "en";
    const checkedProfs = selectedCheckboxProfiles();
    const effNoKnown = checkedProfs.length || state.customConditions.length || state.confirmedIds.length || state.notSure
      ? false
      : Boolean(state.noKnown);
    const status = document.getElementById("hi-assess-status");
    const vb = document.getElementById("hi-verdict-box");
    const appliedMeta = document.getElementById("hi-applied-meta");
    const seq = ++assessSeq;
    if (assessAbort) assessAbort.abort();
    assessAbort = new AbortController();

    if (status) status.textContent = `Updating assessment for ${city}…`;
    if (vb) vb.classList.add("is-updating");
    if (appliedMeta && lastAssessment) {
      appliedMeta.textContent = "Earlier assessment shown while updating to your new selection…";
    }
    applyLangDraft(lang);

    try {
      const res = await fetch("/api/health/assess", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: assessAbort.signal,
        body: JSON.stringify({
          city,
          mode,
          profiles: checkedProfs,
          custom_conditions: state.customConditions,
          confirmed_condition_ids: state.confirmedIds,
          rejected_terms: state.rejectedTerms,
          no_known_condition: effNoKnown,
          not_sure: state.notSure,
          activity: act,
          duration_minutes: dur,
          lang,
        }),
      });
      if (seq !== assessSeq) return;
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const d = await res.json();
      if (seq !== assessSeq) return;
      lastAssessment = d;

      if (vb) {
        vb.classList.remove("is-updating");
        vb.className = `hi-verdict-box tone-${(d.recommendation || {}).tone || "grey"}`;
      }
      document.getElementById("hi-verdict-label").textContent = (d.recommendation || {}).label || "Insufficient information to advise";
      document.getElementById("hi-verdict-why").textContent = d.why_concerning || "";
      if (appliedMeta) {
        const app = d.applied_selection || {};
        const pList = (d.condition_resolution?.confirmed || [])
          .filter((c) => c.match_type !== "default" && !(app.no_known_condition && c.id === "healthy_adult"))
          .map((c) => c.label);
        const pTxt = pList.length ? pList.join(", ") : (app.not_sure ? "Not Sure (cautious baseline)" : "No Known Condition");
        const provTag = d.provisional_pollution_only ? " · PROVISIONAL (weather pending/unavailable)" : "";
        const appLoc = C.formatLocationHeading(locsRef, app.city || city);
        appliedMeta.textContent = `Applied: ${appLoc} · ${pTxt} · ${app.activity || act} (${app.duration_minutes || dur}m) · Target: ${app.target_date || mode}${provTag}`;
      }
      const dd = d.decision_drivers || {};
      const pdEl = document.getElementById("hi-primary-driver");
      if (pdEl) pdEl.textContent = `Driver: ${String(dd.primary_driver || "none").replace(/_/g, " ")}`;
      C.populateBullets(document.getElementById("hi-drv-poll"), dd.pollution_reasons || []);
      C.populateBullets(document.getElementById("hi-drv-wx"), dd.weather_reasons || []);
      C.populateBullets(document.getElementById("hi-drv-vuln"), dd.health_vulnerability_reasons || []);

      const setNote = (id, txt) => {
        const el = document.getElementById(id);
        if (!el) return;
        if (txt) { el.textContent = txt; el.hidden = false; } else { el.hidden = true; el.textContent = ""; }
      };
      setNote("hi-multi-note", d.multi_condition_note);
      setNote("hi-pending-note", d.pending_confirmation_notice);
      setNote("hi-unsupported-note", d.unsupported_guidance);

      C.populateBullets(document.getElementById("hi-verdict-precautions"), d.precautions || []);
      C.populateBullets(document.getElementById("hi-verdict-essential"), d.essential_work_guidance || []);
      document.getElementById("hi-verdict-caveat").textContent = `${d.pollutant_forecast_caveat || ""} ${(d.limitations || []).join(" ")}`;

      renderResolutionUI(d);
      renderConditionMatrix(d.condition_pollutant_matrix || []);
      C.populateBullets(document.getElementById("hi-st-list"), d.short_term_awareness || []);
      C.populateBullets(document.getElementById("hi-lt-list"), d.long_term_awareness || []);
      highlightOrgans((d.affected_body_systems || []).map((b) => b.id));
      selectPrimaryBodySystem(d.affected_body_systems || [], checkedProfs.concat(state.confirmedIds));
      renderProxy(d.exposure_proxy);
      if (status) status.textContent = `Updated (${d.data_quality?.evaluation_basis || mode}${d.advisory_compute_ms != null ? ` · ${d.advisory_compute_ms} ms` : ""}).`;
    } catch (e) {
      if (e && e.name === "AbortError") return;
      if (seq !== assessSeq) return;
      if (vb) vb.classList.remove("is-updating");
      if (status) status.textContent = "Unable to evaluate guidance right now.";
    }
  }

  async function runFamilyCompare() {
    const city = document.getElementById("hi-city")?.value || "Delhi";
    const mode = document.getElementById("hi-mode")?.value || "live";
    const act = document.getElementById("hi-activity")?.value || "walking";
    const dur = Number(document.getElementById("hi-duration")?.value || 30);
    const grid = document.getElementById("hi-family-grid");
    if (!grid) return;
    C.clear(grid);
    grid.appendChild(C.el("p", "muted-note", "Comparing household roles…"));
    try {
      const res = await fetch("/api/health/family", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ city, mode, activity: act, duration_minutes: dur }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const d = await res.json();
      C.clear(grid);
      (d.members || []).forEach((m) => {
        const card = C.el("div", `hi-fam-card tone-${m.tone || "grey"}`);
        card.appendChild(C.el("strong", "", m.role));
        card.appendChild(C.el("span", "tag-pill", m.recommendation));
        card.appendChild(C.el("small", "muted-note", `${m.activity_label} · ${m.duration_minutes} min`));
        card.appendChild(C.el("p", "muted-note", m.explanation));
        grid.appendChild(card);
      });
    } catch (e) {
      C.clear(grid);
      grid.appendChild(C.el("p", "muted-note", "Family comparison temporarily unavailable."));
    }
  }

  let locsRef = null;

  document.addEventListener("DOMContentLoaded", () => {
    KB = parseKb();
    restoreLocalIfConsented();

    const locs = C.parseLocations();
    locsRef = locs;
    const stSel = document.getElementById("hi-state");
    const cSel = document.getElementById("hi-city");
    const syncLocHeading = () => {
      const h = document.getElementById("hi-loc-heading");
      if (h && cSel) h.textContent = C.formatLocationHeading(locs, cSel.value);
    };
    if (locs && stSel && cSel) {
      C.wireSearchableStateCity(locs, stSel, cSel, "Delhi", () => {
        syncLocHeading();
        runAssessment();
        runFamilyCompare();
      }, {
        ariaLabel: "Search and select city",
        placeholder: "Search city…",
      });
      syncLocHeading();
    }
    document.getElementById("hi-search-btn")?.addEventListener("click", () => {
      if (cSel && cSel._asCombo) {
        const prev = cSel.value;
        const res = cSel._asCombo.submitQuery();
        if (res && res.ok) {
          syncLocHeading();
          if (res.city === prev) {
            runAssessment();
            runFamilyCompare();
          }
        }
      } else {
        runAssessment();
        runFamilyCompare();
      }
    });

    // Body system pills & SVG buttons
    const pillRow = document.getElementById("hi-organ-pills");
    if (pillRow && KB && KB.body_systems) {
      KB.body_systems.forEach((bs) => {
        const b = C.el("button", "hi-organ-pill", bs.label.split("(")[0].trim());
        b.type = "button";
        b.setAttribute("data-organ-pill", bs.id);
        b.setAttribute("aria-pressed", bs.id === selectedOrgan ? "true" : "false");
        b.addEventListener("click", () => renderOrganDetail(bs.id));
        pillRow.appendChild(b);
      });
    }
    document.querySelectorAll("[data-organ]").forEach((el) => {
      el.addEventListener("click", () => renderOrganDetail(el.getAttribute("data-organ")));
      el.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          renderOrganDetail(el.getAttribute("data-organ"));
        }
      });
    });

    // 8-pollutant KB selector
    const kbRow = document.getElementById("hi-kb-buttons");
    if (kbRow && KB && KB.pollutants) {
      KB.pollutants.forEach((p) => {
        const b = C.el("button", "hi-kb-btn", p.formula);
        b.type = "button";
        b.setAttribute("data-kb-sym", p.symbol);
        b.setAttribute("aria-pressed", p.symbol === selectedPollutant ? "true" : "false");
        b.addEventListener("click", () => renderKbDetail(p.symbol));
        kbRow.appendChild(b);
      });
    }

    // Multi-select checkboxes + special mutual exclusivity + Other Health Condition toggle
    document.getElementById("hi-opt-no-known")?.addEventListener("change", () => { syncMutualExclusivity("no_known"); runAssessment(); });
    document.getElementById("hi-opt-not-sure")?.addEventListener("change", () => { syncMutualExclusivity("not_sure"); runAssessment(); });
    document.querySelectorAll('input[name="hi-profile"]').forEach((el) => {
      el.addEventListener("change", () => { syncMutualExclusivity("specific"); runAssessment(); });
    });
    const othCb = document.getElementById("hi-opt-other");
    const othPnl = document.getElementById("hi-other-panel");
    const searchInp = document.getElementById("hi-cond-search");
    othCb?.addEventListener("change", () => {
      if (othPnl) othPnl.hidden = !othCb.checked;
      if (othCb.checked) {
        const nk = document.getElementById("hi-opt-no-known");
        if (nk) nk.checked = false;
        state.noKnown = false;
        searchInp?.focus();
        runConditionSearch("");
      } else {
        hideSuggestions();
      }
    });

    searchInp?.addEventListener("input", () => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => runConditionSearch(searchInp.value || ""), 160);
    });
    searchInp?.addEventListener("keydown", (ev) => {
      const btns = Array.from(document.querySelectorAll("#hi-cond-suggestions .hi-sug-btn"));
      if (ev.key === "ArrowDown" && btns.length) {
        ev.preventDefault();
        activeSugIdx = (activeSugIdx + 1) % btns.length;
        btns.forEach((b, i) => b.classList.toggle("is-active", i === activeSugIdx));
      } else if (ev.key === "ArrowUp" && btns.length) {
        ev.preventDefault();
        activeSugIdx = (activeSugIdx - 1 + btns.length) % btns.length;
        btns.forEach((b, i) => b.classList.toggle("is-active", i === activeSugIdx));
      } else if (ev.key === "Enter") {
        ev.preventDefault();
        if (activeSugIdx >= 0 && btns[activeSugIdx]) btns[activeSugIdx].click();
        else addCustomCondition(searchInp.value, null);
      } else if (ev.key === "Escape") {
        hideSuggestions();
      }
    });
    document.getElementById("hi-cond-add")?.addEventListener("click", () => {
      if (searchInp && searchInp.value.trim()) addCustomCondition(searchInp.value, null);
    });
    document.getElementById("hi-save-consent")?.addEventListener("change", (ev) => {
      if (ev.target.checked) maybePersistLocal();
      else { try { localStorage.removeItem(COND_STORE_KEY); } catch (e) {} }
    });

    document.getElementById("hi-assess-btn")?.addEventListener("click", runAssessment);
    document.getElementById("hi-fam-btn")?.addEventListener("click", runFamilyCompare);
    document.getElementById("hi-lang-select")?.addEventListener("change", runAssessment);
    ["hi-mode", "hi-activity", "hi-duration"].forEach((id) => {
      document.getElementById(id)?.addEventListener("change", runAssessment);
    });
    document.getElementById("hi-clear-local")?.addEventListener("click", () => {
      [COND_STORE_KEY, "airseva_exposure_diary_v1", "airseva_activity_prefs_v1", "airseva_saved_plans_v1", "airseva_favourites_v1"].forEach((k) => {
        try { localStorage.removeItem(k); } catch (e) {}
      });
      state.noKnown = false;
      state.notSure = false;
      state.customConditions = [];
      state.confirmedIds = [];
      state.rejectedTerms = [];
      const consent = document.getElementById("hi-save-consent");
      if (consent) consent.checked = false;
      ["hi-opt-no-known", "hi-opt-not-sure", "hi-opt-other"].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.checked = false;
      });
      if (othPnl) othPnl.hidden = true;
      document.querySelectorAll('input[name="hi-profile"]').forEach((el) => { el.checked = false; });
      const st = document.getElementById("hi-assess-status");
      if (st) st.textContent = "Deleted all locally stored health conditions, diary entries, and preferences.";
      runAssessment();
    });

    // Optional Text-to-Speech (client-only Web Speech API, zero external calls)
    const ttsBtn = document.getElementById("hi-tts-btn");
    const stopBtn = document.getElementById("hi-tts-stop");
    if (!("speechSynthesis" in window) && ttsBtn) {
      ttsBtn.disabled = true;
      ttsBtn.textContent = "Speech Unsupported";
    } else {
      ttsBtn?.addEventListener("click", () => {
        if (!lastAssessment) return;
        window.speechSynthesis.cancel();
        const txt = `${lastAssessment.recommendation?.label || ""}. ${lastAssessment.why_concerning || ""} Note: this is non-clinical guidance. For severe breathing difficulty or chest pain, call 112 or 108 immediately.`;
        const u = new SpeechSynthesisUtterance(txt);
        u.lang = lastAssessment.lang === "hi" ? "hi-IN" : (lastAssessment.lang === "te" ? "te-IN" : "en-IN");
        u.onend = () => { if (stopBtn) stopBtn.hidden = true; };
        if (stopBtn) stopBtn.hidden = false;
        window.speechSynthesis.speak(u);
      });
      stopBtn?.addEventListener("click", () => {
        window.speechSynthesis.cancel();
        stopBtn.hidden = true;
      });
    }

    renderOrganDetail(selectedOrgan);
    renderKbDetail(selectedPollutant);
    runAssessment();
    runFamilyCompare();
  });
})();
