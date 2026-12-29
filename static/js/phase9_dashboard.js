/**
 * AirSeva Phase 9 — Local Favourites, Recently Viewed & Stateless Watchlist Alerts.
 * Privacy-conscious: stores favourites, recents, and alert cooldowns ONLY in localStorage (zero server PII).
 */
(function () {
  "use strict";
  const C = window.AirSevaCommon;
  if (!C) return;

  const FAV_KEY = "airseva_favourites_v1";
  const REC_KEY = "airseva_recent_cities_v1";
  const SEEN_KEY = "airseva_alerts_seen_v1";
  const PREFS_KEY = "airseva_activity_prefs_v1";
  const COOLDOWN_MS = 6 * 60 * 60 * 1000;

  function readArr(key) {
    try {
      const v = JSON.parse(localStorage.getItem(key) || "[]");
      return Array.isArray(v) ? v : [];
    } catch (e) { return []; }
  }
  function writeJson(key, val) {
    try { localStorage.setItem(key, JSON.stringify(val)); } catch (e) {}
  }

  function recordRecent(city) {
    if (!city) return;
    const list = [city, ...readArr(REC_KEY).filter((x) => x !== city)].slice(0, 6);
    writeJson(REC_KEY, list);
  }

  function selectCity(city) {
    const citySel = document.getElementById("dash-city");
    const stateSel = document.getElementById("dash-state");
    const locs = C.parseLocations();
    if (!citySel || !locs || !locs.registry || !locs.registry[city]) return;
    const st = locs.registry[city].state;
    if (stateSel && stateSel.value !== st) {
      stateSel.value = st;
      stateSel.dispatchEvent(new Event("change"));
    }
    citySel.value = city;
    citySel.dispatchEvent(new Event("change"));
    recordRecent(city);
    renderLists();
  }

  function renderChipList(container, items, emptyText) {
    if (!container) return;
    C.clear(container);
    if (!items.length) {
      container.appendChild(C.el("span", "muted-note", emptyText));
      return;
    }
    items.forEach((city) => {
      const btn = C.el("button", "city-toggle-btn", city);
      btn.type = "button";
      btn.addEventListener("click", () => selectCity(city));
      container.appendChild(btn);
    });
  }

  function renderLists() {
    const favs = readArr(FAV_KEY);
    const recents = readArr(REC_KEY);
    const citySel = document.getElementById("dash-city");
    const favBtn = document.getElementById("p9-fav-toggle");
    if (favBtn && citySel) {
      const cur = citySel.value;
      const isFav = favs.includes(cur);
      favBtn.setAttribute("aria-pressed", isFav ? "true" : "false");
      favBtn.textContent = isFav ? `★ Saved: ${cur}` : `☆ Save ${cur}`;
    }
    renderChipList(document.getElementById("p9-fav-list"), favs, "No saved favourite cities yet.");
    renderChipList(document.getElementById("p9-recent-list"), recents, "Select cities to populate recent history.");
  }

  function maybeNotifyBrowser(alerts) {
    if (!("Notification" in window) || Notification.permission !== "granted") return;
    let seen = {};
    try { seen = JSON.parse(localStorage.getItem(SEEN_KEY) || "{}"); } catch (e) {}
    const now = Date.now();
    alerts.forEach((a) => {
      const prevTs = seen[a.dedup_key] || 0;
      if (now - prevTs >= COOLDOWN_MS && a.severity !== "info") {
        try {
          new Notification(`Air Seva Alert — ${a.city}`, { body: a.message });
          seen[a.dedup_key] = now;
        } catch (e) {}
      }
    });
    writeJson(SEEN_KEY, seen);
  }

  async function refreshAlerts() {
    const out = document.getElementById("p9-alerts-list");
    const status = document.getElementById("p9-alerts-status");
    const favs = readArr(FAV_KEY);
    if (!out) return;
    C.clear(out);
    if (!favs.length) {
      out.appendChild(C.el("p", "muted-note", "Save at least one favourite city to check watchlist alerts."));
      if (status) status.textContent = "Watchlist empty.";
      return;
    }
    const modeSel = document.getElementById("dash-mode");
    const profSel = document.getElementById("adv-profile") || document.getElementById("dash-profile");
    const mode = modeSel ? modeSel.value : "live";
    const prof = profSel ? profSel.value : "healthy_adult";
    if (status) status.textContent = "Checking watchlist…";
    try {
      const res = await fetch(`/api/alerts/check?cities=${encodeURIComponent(favs.join(","))}&health_profile=${encodeURIComponent(prof)}&mode=${encodeURIComponent(mode)}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (status) status.textContent = `${data.count} alert(s) across ${data.cities_checked.length} saved hub(s). Background push: unsupported while tab is closed.`;
      if (!data.alerts || !data.alerts.length) {
        out.appendChild(C.el("p", "muted-note", "No active deterioration or threshold alerts for your saved watchlist."));
        return;
      }
      data.alerts.forEach((a) => {
        const row = C.el("div", `p9-alert-item sev-${a.severity || "info"}`);
        row.appendChild(C.el("strong", "", `${a.city} · ${a.type.replace(/_/g, " ")}`));
        row.appendChild(C.el("p", "", a.message));
        row.appendChild(C.el("small", "muted-note", `Target: ${a.target_date} · Source: ${a.source} · Issued: ${a.issued_at}`));
        out.appendChild(row);
      });
      maybeNotifyBrowser(data.alerts);
    } catch (err) {
      if (status) status.textContent = "Unable to check alerts right now.";
      out.appendChild(C.el("p", "muted-note", "Alert service temporarily unavailable."));
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    const citySel = document.getElementById("dash-city");
    const favBtn = document.getElementById("p9-fav-toggle");
    const checkBtn = document.getElementById("p9-check-alerts");
    const notifyBtn = document.getElementById("p9-enable-notify");

    const stateSel = document.getElementById("dash-state");
    const prefsBtn = document.getElementById("p9-save-prefs");
    const prefsNote = document.getElementById("p9-prefs-note");
    // Restore locally saved activity preferences (zero server PII)
    try {
      const savedPrefs = JSON.parse(localStorage.getItem(PREFS_KEY) || "null");
      if (savedPrefs && typeof savedPrefs === "object") {
        if (savedPrefs.profile && document.getElementById("dash-profile")) document.getElementById("dash-profile").value = savedPrefs.profile;
        if (savedPrefs.activity && document.getElementById("dash-activity")) document.getElementById("dash-activity").value = savedPrefs.activity;
        if (savedPrefs.duration && document.getElementById("dash-duration")) document.getElementById("dash-duration").value = savedPrefs.duration;
        if (savedPrefs.intensity !== undefined && document.getElementById("dash-intensity")) document.getElementById("dash-intensity").value = savedPrefs.intensity;
        if (prefsNote) prefsNote.textContent = "Loaded saved activity prefs.";
      }
    } catch (e) {}
    prefsBtn?.addEventListener("click", () => {
      writeJson(PREFS_KEY, {
        profile: document.getElementById("dash-profile")?.value || "healthy_adult",
        activity: document.getElementById("dash-activity")?.value || "general_outdoor",
        duration: document.getElementById("dash-duration")?.value || "30",
        intensity: document.getElementById("dash-intensity")?.value || "",
      });
      if (prefsNote) prefsNote.textContent = "Activity preferences saved locally.";
    });
    if (stateSel) {
      stateSel.addEventListener("change", () => setTimeout(() => {
        if (citySel) recordRecent(citySel.value);
        renderLists();
      }, 20));
    }
    if (citySel) {
      recordRecent(citySel.value);
      citySel.addEventListener("change", () => {
        recordRecent(citySel.value);
        renderLists();
      });
    }
    if (favBtn && citySel) {
      favBtn.addEventListener("click", () => {
        const cur = citySel.value;
        if (!cur) return;
        const favs = readArr(FAV_KEY);
        const next = favs.includes(cur) ? favs.filter((c) => c !== cur) : [...favs, cur].slice(0, 10);
        writeJson(FAV_KEY, next);
        renderLists();
      });
    }
    if (checkBtn) checkBtn.addEventListener("click", refreshAlerts);
    if (notifyBtn) {
      const updateNotifyState = () => {
        if (!("Notification" in window)) {
          notifyBtn.textContent = "Browser Alerts Unsupported";
          notifyBtn.disabled = true;
          return;
        }
        if (Notification.permission === "granted") notifyBtn.textContent = "Browser Alerts Enabled (Tab Open)";
        else if (Notification.permission === "denied") notifyBtn.textContent = "Notifications Blocked in Browser";
      };
      updateNotifyState();
      notifyBtn.addEventListener("click", async () => {
        if (!("Notification" in window)) return;
        try {
          await Notification.requestPermission();
          updateNotifyState();
        } catch (e) {}
      });
    }
    renderLists();
  });
})();
