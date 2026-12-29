/**
 * AirSeva Reusable Multi-Select Profile Sync (Dashboard "/" & Planner "/planner").
 * Upgrades single-choice profile controls to multi-select checkboxes with
 * "No Known Condition", "Not Sure", and a shortcut to "Other Health Condition" search
 * on /health-intelligence, while keeping the legacy <select> synced to the highest
 * sensitivity key so existing avatar/map/calendar endpoints stay 100% compatible.
 * Zero innerHTML; zero inline styles; zero server storage.
 */
(function () {
  "use strict";
  const C = window.AirSevaCommon;
  if (!C) return;

  const SENS_RANK = {
    asthma: 2,
    respiratory: 2,
    cardiovascular: 2,
    pregnant: 2,
    children: 1,
    elderly: 1,
    pollution_sensitive: 1,
    not_sure: 1,
    healthy_adult: 0,
    no_known_condition: 0,
  };

  function wireWidget(root) {
    const targetId = root.getAttribute("data-sync-select");
    const statusId = root.getAttribute("data-status-id");
    const targetSel = targetId ? document.getElementById(targetId) : null;
    const statusEl = statusId ? document.getElementById(statusId) : null;
    if (!targetSel) return;

    const deferAuto = root.getAttribute("data-defer-auto") === "true";
    const boxes = Array.from(root.querySelectorAll('input[type="checkbox"]'));
    const noKnownEl = boxes.find((b) => b.value === "no_known_condition");
    const notSureEl = boxes.find((b) => b.value === "not_sure");

    function applySync(changed) {
      if (changed === noKnownEl && noKnownEl && noKnownEl.checked) {
        boxes.forEach((b) => { if (b !== noKnownEl) b.checked = false; });
      } else if (changed && changed !== noKnownEl && changed.checked && noKnownEl) {
        noKnownEl.checked = false;
      }

      const checked = boxes.filter((b) => b.checked);
      if (!checked.length) {
        if (targetSel.value !== "healthy_adult") {
          targetSel.value = "healthy_adult";
          if (!deferAuto) targetSel.dispatchEvent(new Event("change"));
        }
        if (statusEl) statusEl.textContent = "Baseline: general adult (no conditions selected).";
        if (changed && deferAuto) root.dispatchEvent(new CustomEvent("airseva:profiles-dirty", { bubbles: true }));
        return;
      }

      const best = checked.slice().sort((a, b) => (SENS_RANK[b.value] || 0) - (SENS_RANK[a.value] || 0))[0];
      let legacyVal = best.value;
      if (legacyVal === "no_known_condition") legacyVal = "healthy_adult";
      if (legacyVal === "not_sure") legacyVal = "pollution_sensitive";
      if (!Array.from(targetSel.options).some((o) => o.value === legacyVal)) {
        legacyVal = "healthy_adult";
      }
      if (targetSel.value !== legacyVal) {
        targetSel.value = legacyVal;
        if (!deferAuto) targetSel.dispatchEvent(new Event("change"));
      }
      const names = checked.map((b) => b.getAttribute("data-label") || b.value);
      const nsTag = (notSureEl && notSureEl.checked) ? " · cautious baseline active" : "";
      if (statusEl) {
        statusEl.textContent = `Selected (${checked.length}): ${names.join(", ")}${nsTag}`;
      }
      if (changed && deferAuto) root.dispatchEvent(new CustomEvent("airseva:profiles-dirty", { bubbles: true }));
    }

    // Initialize from existing select value if set
    const initVal = targetSel.value || "healthy_adult";
    const matchBox = boxes.find((b) => b.value === initVal) || (initVal === "healthy_adult" ? noKnownEl : null);
    if (matchBox) matchBox.checked = true;
    applySync(null);

    boxes.forEach((b) => b.addEventListener("change", () => applySync(b)));
  }

  document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll("[data-multi-profile-widget]").forEach(wireWidget);
  });
})();
