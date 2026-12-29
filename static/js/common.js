/**
 * AirSeva V3.12 shared DOM, theme, mobile nav, and location cascade utilities (zero innerHTML).
 */
(function () {
  "use strict";

  function initThemeToggle() {
    const btn = document.getElementById("theme-toggle");
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (!btn || !meta) return;

    function getTheme() {
      const val = meta.getAttribute("content");
      if (val === "dark" || val === "light") return val;
      return window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
    }

    function syncLabel() {
      const t = getTheme();
      btn.setAttribute("aria-label", t === "dark" ? "Switch to light color theme" : "Switch to dark color theme");
    }

    btn.addEventListener("click", () => {
      const next = getTheme() === "dark" ? "light" : "dark";
      meta.setAttribute("content", next);
      try {
        localStorage.setItem("color-scheme", next);
      } catch (e) {}
      syncLabel();
    });
    syncLabel();
  }

  function initMobileNav() {
    const btn = document.getElementById("menu-toggle");
    const nav = document.getElementById("primary-nav");
    if (!btn || !nav) return;
    btn.addEventListener("click", () => {
      const open = nav.classList.toggle("is-open");
      btn.setAttribute("aria-expanded", open ? "true" : "false");
    });
  }

  function parseLocations() {
    const node = document.getElementById("locationsData");
    if (!node) return null;
    try {
      return JSON.parse(node.textContent || "{}");
    } catch (e) {
      return null;
    }
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function svgEl(tag, attrs, text) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v !== null && v !== undefined) node.setAttribute(k, String(v));
      }
    }
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clear(node) {
    if (!node) return;
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function populateBullets(listEl, items) {
    clear(listEl);
    if (!listEl || !Array.isArray(items)) return;
    items.forEach((item) => listEl.appendChild(el("li", "", item)));
  }

  const CITY_KEY = "airseva_city";

  function loadSelectedCity(locations, fallbackCity) {
    try {
      const qCity = new URLSearchParams(window.location.search).get("city");
      if (qCity && locations && locations.registry && locations.registry[qCity]) {
        return qCity;
      }
      const saved = localStorage.getItem(CITY_KEY);
      if (saved && locations && locations.registry && locations.registry[saved]) {
        return saved;
      }
    } catch (e) {}
    return fallbackCity;
  }

  function saveSelectedCity(city) {
    if (!city) return;
    try {
      localStorage.setItem(CITY_KEY, String(city));
    } catch (e) {}
  }

  function wireStateCity(locations, stateSel, citySel, defaultCity, onChange) {
    if (!locations || !locations.states || !stateSel || !citySel) return;
    const initialCity = loadSelectedCity(locations, defaultCity);
    clear(stateSel);
    locations.states.forEach((s) => {
      const opt = el("option", "", `${s.state} (${s.cities.length})`);
      opt.value = s.state;
      stateSel.appendChild(opt);
    });

    const reg = locations.registry || {};
    const defMeta = reg[initialCity] || (locations.states[0] && locations.states[0].cities[0]);
    if (defMeta) stateSel.value = defMeta.state;

    function fillCities(preferredCity) {
      const st = locations.states.find((s) => s.state === stateSel.value) || locations.states[0];
      clear(citySel);
      if (!st) return;
      st.cities.forEach((c) => {
        const tag = c.supported_for_prediction ? `${c.station_count} stns` : "Unverified";
        const opt = el("option", "", `${c.city} (${tag})`);
        opt.value = c.city;
        citySel.appendChild(opt);
      });
      if (preferredCity && st.cities.some((c) => c.city === preferredCity)) {
        citySel.value = preferredCity;
      } else if (st.cities.length > 0) {
        citySel.value = st.cities[0].city;
      }
    }

    fillCities(initialCity);

    stateSel.addEventListener("change", () => {
      fillCities(null);
      saveSelectedCity(citySel.value);
      if (typeof onChange === "function") onChange(citySel.value);
    });
    citySel.addEventListener("change", () => {
      saveSelectedCity(citySel.value);
      if (typeof onChange === "function") onChange(citySel.value);
    });
  }

  function initLanguagePack() {
    const sel = document.getElementById("lang-select");
    if (!sel) return;
    let saved = "en";
    try {
      const s = localStorage.getItem("airseva_lang");
      if (s === "en" || s === "hi" || s === "te") saved = s;
    } catch (e) {}
    sel.value = saved;

    async function applyLang(code) {
      try {
        const res = await fetch(`/api/i18n/pack?lang=${encodeURIComponent(code)}`);
        if (!res.ok) return;
        const data = await res.json();
        const labels = data.labels || {};
        document.querySelectorAll("[data-i18n]").forEach((node) => {
          const k = node.getAttribute("data-i18n");
          if (k && labels[k]) node.textContent = labels[k];
        });
        document.documentElement.lang = data.lang || "en";
      } catch (e) {}
    }

    if (saved !== "en") applyLang(saved);
    sel.addEventListener("change", () => {
      const next = sel.value === "hi" || sel.value === "te" ? sel.value : "en";
      try { localStorage.setItem("airseva_lang", next); } catch (e) {}
      applyLang(next);
    });
  }

  function formatLocationHeading(locations, city) {
    if (!city) return "—";
    const reg = (locations && locations.registry) || {};
    const st = (reg[city] && reg[city].state) || "";
    return st ? `${st} → ${city}` : String(city);
  }

  function wireSearchableStateCity(locations, stateSel, citySel, defaultCity, onChange, opts) {
    if (!locations || !locations.states || !stateSel || !citySel) return null;
    const options = opts || {};
    const allowCrossState = options.allowCrossState !== false;

    // Preserve native <select> wiring, localStorage persistence, and all external listeners
    wireStateCity(locations, stateSel, citySel, defaultCity, onChange);

    const parent = citySel.parentNode;
    if (!parent) return null;

    // Upgrade citySel in place into an accessible searchable combobox (no redundant search input)
    citySel.classList.add("visually-hidden");
    citySel.setAttribute("tabindex", "-1");
    citySel.setAttribute("aria-hidden", "true");

    const combo = el("div", options.compact ? "as-city-combo is-compact" : "as-city-combo");
    const inp = el("input", options.compact ? "as-city-input map-search-input" : "as-city-input");
    const listId = `${citySel.id || "as-city"}-listbox`;
    inp.type = "search";
    inp.id = `${citySel.id || "as-city"}-search`;
    inp.setAttribute("role", "combobox");
    inp.setAttribute("aria-autocomplete", "list");
    inp.setAttribute("aria-expanded", "false");
    inp.setAttribute("aria-controls", listId);
    inp.setAttribute("aria-label", options.ariaLabel || "Search and select city");
    inp.placeholder = options.placeholder || "Search city…";
    inp.autocomplete = "off";

    const chev = el("span", "as-city-chevron", "▾");
    chev.setAttribute("aria-hidden", "true");

    const ul = el("ul", "as-city-listbox");
    ul.id = listId;
    ul.setAttribute("role", "listbox");
    ul.setAttribute("aria-label", "Available supported cities");
    ul.hidden = true;

    combo.appendChild(inp);
    combo.appendChild(chev);
    combo.appendChild(ul);
    parent.insertBefore(combo, citySel);

    // Point any <label for="...city"> to the visible combobox input
    const lbl = citySel.id ? document.querySelector(`label[for="${citySel.id}"]`) : null;
    if (lbl) lbl.setAttribute("for", inp.id);

    const reg = locations.registry || {};
    let activeIdx = -1;
    let currentItems = [];

    function syncInputFromSelect() {
      inp.value = citySel.value || "";
    }

    function closeList(restoreValue) {
      ul.hidden = true;
      inp.setAttribute("aria-expanded", "false");
      activeIdx = -1;
      if (restoreValue) syncInputFromSelect();
    }

    function setActive(nextIdx) {
      const btns = ul.querySelectorAll(".as-city-opt");
      if (!btns.length) {
        activeIdx = -1;
        return;
      }
      activeIdx = (nextIdx + btns.length) % btns.length;
      btns.forEach((b, i) => {
        b.classList.toggle("is-active", i === activeIdx);
        b.setAttribute("aria-selected", i === activeIdx ? "true" : "false");
      });
      btns[activeIdx].scrollIntoView({ block: "nearest" });
    }

    function selectCityValue(city, fireChange) {
      const meta = reg[city];
      if (!meta) return false;
      const stateChanged = stateSel.value !== meta.state;
      if (stateChanged) {
        stateSel.value = meta.state;
        // Refill city options silently for the new state without double-firing onChange
        const stObj = locations.states.find((s) => s.state === meta.state);
        clear(citySel);
        if (stObj) {
          stObj.cities.forEach((c) => {
            const tag = c.supported_for_prediction ? `${c.station_count} stns` : "Unverified";
            const opt = el("option", "", `${c.city} (${tag})`);
            opt.value = c.city;
            citySel.appendChild(opt);
          });
        }
      }
      citySel.value = city;
      saveSelectedCity(city);
      syncInputFromSelect();
      closeList(false);
      if (fireChange) {
        citySel.dispatchEvent(new Event("change", { bubbles: true }));
      }
      return true;
    }

    function renderList(filterText) {
      clear(ul);
      currentItems = [];
      activeIdx = -1;
      const stObj = locations.states.find((s) => s.state === stateSel.value) || locations.states[0];
      const curCityLower = String(citySel.value || "").toLowerCase();
      const rawQ = String(filterText || "").trim().toLowerCase();
      // When input equals current city, show all cities in the selected state for quick switching
      const q = !rawQ || rawQ === curCityLower ? "" : rawQ;

      const stateCities = (stObj && stObj.cities) || [];
      const inState = stateCities.filter((c) => !q || c.city.toLowerCase().includes(q));
      const otherState = allowCrossState && q
        ? Object.values(reg)
            .filter((r) => r.state !== stateSel.value && (r.city.toLowerCase().includes(q) || r.state.toLowerCase().includes(q)))
            .sort((a, b) => a.state.localeCompare(b.state) || a.city.localeCompare(b.city))
        : [];

      const hdr = el("li", "as-city-group-hdr", stObj ? `${stObj.state} (${inState.length})` : "Cities");
      hdr.setAttribute("role", "presentation");
      ul.appendChild(hdr);

      inState.forEach((c) => {
        const li = el("li");
        li.setAttribute("role", "presentation");
        const tag = c.supported_for_prediction ? `${c.station_count} stns` : "Unverified";
        const btn = el("button", "as-city-opt", `${c.city} (${tag})`);
        btn.type = "button";
        btn.setAttribute("role", "option");
        btn.setAttribute("aria-selected", c.city === citySel.value ? "true" : "false");
        if (c.city === citySel.value) btn.classList.add("is-current");
        btn.addEventListener("mousedown", (ev) => {
          ev.preventDefault();
          selectCityValue(c.city, true);
        });
        li.appendChild(btn);
        ul.appendChild(li);
        currentItems.push(c.city);
      });

      if (otherState.length) {
        const oh = el("li", "as-city-group-hdr", "Other States / UTs");
        oh.setAttribute("role", "presentation");
        ul.appendChild(oh);
        otherState.slice(0, 12).forEach((r) => {
          const li = el("li");
          li.setAttribute("role", "presentation");
          const btn = el("button", "as-city-opt", `${r.state} → ${r.city}`);
          btn.type = "button";
          btn.setAttribute("role", "option");
          btn.setAttribute("aria-selected", "false");
          btn.addEventListener("mousedown", (ev) => {
            ev.preventDefault();
            selectCityValue(r.city, true);
          });
          li.appendChild(btn);
          ul.appendChild(li);
          currentItems.push(r.city);
        });
      }

      if (!inState.length && !otherState.length) {
        const empty = el("li", "as-city-empty", `No supported city matching "${String(filterText || "").trim()}".`);
        empty.setAttribute("role", "presentation");
        ul.appendChild(empty);
      }

      ul.hidden = false;
      inp.setAttribute("aria-expanded", "true");
    }

    function submitQuery(onInvalid) {
      const q = (inp.value || "").trim().toLowerCase();
      if (!q) {
        closeList(true);
        if (citySel.value) citySel.dispatchEvent(new Event("change", { bubbles: true }));
        return { ok: true, city: citySel.value };
      }
      if (activeIdx >= 0 && currentItems[activeIdx]) {
        const chosen = currentItems[activeIdx];
        selectCityValue(chosen, true);
        return { ok: true, city: chosen };
      }
      const stObj = locations.states.find((s) => s.state === stateSel.value);
      const inStateExact = stObj && stObj.cities.find((c) => c.city.toLowerCase() === q);
      const inStatePartial = stObj ? stObj.cities.filter((c) => c.city.toLowerCase().includes(q)) : [];
      const anyExact = Object.keys(reg).find((c) => c.toLowerCase() === q);
      const anyPartial = allowCrossState ? Object.keys(reg).filter((c) => c.toLowerCase().includes(q)) : [];
      const match = (inStateExact && inStateExact.city)
        || anyExact
        || (inStatePartial.length === 1 ? inStatePartial[0].city : null)
        || (anyPartial.length === 1 ? anyPartial[0] : null);
      if (match) {
        selectCityValue(match, true);
        return { ok: true, city: match };
      }
      closeList(false);
      if (typeof onInvalid === "function") onInvalid(inp.value.trim());
      return { ok: false, query: inp.value.trim() };
    }

    inp.addEventListener("focus", () => {
      inp.select();
      renderList("");
    });
    inp.addEventListener("input", () => renderList(inp.value));
    inp.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowDown") {
        ev.preventDefault();
        if (ul.hidden) renderList(inp.value);
        setActive(activeIdx + 1);
      } else if (ev.key === "ArrowUp") {
        ev.preventDefault();
        if (ul.hidden) renderList(inp.value);
        setActive(activeIdx - 1);
      } else if (ev.key === "Enter") {
        ev.preventDefault();
        submitQuery(options.onInvalid);
      } else if (ev.key === "Escape") {
        closeList(true);
      }
    });
    inp.addEventListener("blur", () => {
      setTimeout(() => {
        if (!combo.contains(document.activeElement)) closeList(true);
      }, 120);
    });

    stateSel.addEventListener("change", () => {
      syncInputFromSelect();
      if (!ul.hidden) renderList("");
    });
    citySel.addEventListener("change", syncInputFromSelect);
    syncInputFromSelect();

    const api = {
      input: inp,
      selectCity: (city, fireChange) => selectCityValue(city, fireChange),
      syncFromSelect: syncInputFromSelect,
      submitQuery,
    };
    citySel._asCombo = api;
    return api;
  }

  document.addEventListener("DOMContentLoaded", () => {
    initThemeToggle();
    initMobileNav();
    initLanguagePack();
  });

  window.AirSevaCommon = {
    parseLocations,
    el,
    svgEl,
    clear,
    populateBullets,
    wireStateCity,
    wireSearchableStateCity,
    formatLocationHeading,
    loadSelectedCity,
    saveSelectedCity,
  };
})();
