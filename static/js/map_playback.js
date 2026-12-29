/**
 * AirSeva — Historical Pollution Playback Timeline & Station-Level Monitoring Inspector.
 * - Playback uses ONLY genuine xkdr_cpcb_daily_v3.parquet dates (zero interpolation of missing days).
 * - Station inspector queries read-only /api/stations (genuine v311_cpcb_station_obs rows; zero fake lat/lon).
 * Zero innerHTML, zero inline styles, strict CSP safe.
 */
(function () {
  "use strict";
  const C = window.AirSevaCommon;
  if (!C) return;

  const pb = {
    dates: [],
    years: [],
    idx: 0,
    playing: false,
    timer: null,
    speed: 1,
    compareDate: "",
    active: false,
    loadedYear: "recent",
    frameCache: new Map(),
  };

  function selectedCity() {
    return document.getElementById("dash-city")?.value || "Delhi";
  }

  async function loadDates(yearOpt) {
    const status = document.getElementById("pb-status-text");
    const yearSel = document.getElementById("pb-year-select");
    const scrub = document.getElementById("pb-scrubber");
    const cmpSel = document.getElementById("pb-compare-select");
    const url = yearOpt && yearOpt !== "recent"
      ? `/api/map/playback/dates?year=${encodeURIComponent(yearOpt)}&limit=400`
      : `/api/map/playback/dates?limit=180`;
    try {
      const res = await fetch(url);
      const data = await res.json();
      if (!data.available || !data.dates.length) {
        if (status) status.textContent = "Historical archive unavailable.";
        return;
      }
      pb.dates = data.dates;
      pb.years = data.years_available || [];
      pb.loadedYear = yearOpt || "recent";
      pb.idx = pb.dates.length - 1;

      if (yearSel && yearSel.options.length <= 1) {
        pb.years.slice().reverse().forEach((y) => {
          const opt = C.el("option", "", String(y));
          opt.value = String(y);
          yearSel.appendChild(opt);
        });
      }
      if (scrub) {
        scrub.min = "0";
        scrub.max = String(pb.dates.length - 1);
        scrub.value = String(pb.idx);
        scrub.disabled = false;
      }
      if (cmpSel) {
        C.clear(cmpSel);
        const none = C.el("option", "", "No compare date");
        none.value = "";
        cmpSel.appendChild(none);
        // Offer evenly spaced genuine sample dates + first/last for quick comparison
        const step = Math.max(1, Math.floor(pb.dates.length / 10));
        const picks = new Set([pb.dates[0], pb.dates[pb.dates.length - 1]]);
        for (let i = 0; i < pb.dates.length; i += step) picks.add(pb.dates[i]);
        Array.from(picks).sort().forEach((d) => {
          const opt = C.el("option", "", d);
          opt.value = d;
          cmpSel.appendChild(opt);
        });
        cmpSel.value = pb.compareDate && picks.has(pb.compareDate) ? pb.compareDate : "";
      }
      if (status) {
        const missTxt = data.missing_calendar_days > 0 ? ` (${data.missing_calendar_days} missing calendar days skipped)` : "";
        status.textContent = `${data.returned_count} observed archive dates (${pb.dates[0]} → ${pb.dates[pb.dates.length - 1]})${missTxt}`;
      }
    } catch (err) {
      if (status) status.textContent = "Unable to load historical archive dates.";
    }
  }

  async function showFrame(index) {
    if (!pb.dates.length) return;
    pb.idx = Math.max(0, Math.min(pb.dates.length - 1, index));
    const dateStr = pb.dates[pb.idx];
    const scrub = document.getElementById("pb-scrubber");
    const dateLbl = document.getElementById("pb-current-date");
    const metaEl = document.getElementById("pb-frame-meta");
    const exitBtn = document.getElementById("pb-exit-btn");
    const badgeEl = document.getElementById("pb-mode-badge");
    if (scrub) scrub.value = String(pb.idx);
    if (dateLbl) dateLbl.textContent = dateStr;

    const key = `${dateStr}|${pb.compareDate || ""}`;
    let frame = pb.frameCache.get(key);
    if (!frame) {
      const q = new URLSearchParams({ date: dateStr });
      if (pb.compareDate) q.set("compare", pb.compareDate);
      try {
        const res = await fetch(`/api/map/playback/frame?${q.toString()}`);
        frame = await res.json();
        if (pb.frameCache.size > 48) pb.frameCache.clear();
        pb.frameCache.set(key, frame);
      } catch (e) {
        if (metaEl) metaEl.textContent = `Failed to load archive frame ${dateStr}.`;
        return;
      }
    }

    pb.active = true;
    if (exitBtn) exitBtn.hidden = false;
    if (badgeEl) {
      badgeEl.className = "tag-pill replay";
      badgeEl.textContent = `Historical Observed Archive • ${dateStr}`;
    }
    if (window.AirSevaMapAPI && typeof window.AirSevaMapAPI.setPlaybackFrame === "function") {
      window.AirSevaMapAPI.setPlaybackFrame(frame);
    }

    const city = selectedCity();
    const h = (frame.hubs || {})[city];
    if (metaEl) {
      if (h && h.available) {
        const cmpTxt = (h.delta_from_compare !== null && h.delta_from_compare !== undefined)
          ? ` | Δ ${h.delta_from_compare >= 0 ? "+" : ""}${h.delta_from_compare} vs ${h.compare_date}`
          : "";
        metaEl.textContent = `${city}: ${h.aqi} AQI (${h.category}${h.dominant_pollutant ? `, ${h.dominant_pollutant}` : ""}${h.active_stations ? `, ${h.active_stations} stns` : ""})${cmpTxt} • ${frame.available_hubs}/${frame.total_hubs} hubs recorded`;
      } else {
        metaEl.textContent = `${city}: No valid archive record on ${dateStr} (never interpolated) • ${frame.available_hubs}/${frame.total_hubs} hubs recorded`;
      }
    }
  }

  function stopPlayback() {
    pb.playing = false;
    if (pb.timer) { clearTimeout(pb.timer); pb.timer = null; }
    const playBtn = document.getElementById("pb-play-btn");
    if (playBtn) {
      playBtn.setAttribute("aria-pressed", "false");
      playBtn.textContent = "▶ Play";
    }
  }

  function tick() {
    if (!pb.playing) return;
    if (pb.idx >= pb.dates.length - 1) {
      stopPlayback();
      return;
    }
    showFrame(pb.idx + 1).then(() => {
      if (!pb.playing) return;
      const delay = Math.round(900 / Math.max(0.25, pb.speed));
      pb.timer = setTimeout(tick, delay);
    });
  }

  function exitPlayback() {
    stopPlayback();
    pb.active = false;
    const exitBtn = document.getElementById("pb-exit-btn");
    const badgeEl = document.getElementById("pb-mode-badge");
    const metaEl = document.getElementById("pb-frame-meta");
    if (exitBtn) exitBtn.hidden = true;
    if (badgeEl) {
      badgeEl.className = "tag-pill";
      badgeEl.textContent = "Archive";
    }
    if (metaEl) metaEl.textContent = "Scrub or press Play to inspect genuine past daily CPCB records (never blended with live forecasts).";
    if (window.AirSevaMapAPI && typeof window.AirSevaMapAPI.clearPlaybackFrame === "function") {
      window.AirSevaMapAPI.clearPlaybackFrame();
    }
  }

  // ── Station-Level Monitoring Inspector (Real v311_cpcb_station_obs) ──
  async function loadStations(city) {
    const body = document.getElementById("st-drawer-body");
    const head = document.getElementById("st-drawer-title");
    const note = document.getElementById("st-drawer-note");
    const badge = document.getElementById("map-stations-btn");
    if (!body) return;
    C.clear(body);
    body.appendChild(C.el("p", "muted-note", `Loading real CPCB monitoring stations for ${city}…`));
    try {
      const res = await fetch(`/api/stations?city=${encodeURIComponent(city)}`);
      const data = await res.json();
      C.clear(body);
      if (head) head.textContent = `${city} Monitoring Stations (${data.contributing_station_count || 0} cached)`;
      if (badge) badge.textContent = `Stations (${data.contributing_station_count || 0})`;
      if (note) note.textContent = data.resolution_disclaimer || "";
      if (!data.available || !data.stations || !data.stations.length) {
        body.appendChild(C.el("p", "muted-note", data.note || "No station-level snapshots cached yet for this city."));
        return;
      }
      body.appendChild(C.el("p", "muted-note", data.note || ""));
      const tblWrap = C.el("div", "an-table-wrap");
      const tbl = C.el("table", "data-table st-table");
      const thead = C.el("thead");
      const htr = C.el("tr");
      ["Station Name", "Freshness", "Obs Time (IST)", "Measured Pollutants", "Missing", "Source"].forEach((h) => {
        htr.appendChild(C.el("th", "", h));
      });
      thead.appendChild(htr);
      tbl.appendChild(thead);
      const tbody = C.el("tbody");
      data.stations.forEach((st) => {
        const tr = C.el("tr");
        tr.appendChild(C.el("td", "st-name-cell", st.station));
        const frCls = st.freshness_status === "fresh" ? "tag-pill obs" : (st.freshness_status === "stale" ? "tag-pill replay" : "tag-pill");
        const frTd = C.el("td");
        frTd.appendChild(C.el("span", frCls, `${st.freshness_status}${st.age_hours != null ? ` (${st.age_hours}h)` : ""}`));
        tr.appendChild(frTd);
        tr.appendChild(C.el("td", "", String(st.last_update_ist || "—").slice(0, 16).replace("T", " ")));
        const measParts = st.present_pollutants.map((p) => {
          const m = st.measurements[p];
          const si = m && m.sub_index_avg != null ? `SI ${m.sub_index_avg}` : "";
          const c = m && m.conc_estimate != null ? `${m.conc_estimate}` : "";
          return `${p}: ${c || si}`;
        });
        tr.appendChild(C.el("td", "", measParts.join(" · ") || "—"));
        tr.appendChild(C.el("td", "muted-note", (st.missing_pollutants || []).join(", ") || "None"));
        tr.appendChild(C.el("td", "muted-note", st.source || "OGD CPCB"));
        tbody.appendChild(tr);
      });
      tbl.appendChild(tbody);
      tblWrap.appendChild(tbl);
      body.appendChild(tblWrap);
    } catch (e) {
      C.clear(body);
      body.appendChild(C.el("p", "muted-note", "Unable to inspect station observations right now."));
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    const scrub = document.getElementById("pb-scrubber");
    const playBtn = document.getElementById("pb-play-btn");
    const prevBtn = document.getElementById("pb-prev-btn");
    const nextBtn = document.getElementById("pb-next-btn");
    const speedSel = document.getElementById("pb-speed-select");
    const yearSel = document.getElementById("pb-year-select");
    const cmpSel = document.getElementById("pb-compare-select");
    const exitBtn = document.getElementById("pb-exit-btn");

    loadDates("recent");

    scrub?.addEventListener("input", () => {
      stopPlayback();
      showFrame(Number(scrub.value));
    });
    prevBtn?.addEventListener("click", () => { stopPlayback(); showFrame(pb.idx - 1); });
    nextBtn?.addEventListener("click", () => { stopPlayback(); showFrame(pb.idx + 1); });
    playBtn?.addEventListener("click", () => {
      if (pb.playing) {
        stopPlayback();
      } else if (pb.dates.length) {
        if (pb.idx >= pb.dates.length - 1) pb.idx = 0;
        pb.playing = true;
        playBtn.setAttribute("aria-pressed", "true");
        playBtn.textContent = "❚❚ Pause";
        tick();
      }
    });
    speedSel?.addEventListener("change", () => { pb.speed = Number(speedSel.value) || 1; });
    yearSel?.addEventListener("change", async () => {
      stopPlayback();
      await loadDates(yearSel.value);
      if (pb.active) showFrame(pb.dates.length - 1);
    });
    cmpSel?.addEventListener("change", () => {
      pb.compareDate = cmpSel.value;
      if (pb.active) showFrame(pb.idx);
    });
    exitBtn?.addEventListener("click", exitPlayback);

    document.addEventListener("airseva:map-layer-change", (ev) => {
      if (ev.detail && ev.detail.mode !== "playback" && pb.active) {
        stopPlayback();
        pb.active = false;
        if (exitBtn) exitBtn.hidden = true;
        const badgeEl = document.getElementById("pb-mode-badge");
        if (badgeEl) {
          badgeEl.className = "tag-pill";
          badgeEl.textContent = "Archive Ready (Separate from Live)";
        }
      }
    });

    // Station inspector drawer toggle (native <details> or explicit panel)
    const stBtn = document.getElementById("map-stations-btn");
    const stPanel = document.getElementById("station-inspector-panel");
    const stClose = document.getElementById("st-drawer-close");
    stBtn?.addEventListener("click", () => {
      if (!stPanel) return;
      const opening = stPanel.hidden;
      stPanel.hidden = !opening;
      stBtn.setAttribute("aria-expanded", opening ? "true" : "false");
      if (opening) {
        loadStations(selectedCity());
        const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        stPanel.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "nearest" });
      }
    });
    stClose?.addEventListener("click", () => {
      if (stPanel) stPanel.hidden = true;
      stBtn?.setAttribute("aria-expanded", "false");
    });

    const onCityChanged = () => {
      const city = selectedCity();
      if (pb.active) showFrame(pb.idx);
      loadStations(city);
    };
    document.getElementById("dash-city")?.addEventListener("change", () => setTimeout(onCityChanged, 30));
    document.getElementById("dash-state")?.addEventListener("change", () => setTimeout(onCityChanged, 40));
    setTimeout(() => loadStations(selectedCity()), 180);
  });
})();
