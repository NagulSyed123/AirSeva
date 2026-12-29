/**
 * AirSeva Voice — Multilingual Grounded Floating Assistant
 * (Zero innerHTML, Zero inline styles, Push-to-Talk Only, Separate Display vs Spoken Text).
 *
 * Modular layers:
 * 1. Capability & Voice Detector (Web Speech STT / SpeechSynthesis TTS per EN/HI/TE — never overclaims!)
 * 2. Audio Controls (speech speed, dynamic voice picker, Stop Speaking, per-message Replay, Mic Status)
 * 3. Push-to-Talk STT Controller (continuous=false, consent-gated, visible transcription)
 * 4. Grounded Backend Client (POST /api/voice/query — stateless, stops prior speech on new question)
 * 5. Accessible UI Controller (native non-modal <dialog popover="manual">, Escape dismiss, session-only log)
 */
(function () {
  "use strict";
  const C = window.AirSevaCommon;
  if (!C) return;

  const LOCALES = { en: "en-IN", hi: "hi-IN", te: "te-IN" };
  const CHIPS = {
    en: ["Current AQI in Amaravati", "Tomorrow's AQI in Delhi", "Can I walk in Delhi with asthma?", "Weather in Bengaluru", "Open Activity Planner"],
    hi: ["अमरावती में अभी AQI क्या है?", "मुंबई का कल का AQI", "क्या मैं दमा के साथ दिल्ली में टहल सकता हूँ?", "बेंगलुरु का मौसम", "प्लानर खोलो"],
    te: ["అమరావతిలో ప్రస్తుత AQI ఎంత?", "ముంబై రేపటి AQI", "ఆస్తమాతో ఢిల్లీలో నడవవచ్చా?", "బెంగళూరు వాతావరణం", "ప్లానర్ తెరవండి"],
  };
  const GREETING = {
    en: "Hi! I am AirSeva Voice. I answer strictly from verified AirSeva APIs (AQI, forecasts, weather, health precautions, and navigation). Type below or tap the mic for push-to-talk.",
    hi: "नमस्ते! मैं AirSeva Voice हूँ। मैं केवल सत्यापित AirSeva API से AQI, पूर्वानुमान, मौसम, स्वास्थ्य सलाह और नेविगेशन की जानकारी देता हूँ।",
    te: "నమస్కారం! నేను AirSeva Voice. నేను AirSevaలోని వాస్తవిక AQI, అంచనాలు, వాతావరణం, ఆరోగ్య సలహాలు మరియు పేజీ నావిగేషన్‌ను మాత్రమే అందిస్తాను.",
  };

  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition || null;
  let rec = null;
  let isListening = false;
  let activeAbort = null;
  let sessionHistory = []; // strictly in-memory, cleared on Reset or tab close!

  function currentLang() {
    return document.getElementById("av-lang")?.value || "en";
  }

  function currentRate() {
    const raw = Number(document.getElementById("av-rate")?.value || 0.98);
    if (!Number.isFinite(raw)) return 0.98;
    return Math.max(0.7, Math.min(1.5, raw));
  }

  function currentCityContext() {
    const ids = ["dash-city", "fc-city", "pl-city", "hi-city"];
    for (const id of ids) {
      const el = document.getElementById(id);
      if (el && el.value) return el.value;
    }
    return "Delhi";
  }

  function currentModeContext() {
    const ids = ["dash-mode", "fc-mode", "pl-mode", "hi-mode"];
    for (const id of ids) {
      const el = document.getElementById(id);
      if (el && el.value === "replay") return "replay";
    }
    return "live";
  }

  function getVoicesForLang(lang) {
    if (!("speechSynthesis" in window)) return [];
    const voices = window.speechSynthesis.getVoices() || [];
    const prefix = lang === "hi" ? "hi" : (lang === "te" ? "te" : "en");
    // Prefer Indian locales first (en-IN / hi-IN / te-IN)
    return voices
      .filter((v) => String(v.lang || "").toLowerCase().startsWith(prefix))
      .sort((a, b) => {
        const aIn = String(a.lang || "").toLowerCase().includes("-in") ? 0 : 1;
        const bIn = String(b.lang || "").toLowerCase().includes("-in") ? 0 : 1;
        return aIn - bIn || String(a.name).localeCompare(String(b.name));
      });
  }

  function populateVoicePicker() {
    const sel = document.getElementById("av-voice-select");
    if (!sel) return;
    const prev = sel.value;
    const lang = currentLang();
    C.clear(sel);
    if (!("speechSynthesis" in window)) {
      const opt = C.el("option", "", "Text only (no TTS)");
      opt.value = "";
      sel.appendChild(opt);
      sel.disabled = true;
      return;
    }
    const matches = getVoicesForLang(lang);
    if (!matches.length) {
      const opt = C.el("option", "", lang === "en" ? "System default voice" : `No ${lang.toUpperCase()} voice (text fallback)`);
      opt.value = "";
      sel.appendChild(opt);
      sel.disabled = lang !== "en";
      return;
    }
    sel.disabled = false;
    matches.forEach((v) => {
      const opt = C.el("option", "", `${v.name} (${v.lang})`);
      opt.value = v.voiceURI || v.name;
      sel.appendChild(opt);
    });
    if (prev && matches.some((v) => (v.voiceURI || v.name) === prev)) {
      sel.value = prev;
    }
  }

  function checkTtsVoice(lang) {
    if (!("speechSynthesis" in window)) return { ok: false, voice: null, reason: "Text-to-speech is unavailable in this browser; text replies remain available." };
    const allVoices = window.speechSynthesis.getVoices() || [];
    const matches = getVoicesForLang(lang);
    if (!matches.length && allVoices.length > 0 && lang !== "en") {
      return { ok: false, voice: null, reason: `No ${lang.toUpperCase()} speech voice installed in this browser — text replies still work cleanly.` };
    }
    const chosenId = document.getElementById("av-voice-select")?.value || "";
    const picked = (chosenId && matches.find((v) => (v.voiceURI || v.name) === chosenId)) || matches[0] || null;
    return { ok: Boolean(picked || allVoices.length === 0), voice: picked, reason: "" };
  }

  function setMicStatus(label, tone) {
    const pill = document.getElementById("av-mic-status");
    if (!pill) return;
    pill.textContent = `Mic: ${label}`;
    pill.className = `av-mic-pill${tone ? ` is-${tone}` : ""}`;
  }

  function updateCapabilityNote() {
    const note = document.getElementById("av-cap-note");
    const micBtn = document.getElementById("av-mic-btn");
    const consent = document.getElementById("av-stt-consent");
    populateVoicePicker();
    if (!note) return;
    const lang = currentLang();
    const parts = [];
    if (!SpeechRec) {
      parts.push("Voice mic unavailable in this browser — use text input below.");
      if (micBtn) micBtn.disabled = true;
      setMicStatus("Unavailable", "warn");
    } else {
      if (micBtn) micBtn.disabled = false;
      if (!isListening) {
        if (consent && consent.checked) setMicStatus("Ready", "ready");
        else setMicStatus("Consent needed", "");
      }
    }
    const tts = checkTtsVoice(lang);
    if (!tts.ok && tts.reason) parts.push(tts.reason);
    note.textContent = parts.join(" ");
  }

  function renderChips() {
    const wrap = document.getElementById("av-chips");
    if (!wrap) return;
    C.clear(wrap);
    (CHIPS[currentLang()] || CHIPS.en).forEach((txt) => {
      const b = C.el("button", "av-chip", txt);
      b.type = "button";
      b.addEventListener("click", () => submitQuery(txt, false));
      wrap.appendChild(b);
    });
  }

  function stopSpeaking() {
    if ("speechSynthesis" in window) {
      try { window.speechSynthesis.cancel(); } catch (_) {}
    }
    const stopBtn = document.getElementById("av-stop-tts");
    if (stopBtn) stopBtn.hidden = true;
  }

  function pickSpokenPayload(spokenDefault, spokenIntl, lang, voice) {
    if (lang === "en" && voice && !String(voice.lang || "").toLowerCase().includes("-in") && spokenIntl) {
      return spokenIntl;
    }
    return spokenDefault || "";
  }

  function speakText(spokenDefault, spokenIntl, lang) {
    if (!("speechSynthesis" in window)) return;
    const vInfo = checkTtsVoice(lang);
    if (!vInfo.ok) {
      updateCapabilityNote();
      return;
    }
    const text = pickSpokenPayload(spokenDefault, spokenIntl, lang, vInfo.voice);
    if (!text) return;
    stopSpeaking();
    try {
      const u = new SpeechSynthesisUtterance(text);
      u.lang = (vInfo.voice && vInfo.voice.lang) || LOCALES[lang] || "en-IN";
      if (vInfo.voice) u.voice = vInfo.voice;
      u.rate = currentRate();
      const stopBtn = document.getElementById("av-stop-tts");
      u.onstart = () => { if (stopBtn) stopBtn.hidden = false; };
      u.onend = () => { if (stopBtn) stopBtn.hidden = true; };
      u.onerror = () => { if (stopBtn) stopBtn.hidden = true; };
      window.speechSynthesis.speak(u);
    } catch (_) {}
  }

  function appendMessage(role, text, meta, action, clarifications, speechMeta, heardFromMic) {
    sessionHistory.push({ role, text });
    const box = document.getElementById("av-messages");
    if (!box) return;
    const div = C.el("div", `av-msg ${role === "user" ? "is-user" : "is-bot"}`);
    if (role === "user" && heardFromMic) {
      div.appendChild(C.el("span", "av-msg-heard", "Heard via mic:"));
    }
    div.appendChild(document.createTextNode(String(text || "")));
    if (meta) div.appendChild(C.el("span", "av-msg-meta", meta));

    const actRow = C.el("div", "av-msg-actions");
    if (role === "bot" && speechMeta && (speechMeta.spokenDefault || speechMeta.spokenIntl)) {
      const rep = C.el("button", "av-replay-btn", "Replay");
      rep.type = "button";
      rep.setAttribute("aria-label", "Replay spoken response");
      rep.addEventListener("click", () => speakText(speechMeta.spokenDefault, speechMeta.spokenIntl, speechMeta.lang || currentLang()));
      actRow.appendChild(rep);
    }
    if (action && action.type === "navigate_confirm" && action.url) {
      const a = C.el("a", "av-action-btn", `Confirm: ${action.label}`);
      a.href = action.url;
      actRow.appendChild(a);
    }
    if (Array.isArray(clarifications)) {
      clarifications.forEach((c) => {
        if (c.action_url) {
          const a = C.el("a", "av-action-btn", c.label);
          a.href = c.action_url;
          actRow.appendChild(a);
        } else if (c.query) {
          const b = C.el("button", "av-action-btn", c.label);
          b.type = "button";
          b.addEventListener("click", () => submitQuery(c.query, false));
          actRow.appendChild(b);
        }
      });
    }
    if (actRow.childNodes.length) div.appendChild(actRow);
    box.appendChild(div);
    box.scrollTop = box.scrollHeight;
  }

  async function submitQuery(raw, fromMic) {
    const q = String(raw || "").trim();
    if (!q) return;
    // Always stop previous speech immediately when the user starts another question!
    stopSpeaking();
    const lang = currentLang();
    appendMessage("user", q, fromMic ? "Voice transcription" : "", null, null, null, Boolean(fromMic));
    const input = document.getElementById("av-text-input");
    if (input) input.value = "";

    if (activeAbort) activeAbort.abort();
    activeAbort = new AbortController();

    try {
      const res = await fetch("/api/voice/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: activeAbort.signal,
        body: JSON.stringify({
          query: q,
          lang,
          city: currentCityContext(),
          mode: currentModeContext(),
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const d = await res.json();
      const prov = d.provenance || {};
      const meta = `${prov.data_source || "AirSeva"} · ${prov.record_status || d.mode || "grounded"} · No external LLM`;
      const speechMeta = {
        spokenDefault: d.spoken_text || "",
        spokenIntl: d.spoken_text_intl || d.spoken_text || "",
        lang: d.lang || lang,
      };
      appendMessage("bot", d.display_text || d.spoken_text || "Data unavailable.", meta, d.action, d.clarification, speechMeta, false);
      speakText(speechMeta.spokenDefault, speechMeta.spokenIntl, speechMeta.lang);
    } catch (e) {
      if (e && e.name === "AbortError") return;
      appendMessage("bot", "Unable to reach AirSeva right now. Zero fabricated values displayed.", "Network/API error");
    }
  }

  function setListeningUi(on, msg) {
    isListening = on;
    const bar = document.getElementById("av-listen-bar");
    const interim = document.getElementById("av-interim");
    const mic = document.getElementById("av-mic-btn");
    if (bar) bar.hidden = !on;
    if (interim && msg) interim.textContent = msg;
    if (mic) {
      mic.classList.toggle("is-listening", on);
      mic.setAttribute("aria-pressed", on ? "true" : "false");
      mic.setAttribute("aria-label", on ? "Stop listening" : "Start voice input");
    }
    if (on) {
      setMicStatus("Listening…", "listening");
    } else {
      const consent = document.getElementById("av-stt-consent");
      setMicStatus(!SpeechRec ? "Unavailable" : (consent && consent.checked ? "Ready" : "Consent needed"), SpeechRec && consent && consent.checked ? "ready" : "");
    }
  }

  function stopListening() {
    if (rec) {
      try { rec.stop(); } catch (_) {}
    }
    setListeningUi(false);
  }

  function startListening() {
    if (!SpeechRec) {
      updateCapabilityNote();
      return;
    }
    const consent = document.getElementById("av-stt-consent");
    if (!consent || !consent.checked) {
      setMicStatus("Consent needed", "warn");
      appendMessage(
        "bot",
        "Please check the consent box above before starting the microphone — your browser's speech service may process audio externally. Text input below stays strictly on AirSeva.",
        "Privacy consent required"
      );
      return;
    }
    if (isListening) {
      stopListening();
      return;
    }
    stopSpeaking();
    const lang = currentLang();
    try {
      rec = new SpeechRec();
      rec.continuous = false; // strictly push-to-talk (never always-on!)
      rec.interimResults = true;
      rec.lang = LOCALES[lang] || "en-IN";
      let finalTxt = "";

      rec.onstart = () => setListeningUi(true, `Listening (${LOCALES[lang]})… speak now.`);
      rec.onresult = (ev) => {
        let interimTxt = "";
        for (let i = ev.resultIndex; i < ev.results.length; i++) {
          const piece = ev.results[i][0].transcript;
          if (ev.results[i].isFinal) finalTxt += piece;
          else interimTxt += piece;
        }
        const live = (finalTxt + interimTxt).trim();
        setListeningUi(true, live ? `Heard: "${live}"` : "Listening…");
      };
      rec.onerror = (ev) => {
        setListeningUi(false);
        const code = (ev && ev.error) || "unknown";
        if (code === "not-allowed") setMicStatus("Denied", "warn");
        const errMap = {
          "not-allowed": "Microphone permission denied. Enable mic access in browser settings or type below.",
          "no-speech": "No speech detected — tap the mic and try again, or type below.",
          "language-not-supported": `Speech recognition for ${LOCALES[lang]} is not supported in this browser — please use text input below.`,
          "audio-capture": "No microphone detected on this device — use text input below.",
          "network": "Browser speech recognition network error — try again or type below.",
        };
        appendMessage("bot", errMap[code] || `Speech recognition error (${code}). Please type your question below.`, "STT notice");
      };
      rec.onend = () => {
        setListeningUi(false);
        if (finalTxt.trim()) submitQuery(finalTxt.trim(), true);
      };
      rec.start();
    } catch (e) {
      setListeningUi(false);
      setMicStatus("Unavailable", "warn");
      appendMessage("bot", "Unable to start microphone. Use text input below.", "STT unavailable");
    }
  }

  function resetSession() {
    stopListening();
    stopSpeaking();
    sessionHistory = [];
    const box = document.getElementById("av-messages");
    if (box) C.clear(box);
    const greet = GREETING[currentLang()] || GREETING.en;
    appendMessage("bot", greet, "Session-only · zero storage", null, null, { spokenDefault: greet, spokenIntl: greet, lang: currentLang() }, false);
  }

  function openPanel() {
    const dlg = document.getElementById("av-panel");
    const fab = document.getElementById("av-fab");
    if (!dlg) return;
    if (typeof dlg.showPopover === "function" && dlg.hasAttribute("popover")) {
      try { dlg.showPopover(); } catch (_) { dlg.show(); }
    } else if (!dlg.open) {
      dlg.show();
    }
    if (fab) fab.setAttribute("aria-expanded", "true");
    if (!sessionHistory.length) resetSession();
    renderChips();
    updateCapabilityNote();
    document.getElementById("av-text-input")?.focus({ preventScroll: true });
  }

  function closePanel() {
    stopListening();
    stopSpeaking();
    const dlg = document.getElementById("av-panel");
    const fab = document.getElementById("av-fab");
    if (!dlg) return;
    if (typeof dlg.hidePopover === "function" && dlg.hasAttribute("popover")) {
      try { dlg.hidePopover(); } catch (_) {}
    }
    if (dlg.open && typeof dlg.close === "function") dlg.close();
    if (fab) {
      fab.setAttribute("aria-expanded", "false");
      fab.focus({ preventScroll: true });
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    const fab = document.getElementById("av-fab");
    const dlg = document.getElementById("av-panel");
    if (!fab || !dlg) return;

    const pageLang = document.getElementById("lang-select")?.value;
    const avLang = document.getElementById("av-lang");
    if (avLang && (pageLang === "en" || pageLang === "hi" || pageLang === "te")) {
      avLang.value = pageLang;
    }

    fab.addEventListener("click", () => {
      const isOpen = dlg.open || (dlg.matches && dlg.matches(":popover-open"));
      if (isOpen) closePanel();
      else openPanel();
    });
    document.getElementById("av-close")?.addEventListener("click", closePanel);
    document.getElementById("av-reset")?.addEventListener("click", resetSession);
    document.getElementById("av-mic-btn")?.addEventListener("click", startListening);
    document.getElementById("av-stop-tts")?.addEventListener("click", stopSpeaking);
    document.getElementById("av-stt-consent")?.addEventListener("change", updateCapabilityNote);
    avLang?.addEventListener("change", () => {
      stopSpeaking();
      renderChips();
      updateCapabilityNote();
      if (!sessionHistory.length) resetSession();
    });
    document.getElementById("av-form")?.addEventListener("submit", (e) => {
      e.preventDefault();
      const inp = document.getElementById("av-text-input");
      if (inp && inp.value.trim()) submitQuery(inp.value, false);
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && (dlg.open || (dlg.matches && dlg.matches(":popover-open")))) {
        closePanel();
      }
    });
    if ("speechSynthesis" in window && typeof window.speechSynthesis.addEventListener === "function") {
      window.speechSynthesis.addEventListener("voiceschanged", updateCapabilityNote);
    }
  });
})();
