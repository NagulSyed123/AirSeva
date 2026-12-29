/**
 * AirSeva Phase 7 — Original Zero-Dependency 3D Indian Urban Atmospheric Intro.
 *
 * Conceptual environmental visualization (NOT measured pollution or dispersion modeling):
 * - 4-scene ~7.5s sequence: (1) haze & cityscape reveal, (2) teal airflow & particles,
 *   (3) brand/headline reveal, (4) Explore Dashboard CTA + ambient drift.
 * - Stylized Indian metro skyline featuring an India Gate-inspired memorial arch centerpiece,
 *   heritage dome silhouette, layered modern towers, subtle elevated metro rail lights,
 *   volumetric haze planes, animated teal wind ribbons, and depth-sorted particles.
 * - Zero external CDN dependencies, zero sound, strict CSP (zero .style.*), WCAG 2.2.2 Pause/Play,
 *   prefers-reduced-motion static state, tab-visibility pause, returning-user localStorage skip,
 *   explicit static SVG fallback when Canvas is unavailable, and clean resource teardown on exit.
 */
(function () {
  "use strict";

  const STORAGE_KEY = "airseva_intro_seen_v1";

  function initIntro() {
    const overlay = document.getElementById("intro-overlay");
    const canvas = document.getElementById("intro-canvas");
    const btnExplore = document.getElementById("intro-explore");
    const btnSkip = document.getElementById("intro-skip");
    const btnSkipSec = document.getElementById("intro-skip-secondary");
    const btnMotion = document.getElementById("intro-motion-toggle");
    const btnReplay = document.getElementById("btn-replay-intro");
    if (!overlay) return;

    const params = new URLSearchParams(window.location.search);
    const forceStatic = params.get("intro") === "static";
    const forceReplay = params.get("intro") === "1";

    const prefersReduce = Boolean(
      window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches
    );
    const isLowPower = window.innerWidth < 720 || (navigator.hardwareConcurrency && navigator.hardwareConcurrency <= 4);

    let rafId = null;
    let sceneTimerIds = [];
    let paused = prefersReduce || forceStatic;
    let active = false;
    let staticMode = forceStatic;
    let ctx = null;
    let listenersCtrl = null;
    let t = 0;
    let seqT = 0;
    let yawTarget = 0;
    let yaw = 0;
    let pitchTarget = 0;
    let pitch = 0;
    let lastTs = 0;

    // Seeded deterministic PRNG (smooth, repeatable, zero flicker)
    let seed = 70312;
    function rand() {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    }

    // Build stylized 3D Indian urban cityscape across 4 depth strata
    const buildings = [];
    const cols = isLowPower ? 18 : 30;
    for (let row = 0; row < 4; row++) {
      const z = 120 + row * 120;
      for (let i = 0; i < cols; i++) {
        const x = (i / (cols - 1) - 0.5) * 1080 + (rand() - 0.5) * 34;
        // Leave an axial central boulevard vista framing the memorial arch centerpiece
        if (row <= 1 && Math.abs(x) < 76) continue;
        const centerDist = Math.abs(x) / 540;
        const w = 18 + rand() * 34;
        const d = 18 + rand() * 28;
        const hCore = 30 + (1.0 - centerDist * 0.42) * (88 + row * 40);
        const h = hCore * (0.48 + rand() * 0.92);
        const stepped = h > 95 && rand() < 0.4;
        const dome = row >= 2 && Math.abs(x) > 120 && Math.abs(x) < 280 && rand() < 0.16;
        const spire = h > 135 && rand() < 0.3;
        const wins = [];
        const winRows = Math.floor(h / 12);
        for (let wr = 1; wr < winRows; wr++) {
          if (rand() < 0.34) {
            wins.push({
              yFrac: wr / Math.max(1, winRows),
              xFrac: 0.18 + rand() * 0.64,
              warm: rand() < 0.42,
            });
          }
        }
        buildings.push({ x, z, w, d, h, row, stepped, dome, spire, wins });
      }
    }
    buildings.sort((a, b) => b.z - a.z);

    // Sweeping 3D teal wind stream ribbons
    const streams = [];
    const streamCount = isLowPower ? 7 : 15;
    for (let i = 0; i < streamCount; i++) {
      streams.push({
        z: 92 + rand() * 390,
        y: 26 + rand() * 175,
        amp: 9 + rand() * 18,
        speed: 0.13 + rand() * 0.2,
        phase: rand() * Math.PI * 2,
        len: 145 + rand() * 220,
        teal: rand() < 0.78,
      });
    }

    // Floating atmospheric pollution particulates (depth-sorted, restrained opacity)
    const particles = [];
    const partCount = isLowPower ? 36 : 84;
    for (let i = 0; i < partCount; i++) {
      particles.push({
        x: (rand() - 0.5) * 940,
        y: 10 + rand() * 235,
        z: 75 + rand() * 450,
        r: 0.9 + rand() * 2.0,
        vx: 10 + rand() * 20,
        vy: (rand() - 0.5) * 3.5,
        amber: rand() < 0.22,
      });
    }

    // Elevated metro light pulses gliding along z=175
    const metroTrains = [
      { dir: 1, offset: 0, speed: 62 },
      { dir: -1, offset: 520, speed: 54 },
    ];

    function setScene(n) {
      overlay.setAttribute("data-scene", String(n));
    }

    function clearSceneTimers() {
      sceneTimerIds.forEach((id) => clearTimeout(id));
      sceneTimerIds = [];
    }

    function startSceneSequence() {
      clearSceneTimers();
      if (prefersReduce || staticMode) {
        setScene(4);
        return;
      }
      setScene(1);
      sceneTimerIds.push(setTimeout(() => { if (active) setScene(2); }, 2100));
      sceneTimerIds.push(setTimeout(() => { if (active) setScene(3); }, 4300));
      sceneTimerIds.push(setTimeout(() => { if (active) setScene(4); }, 6100));
    }

    function initCanvas() {
      if (staticMode || !canvas || typeof canvas.getContext !== "function") {
        staticMode = true;
        overlay.classList.add("is-static");
        overlay.classList.remove("is-canvas-ready");
        return false;
      }
      try {
        ctx = canvas.getContext("2d", { alpha: true });
      } catch (e) {
        ctx = null;
      }
      if (!ctx) {
        staticMode = true;
        overlay.classList.add("is-static");
        overlay.classList.remove("is-canvas-ready");
        return false;
      }
      overlay.classList.remove("is-static");
      overlay.classList.add("is-canvas-ready");
      return true;
    }

    function resize() {
      if (!ctx || !canvas) return;
      const dpr = Math.min(window.devicePixelRatio || 1, isLowPower ? 1.4 : 2);
      const w = overlay.clientWidth || window.innerWidth;
      const h = overlay.clientHeight || window.innerHeight;
      canvas.width = Math.max(1, Math.floor(w * dpr));
      canvas.height = Math.max(1, Math.floor(h * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    function project(x, y, z, vw, vh, dollyZ) {
      const fov = Math.min(vw * 0.86, 780);
      const cosY = Math.cos(yaw), sinY = Math.sin(yaw);
      const dz = z - 210 - dollyZ;
      const rx = x * cosY - dz * sinY;
      const rz = x * sinY + dz * cosY + 275;
      const safeZ = Math.max(36, rz);
      const scale = fov / safeZ;
      const horizonY = vh * 0.69 + pitch * 22;
      return {
        sx: vw * 0.5 + rx * scale,
        sy: horizonY - y * scale,
        scale,
        depth: safeZ,
      };
    }

    function drawMemorialArch(vw, vh, dollyZ, hazeAlpha) {
      const z = 195;
      const baseL = project(-30, 0, z, vw, vh, dollyZ);
      const baseR = project(30, 0, z, vw, vh, dollyZ);
      const topC = project(0, 78, z, vw, vh, dollyZ);
      const w = Math.max(24, baseR.sx - baseL.sx);
      const h = Math.max(30, baseL.sy - topC.sy);
      const x0 = (baseL.sx + baseR.sx) / 2 - w / 2;
      const y0 = topC.sy;

      // Subtle teal back-glow framing the iconic Indian urban centerpiece
      const archGlow = ctx.createRadialGradient(x0 + w / 2, y0 + h * 0.62, 4, x0 + w / 2, y0 + h * 0.62, w * 1.45);
      archGlow.addColorStop(0, `rgba(45, 212, 191, ${0.26 * hazeAlpha})`);
      archGlow.addColorStop(1, "rgba(45, 212, 191, 0)");
      ctx.fillStyle = archGlow;
      ctx.fillRect(x0 - w, y0 - h * 0.4, w * 3, h * 1.8);

      // Pillars + cornice silhouette
      const g = ctx.createLinearGradient(0, y0, 0, baseL.sy);
      g.addColorStop(0, "rgba(30, 56, 86, 0.96)");
      g.addColorStop(1, "rgba(10, 22, 40, 0.98)");
      ctx.fillStyle = g;
      ctx.fillRect(x0, y0 + h * 0.14, w, h * 0.86);
      // Top stepped attic & cornice rim
      ctx.fillRect(x0 - w * 0.08, y0 + h * 0.08, w * 1.16, h * 0.08);
      ctx.fillRect(x0 + w * 0.08, y0, w * 0.84, h * 0.08);
      ctx.fillStyle = "rgba(94, 234, 212, 0.42)";
      ctx.fillRect(x0 - w * 0.08, y0 + h * 0.08, w * 1.16, 1.5);

      // Central arched cutout revealing glowing horizon mist
      const archW = w * 0.44;
      const archH = h * 0.62;
      const ax = x0 + w / 2;
      const ayBottom = baseL.sy;
      const aySpring = ayBottom - archH * 0.56;
      const innerGrad = ctx.createLinearGradient(0, aySpring - archW / 2, 0, ayBottom);
      innerGrad.addColorStop(0, "rgba(45, 212, 191, 0.36)");
      innerGrad.addColorStop(1, "rgba(15, 49, 68, 0.72)");
      ctx.fillStyle = innerGrad;
      ctx.beginPath();
      ctx.moveTo(ax - archW / 2, ayBottom);
      ctx.lineTo(ax - archW / 2, aySpring);
      ctx.arc(ax, aySpring, archW / 2, Math.PI, 0, false);
      ctx.lineTo(ax + archW / 2, ayBottom);
      ctx.closePath();
      ctx.fill();
    }

    function drawFrame() {
      if (!ctx) return;
      const vw = overlay.clientWidth || window.innerWidth;
      const vh = overlay.clientHeight || window.innerHeight;
      ctx.clearRect(0, 0, vw, vh);

      // Gentle forward dolly camera glide during opening 6.5s (settles cleanly)
      const introFrac = Math.min(1, seqT / 6.5);
      const dollyZ = (prefersReduce ? 18 : 18 * Math.sin(introFrac * Math.PI * 0.5));
      const airflowBlend = prefersReduce ? 0.92 : Math.max(0, Math.min(1, (seqT - 1.5) / 2.2));
      const hazePulse = 0.92 + Math.sin(t * 0.4) * 0.08;

      // Midnight navy sky gradient with subtle horizon mist
      const sky = ctx.createLinearGradient(0, 0, 0, vh);
      sky.addColorStop(0, "#030812");
      sky.addColorStop(0.52, "#08172b");
      sky.addColorStop(0.73, "#0f3347");
      sky.addColorStop(1, "#040a14");
      ctx.fillStyle = sky;
      ctx.fillRect(0, 0, vw, vh);

      // Soft horizon atmospheric dome
      const dome = ctx.createRadialGradient(vw * 0.52, vh * 0.69, 8, vw * 0.52, vh * 0.69, Math.max(vw * 0.48, 360));
      dome.addColorStop(0, `rgba(45, 212, 191, ${0.24 * hazePulse})`);
      dome.addColorStop(0.45, "rgba(20, 96, 122, 0.12)");
      dome.addColorStop(1, "rgba(3, 8, 18, 0)");
      ctx.fillStyle = dome;
      ctx.fillRect(0, 0, vw, vh);

      // Subtle atmospheric ground grid + central boulevard glow
      ctx.strokeStyle = "rgba(45, 212, 191, 0.08)";
      ctx.lineWidth = 1;
      for (let gx = -560; gx <= 560; gx += 70) {
        const p0 = project(gx, 0, 55, vw, vh, dollyZ);
        const p1 = project(gx, 0, 560, vw, vh, dollyZ);
        ctx.beginPath(); ctx.moveTo(p0.sx, p0.sy); ctx.lineTo(p1.sx, p1.sy); ctx.stroke();
      }
      const b0L = project(-36, 0, 60, vw, vh, dollyZ);
      const b0R = project(36, 0, 60, vw, vh, dollyZ);
      const b1L = project(-18, 0, 320, vw, vh, dollyZ);
      const b1R = project(18, 0, 320, vw, vh, dollyZ);
      ctx.fillStyle = "rgba(45, 212, 191, 0.07)";
      ctx.beginPath();
      ctx.moveTo(b0L.sx, b0L.sy); ctx.lineTo(b0R.sx, b0R.sy);
      ctx.lineTo(b1R.sx, b1R.sy); ctx.lineTo(b1L.sx, b1L.sy);
      ctx.closePath(); ctx.fill();

      // Back-to-front 3D skyline buildings
      for (let i = 0; i < buildings.length; i++) {
        const b = buildings[i];
        const base = project(b.x, 0, b.z, vw, vh, dollyZ);
        const top = project(b.x, b.h, b.z, vw, vh, dollyZ);
        const bw = b.w * base.scale;
        const bh = Math.max(4, base.sy - top.sy);
        const depthAlpha = Math.max(0.24, 1.0 - b.row * 0.19);

        const bodyGrad = ctx.createLinearGradient(0, top.sy, 0, base.sy);
        bodyGrad.addColorStop(0, `rgba(24, 46, 74, ${0.9 * depthAlpha})`);
        bodyGrad.addColorStop(1, `rgba(6, 14, 26, ${0.98 * depthAlpha})`);
        ctx.fillStyle = bodyGrad;
        ctx.fillRect(base.sx - bw / 2, top.sy, bw, bh);

        // Stepped modern crown or subtle heritage dome
        if (b.stepped) {
          ctx.fillRect(base.sx - bw * 0.34, top.sy - bh * 0.1, bw * 0.68, bh * 0.1);
          ctx.fillStyle = `rgba(94, 234, 212, ${0.26 * depthAlpha})`;
          ctx.fillRect(base.sx - bw * 0.34, top.sy - bh * 0.1, bw * 0.68, 1.2);
        } else if (b.dome) {
          ctx.beginPath();
          ctx.arc(base.sx, top.sy, bw * 0.32, Math.PI, 0, false);
          ctx.fillStyle = `rgba(24, 52, 82, ${0.85 * depthAlpha})`;
          ctx.fill();
        } else {
          ctx.fillStyle = `rgba(45, 212, 191, ${0.28 * depthAlpha})`;
          ctx.fillRect(base.sx - bw / 2, top.sy, bw, 1.3);
        }

        // Right depth bevel
        const sideW = Math.max(2, bw * 0.22);
        ctx.fillStyle = `rgba(9, 20, 36, ${0.95 * depthAlpha})`;
        ctx.fillRect(base.sx + bw / 2, top.sy + 2, sideW, bh - 2);

        if (b.spire) {
          ctx.strokeStyle = `rgba(147, 197, 253, ${0.36 * depthAlpha})`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(base.sx, top.sy);
          ctx.lineTo(base.sx, top.sy - 18 * base.scale);
          ctx.stroke();
        }

        // Sparse lit apartment / office windows
        for (let k = 0; k < b.wins.length; k++) {
          const wObj = b.wins[k];
          const wx = base.sx - bw / 2 + bw * wObj.xFrac;
          const wy = top.sy + bh * wObj.yFrac;
          ctx.fillStyle = wObj.warm
            ? `rgba(251, 191, 36, ${0.36 * depthAlpha})`
            : `rgba(125, 211, 252, ${0.3 * depthAlpha})`;
          ctx.fillRect(wx, wy, Math.max(1.4, 2.5 * base.scale), Math.max(1.4, 2.5 * base.scale));
        }

        // Insert haze veil between midground and foreground strata
        if (i === Math.floor(buildings.length * 0.52)) {
          drawMemorialArch(vw, vh, dollyZ, hazePulse);
          const hazeBand = ctx.createLinearGradient(0, vh * 0.5, 0, vh * 0.78);
          hazeBand.addColorStop(0, "rgba(45, 212, 191, 0)");
          hazeBand.addColorStop(0.55, `rgba(20, 96, 122, ${0.14 * hazePulse})`);
          hazeBand.addColorStop(1, "rgba(7, 16, 30, 0)");
          ctx.fillStyle = hazeBand;
          ctx.fillRect(0, vh * 0.5, vw, vh * 0.28);
        }
      }

      // Subtle elevated metro rail light glint across city midground
      const railL = project(-520, 14, 172, vw, vh, dollyZ);
      const railR = project(520, 14, 172, vw, vh, dollyZ);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
      ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(railL.sx, railL.sy); ctx.lineTo(railR.sx, railR.sy); ctx.stroke();
      for (let m = 0; m < metroTrains.length; m++) {
        const mt = metroTrains[m];
        const mx = (((t * mt.speed * mt.dir + mt.offset + 520) % 1040) + 1040) % 1040 - 520;
        const pHead = project(mx, 15, 172, vw, vh, dollyZ);
        const pTail = project(mx - 42 * mt.dir, 15, 172, vw, vh, dollyZ);
        const mg = ctx.createLinearGradient(pTail.sx, pTail.sy, pHead.sx, pHead.sy);
        mg.addColorStop(0, "rgba(45, 212, 191, 0)");
        mg.addColorStop(1, "rgba(224, 242, 254, 0.72)");
        ctx.strokeStyle = mg;
        ctx.lineWidth = 2.0;
        ctx.beginPath(); ctx.moveTo(pTail.sx, pTail.sy); ctx.lineTo(pHead.sx, pHead.sy); ctx.stroke();
      }

      // Scene 2+: Sweeping 3D teal wind stream ribbons with soft leading heads
      if (airflowBlend > 0.01) {
        for (let i = 0; i < streams.length; i++) {
          const s = streams[i];
          const headX = (((t * s.speed * 190 + s.phase * 150) % 1360) - 680);
          ctx.beginPath();
          let lastP = null;
          for (let seg = 0; seg <= 22; seg++) {
            const frac = seg / 22;
            const x = headX - s.len * (1 - frac);
            const y = s.y + Math.sin(frac * Math.PI * 2 + t * 0.9 + s.phase) * s.amp;
            const p = project(x, y, s.z, vw, vh, dollyZ);
            if (seg === 0) ctx.moveTo(p.sx, p.sy);
            else ctx.lineTo(p.sx, p.sy);
            lastP = p;
          }
          ctx.strokeStyle = s.teal
            ? `rgba(45, 212, 191, ${0.34 * airflowBlend})`
            : `rgba(226, 232, 240, ${0.18 * airflowBlend})`;
          ctx.lineWidth = s.teal ? 1.6 : 1.0;
          ctx.stroke();
          if (lastP && s.teal) {
            ctx.fillStyle = `rgba(153, 246, 228, ${0.58 * airflowBlend})`;
            ctx.beginPath();
            ctx.arc(lastP.sx, lastP.sy, 1.9, 0, Math.PI * 2);
            ctx.fill();
          }
        }

        // Depth-sorted atmospheric pollution particulates
        for (let i = 0; i < particles.length; i++) {
          const pt = particles[i];
          const px = ((pt.x + t * pt.vx + 470) % 940) - 470;
          const py = pt.y + Math.sin(t * 0.55 + i) * 3.8;
          const p = project(px, py, pt.z, vw, vh, dollyZ);
          const alpha = Math.max(0.1, Math.min(0.58, 195 / p.depth)) * airflowBlend;
          ctx.fillStyle = pt.amber
            ? `rgba(251, 191, 36, ${alpha * 0.68})`
            : `rgba(153, 246, 228, ${alpha})`;
          ctx.beginPath();
          ctx.arc(p.sx, p.sy, Math.max(0.8, pt.r * p.scale * 0.72), 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    function tick(ts) {
      if (!active || paused || staticMode || document.hidden) {
        rafId = null;
        return;
      }
      if (ts - lastTs > 22) { // ~45fps cap for quiet MacBook Air fans
        const dt = lastTs ? Math.min(0.06, (ts - lastTs) / 1000) : 0.016;
        lastTs = ts;
        t += dt;
        seqT += dt;
        yaw += (yawTarget - yaw) * 0.055;
        pitch += (pitchTarget - pitch) * 0.055;
        drawFrame();
      }
      rafId = requestAnimationFrame(tick);
    }

    function ensureLoop() {
      if (active && !paused && !staticMode && !document.hidden && !rafId) {
        lastTs = 0;
        rafId = requestAnimationFrame(tick);
      }
    }

    function releaseResources() {
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      clearSceneTimers();
      if (listenersCtrl) {
        listenersCtrl.abort();
        listenersCtrl = null;
      }
      if (canvas) {
        canvas.width = 0;
        canvas.height = 0;
      }
      ctx = null;
    }

    function syncMotionLabel() {
      if (!btnMotion) return;
      if (staticMode) {
        btnMotion.hidden = true;
        return;
      }
      btnMotion.hidden = false;
      btnMotion.textContent = paused ? "Play Motion" : "Pause Motion";
    }

    function setBackgroundInert(on) {
      document.querySelectorAll("header.topbar, main.workspace, footer.site-footer").forEach((el) => {
        if (on) {
          el.setAttribute("inert", "");
          el.setAttribute("aria-hidden", "true");
        } else {
          el.removeAttribute("inert");
          el.removeAttribute("aria-hidden");
        }
      });
    }

    function bindActiveListeners() {
      if (listenersCtrl) listenersCtrl.abort();
      listenersCtrl = new AbortController();
      const sig = { signal: listenersCtrl.signal };

      window.addEventListener("resize", () => {
        if (active && !staticMode) { resize(); drawFrame(); }
      }, sig);

      document.addEventListener("visibilitychange", () => {
        if (!active) return;
        if (document.hidden && rafId) {
          cancelAnimationFrame(rafId);
          rafId = null;
        } else if (!document.hidden && !paused && !staticMode) {
          ensureLoop();
        }
      }, sig);

      document.addEventListener("keydown", (e) => {
        if (!active || overlay.hidden) return;
        if (e.key === "Escape") {
          closeIntro();
          return;
        }
        if (e.key === "Tab") {
          const focusables = Array.from(overlay.querySelectorAll('button:not([hidden]):not([disabled]), [href], [tabindex]:not([tabindex="-1"])'));
          if (!focusables.length) return;
          const first = focusables[0];
          const last = focusables[focusables.length - 1];
          if (e.shiftKey && document.activeElement === first) {
            e.preventDefault();
            last.focus();
          } else if (!e.shiftKey && document.activeElement === last) {
            e.preventDefault();
            first.focus();
          }
        }
      }, sig);

      overlay.addEventListener("pointermove", (e) => {
        if (prefersReduce || paused || staticMode || isLowPower) return;
        const rect = overlay.getBoundingClientRect();
        yawTarget = ((e.clientX - rect.left) / Math.max(1, rect.width) - 0.5) * 0.22;
        pitchTarget = ((e.clientY - rect.top) / Math.max(1, rect.height) - 0.5) * -0.45;
      }, sig);
    }

    function openIntro(force) {
      if (!force && !forceReplay && !forceStatic) {
        try {
          if (localStorage.getItem(STORAGE_KEY) === "1") return;
        } catch (e) {}
      }
      active = true;
      seqT = (prefersReduce || staticMode) ? 7.5 : 0;
      overlay.classList.remove("is-exiting");
      overlay.hidden = false;
      setBackgroundInert(true);
      bindActiveListeners();
      if (initCanvas()) {
        resize();
        drawFrame();
      }
      syncMotionLabel();
      startSceneSequence();
      ensureLoop();
      if (btnExplore) btnExplore.focus();
    }

    function closeIntro() {
      if (!active) return;
      active = false;
      try { localStorage.setItem(STORAGE_KEY, "1"); } catch (e) {}
      overlay.classList.add("is-exiting");
      const finish = () => {
        releaseResources();
        overlay.hidden = true;
        overlay.classList.remove("is-exiting");
        setBackgroundInert(false);
        const target = document.getElementById("main-content") || document.getElementById("dash-state");
        if (target) target.focus({ preventScroll: true });
      };
      if (prefersReduce || staticMode) finish();
      else setTimeout(finish, 420);
    }

    if (btnExplore) btnExplore.addEventListener("click", closeIntro);
    if (btnSkip) btnSkip.addEventListener("click", closeIntro);
    if (btnSkipSec) btnSkipSec.addEventListener("click", closeIntro);
    if (btnReplay) {
      btnReplay.addEventListener("click", () => {
        staticMode = forceStatic;
        paused = prefersReduce || forceStatic;
        openIntro(true);
      });
    }
    if (btnMotion) {
      btnMotion.addEventListener("click", () => {
        paused = !paused;
        syncMotionLabel();
        if (!paused) ensureLoop();
        else if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
      });
    }

    openIntro(false);
  }

  document.addEventListener("DOMContentLoaded", initIntro);
})();
