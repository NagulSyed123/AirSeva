#!/usr/bin/env python3
"""
AirSeva — Extended 1920x1080 @ 30fps Narrated Product Demo Video Renderer.

Uses ONLY real application screenshots, real evaluation figures, verified model metrics,
the animated India vector outline, and the synchronized narration timeline (`narration_timeline.json`).
Encodes H.264 High Profile MP4 + AAC stereo audio via native macOS AVAssetWriter (`encode_mp4.swift`).

Export location defaults OUTSIDE the lightweight GitHub repository (`../AirSeva_Media_Exports/`).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = Path(__file__).resolve().parent
DATA_JSON = SRC_DIR / "animation_data.json"
OUTLINE_JSON = REPO_ROOT / "static" / "data" / "india_outline.json"
SHOTS_DIR = REPO_ROOT / "docs" / "screenshots"
IMAGES_DIR = REPO_ROOT / "docs" / "images"
FIGURES_DIR = REPO_ROOT / "docs" / "figures"

HERO_BASE = Path.home() / ".gemini/antigravity/brain/8482f838-5226-48d8-9409-af95170da7c4/hero_art_base_1798534872644.jpg"
ANATOMY_BASE = Path.home() / ".gemini/antigravity/brain/8482f838-5226-48d8-9409-af95170da7c4/cardiopulmonary_anatomy_editorial_1798534880267.jpg"

AVENIR = "/System/Library/Fonts/Avenir Next.ttc"
HELV = "/System/Library/Fonts/HelveticaNeue.ttc"

W, H = 1920, 1080
FPS = 30

BG = (6, 11, 20)
CARD = (12, 23, 38)
EMERALD_LT = (52, 211, 153)
TEAL = (45, 212, 191)
TEAL_BRIGHT = (94, 234, 212)
CYAN = (56, 189, 248)
ATMOS_BLUE = (96, 165, 250)
AMBER = (251, 191, 36)
ORANGE = (251, 146, 60)
CORAL = (248, 113, 113)
VIOLET = (167, 139, 250)
SLATE = (148, 163, 184)
TEXT_HI = (244, 247, 251)
TEXT_BODY = (203, 213, 225)
TEXT_DIM = (130, 150, 174)

_FC: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def fnt(weight: str, size: int) -> ImageFont.FreeTypeFont:
    k = (weight, size)
    if k not in _FC:
        idx = {"bold": 0, "demi": 2, "medium": 5, "regular": 7, "heavy": 8}[weight]
        try:
            _FC[k] = ImageFont.truetype(AVENIR, size, index=idx)
        except Exception:
            _FC[k] = ImageFont.truetype(HELV, size, index=1 if weight in ("bold", "demi", "heavy") else 0)
    return _FC[k]


def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def smooth(e0: float, e1: float, x: float) -> float:
    t = clamp01((x - e0) / max(1e-6, e1 - e0))
    return t * t * (3.0 - 2.0 * t)


def ease_out(x: float) -> float:
    t = clamp01(x)
    return 1.0 - (1.0 - t) ** 3


def rgba(rgb: tuple[int, int, int], a: float) -> tuple[int, int, int, int]:
    return (rgb[0], rgb[1], rgb[2], int(max(0, min(255, round(a * 255)))))


def tracked(d: ImageDraw.ImageDraw, xy, text: str, fo, fill, trk=2.2):
    x, y = xy
    for ch in text:
        d.text((x, y), ch, font=fo, fill=fill)
        x += d.textlength(ch, font=fo) + trk


def make_backdrop() -> Image.Image:
    yi = np.linspace(0, 1, H)[:, None]
    xi = np.linspace(0, 1, W)[None, :]
    r = 5.0 + 5.0 * yi + 0.0 * xi
    g = 10.0 + 18.0 * np.exp(-((xi - 0.72) ** 2 / 0.16 + (yi - 0.35) ** 2 / 0.28)) + 5.0 * yi
    b = 18.0 + 28.0 * np.exp(-((xi - 0.68) ** 2 / 0.22 + (yi - 0.36) ** 2 / 0.32)) + 11.0 * yi
    g += 8.0 * np.exp(-((xi - 0.15) ** 2 / 0.16 + (yi - 0.20) ** 2 / 0.22))
    b += 15.0 * np.exp(-((xi - 0.15) ** 2 / 0.16 + (yi - 0.20) ** 2 / 0.22))
    arr = np.stack([np.clip(r, 0, 255), np.clip(g, 0, 255), np.clip(b, 0, 255)], axis=-1).astype(np.uint8)
    return Image.fromarray(arr).convert("RGBA")


def browser_frame(shot_path: Path, box_w: int, box_h: int, url_label: str) -> Image.Image:
    """Wrap a real AirSeva screenshot inside a sleek minimalist macOS dark browser window."""
    bar_h = 38
    frame = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(frame)
    d.rounded_rectangle((0, 0, box_w - 1, box_h - 1), radius=16, fill=(10, 17, 28, 255), outline=(56, 189, 248, 80), width=2)
    # Top chrome bar
    d.rounded_rectangle((2, 2, box_w - 3, bar_h + 14), radius=14, fill=(16, 26, 40, 255))
    d.rectangle((2, bar_h, box_w - 3, bar_h + 16), fill=(16, 26, 40, 255))
    for i, c in enumerate(((248, 113, 113), (251, 191, 36), (52, 211, 153))):
        d.ellipse((18 + i * 20, 13, 30 + i * 20, 25), fill=c)
    d.text((92, 10), url_label, font=fnt("medium", 14), fill=(148, 163, 184, 235))
    # Fit screenshot cleanly inside content area (cover/contain top-aligned)
    inner_w, inner_h = box_w - 6, box_h - bar_h - 6
    src = Image.open(shot_path).convert("RGB")
    sc = min(inner_w / src.width, inner_h / src.height)
    nw, nh = int(src.width * sc), int(src.height * sc)
    sr = src.resize((nw, nh), Image.LANCZOS)
    px = 3 + (inner_w - nw) // 2
    py = bar_h + 2 + (inner_h - nh) // 2
    frame.paste(sr, (px, py))
    return frame


def ken_burns_paste(base: Image.Image, img: Image.Image, cx: int, cy: int, scale: float, alpha: float = 1.0) -> None:
    if alpha <= 0.01:
        return
    nw, nh = int(img.width * scale), int(img.height * scale)
    r = img.resize((nw, nh), Image.LANCZOS)
    if alpha < 0.999:
        a = r.split()[3]
        a = a.point(lambda p: int(p * alpha))
        r.putalpha(a)
    base.alpha_composite(r, (cx - nw // 2, cy - nh // 2))


def project_india(rings, hubs, box):
    bx0, by0, bx1, by1 = box
    bw, bh = bx1 - bx0, by1 - by0
    lon_min, lon_max, lat_min, lat_max = 67.2, 98.0, 6.2, 36.2
    cos_lat = math.cos(math.radians(22.0))
    rw, rh = (lon_max - lon_min) * cos_lat, lat_max - lat_min
    sc = min(bw / rw, bh / rh)
    ox = bx0 + (bw - rw * sc) / 2.0
    oy = by0 + (bh - rh * sc) / 2.0
    def p(lon, lat): return (ox + (lon - lon_min) * cos_lat * sc, oy + (lat_max - lat) * sc)
    return [[p(x[0], x[1]) for x in ring] for ring in rings], {k: p(v["lon"], v["lat"]) for k, v in hubs.items()}


class ProductDemoRenderer:
    def __init__(self, timeline_path: Path) -> None:
        self.tl = json.loads(timeline_path.read_text(encoding="utf-8"))
        self.segs = self.tl["segments"]
        self.total_dur = float(self.tl["total_duration_sec"])
        self.data = json.loads(DATA_JSON.read_text(encoding="utf-8"))
        self.outline = json.loads(OUTLINE_JSON.read_text(encoding="utf-8"))["rings"]
        self.bg = make_backdrop()

        # Preload real assets once for fast rendering
        self.india_rings, self.india_hubs = project_india(self.outline, self.data["hubs"], (1080, 120, 1790, 860))
        self.india_layer = self._build_india_layer(self.india_rings)

        self.sys_arch = Image.open(IMAGES_DIR / "airseva_system_overview.png").convert("RGBA").resize((1560, 878), Image.LANCZOS)
        self.data_flow = Image.open(IMAGES_DIR / "airseva_data_flow.png").convert("RGBA").resize((1560, 796), Image.LANCZOS)
        self.health_info = Image.open(IMAGES_DIR / "airseva_health_intelligence.png").convert("RGBA").resize((1460, 821), Image.LANCZOS)
        self.avatar_strip = Image.open(IMAGES_DIR / "airseva_aqi_face_avatars.png").convert("RGBA").resize((1180, 369), Image.LANCZOS)

        self.br_dash = browser_frame(SHOTS_DIR / "dashboard_desktop.png", 1420, 820, "127.0.0.1:5050  ·  AirSeva India Dashboard")
        self.br_fc = browser_frame(SHOTS_DIR / "forecast_desktop.png", 1420, 820, "127.0.0.1:5050/forecast  ·  Unified Forecast & Layer 2 Advisory")
        self.br_hi = browser_frame(SHOTS_DIR / "health_intelligence_desktop.png", 1360, 790, "127.0.0.1:5050/health-intelligence  ·  Health Intelligence 360°")
        self.br_pl = browser_frame(SHOTS_DIR / "planner_desktop.png", 1040, 680, "127.0.0.1:5050/planner  ·  Monthly Activity Planner")
        self.br_an = browser_frame(SHOTS_DIR / "analytics_desktop.png", 1040, 680, "127.0.0.1:5050/analytics  ·  City Comparison Analytics")
        self.br_vo = browser_frame(SHOTS_DIR / "voice_assistant_desktop.png", 1080, 690, "AirSeva Voice  ·  EN / HI / TE (Push-to-Talk)")

        # Right-side hero art for opening/outro
        src_h = Image.open(HERO_BASE).convert("RGBA")
        sc = H / src_h.height
        nw = int(src_h.width * sc)
        hr = src_h.resize((nw, H), Image.LANCZOS)
        mask = Image.new("L", (nw, H), 255)
        md = ImageDraw.Draw(mask)
        for x in range(280):
            u = x / 280.0
            md.line([(x, 0), (x, H)], fill=int(255 * u * u * (3 - 2 * u)))
        self.hero_right = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        self.hero_right.paste(hr, (W - nw, 0), mask)

        # Precompute gentle particles
        rng = np.random.default_rng(77)
        self.pts = [
            (float(rng.uniform(0, W)), float(rng.uniform(60, H - 140)), float(rng.uniform(1.5, 4.0)), float(rng.uniform(0.10, 0.30)), float(rng.uniform(0, 6.28)), TEAL if i % 2 == 0 else CYAN)
            for i in range(60)
        ]

    def _build_india_layer(self, rings):
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        for ring in rings:
            d.polygon(ring, fill=rgba((10, 24, 38), 0.72))
            d.polygon(ring, fill=rgba(TEAL, 0.12))
            gd.line(ring + [ring[0]], fill=rgba(CYAN, 0.55), width=7)
        layer.alpha_composite(glow.filter(ImageFilter.GaussianBlur(8)))
        for ring in rings:
            d.line(ring + [ring[0]], fill=rgba(TEAL_BRIGHT, 0.85), width=2)
        return layer

    def _draw_particles(self, base: Image.Image, t: float) -> None:
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        for x0, y0, r, al, ph, col in self.pts:
            x = (x0 + t * 20.0) % W
            y = y0 + 16.0 * math.sin(t * 0.45 + ph)
            d.ellipse((x - r, y - r, x + r, y + r), fill=rgba(col, al))
        base.alpha_composite(ov)

    def _header(self, d: ImageDraw.ImageDraw, eyebrow: str, title: str, accent=TEAL, p: float = 1.0) -> None:
        a = ease_out(p)
        d.rounded_rectangle((76, 48, 124, 53), radius=3, fill=rgba(accent, a))
        tracked(d, (138, 41), eyebrow.upper(), fnt("demi", 14), rgba(accent, a), trk=2.2)
        d.text((76, 68), title, font=fnt("bold", 42), fill=rgba(TEXT_HI, a))

    def _draw_subtitle_and_chrome(self, img: Image.Image, t: float, seg: dict, seg_idx: int) -> None:
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        # Progress bar across very top edge
        prog = clamp01(t / max(1e-3, self.total_dur))
        d.rectangle((0, 0, W, 4), fill=rgba(SLATE, 0.22))
        d.rectangle((0, 0, int(W * prog), 4), fill=rgba(TEAL_BRIGHT, 0.92))

        # Lower-third subtitle pill only during speech (fade gently!)
        t0, t1 = seg["start"], seg["speech_end"] + 0.20
        sub_a = smooth(t0 - 0.12, t0 + 0.18, t) * (1.0 - smooth(t1 - 0.12, t1 + 0.22, t))
        if sub_a > 0.02:
            txt = seg["display"]
            fo = fnt("medium", 23)
            tw = d.textlength(txt, font=fo)
            # Wrap to 2 lines cleanly if too wide
            lines = [txt]
            if tw > 1520:
                mid = len(txt) // 2
                sp = txt.rfind(" ", 0, mid + 14)
                if sp > 10:
                    lines = [txt[:sp], txt[sp + 1:]]
            max_w = max(d.textlength(ln, font=fo) for ln in lines)
            ph = 24 + len(lines) * 32
            px0 = W // 2 - max_w // 2 - 34
            px1 = W // 2 + max_w // 2 + 34
            py1 = H - 36
            py0 = py1 - ph
            d.rounded_rectangle((px0, py0, px1, py1), radius=14, fill=rgba((5, 10, 18), 0.86 * sub_a), outline=rgba(TEAL, 0.36 * sub_a), width=1)
            for li, ln in enumerate(lines):
                lw = d.textlength(ln, font=fo)
                d.text((W // 2 - lw / 2, py0 + 11 + li * 32), ln, font=fo, fill=rgba(TEXT_HI, sub_a))

        # Subtle top-right chapter indicator
        chap = f"{seg_idx + 1:02d} / {len(self.segs):02d}  ·  {seg['title']}"
        cw = d.textlength(chap, font=fnt("demi", 13))
        d.text((W - 76 - cw, 44), chap, font=fnt("demi", 13), fill=rgba(TEXT_DIM, 0.90))
        img.alpha_composite(ov)

    def render_scene(self, seg_id: str, lt: float, dur: float, gt: float) -> Image.Image:
        p = clamp01(lt / max(0.01, dur))
        img = self.bg.copy()
        self._draw_particles(img, gt)
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        if seg_id == "s01_hook":
            img.alpha_composite(self.india_layer)
            pulse = 0.5 + 0.5 * math.sin(gt * 3.0)
            for i, (city, (hx, hy)) in enumerate(self.india_hubs.items()):
                on = smooth(0.10 + i * 0.018, 0.45 + i * 0.018, p)
                col = EMERALD_LT if city not in ("Ernakulam", "Kochi") else SLATE
                rp = 6 + 10 * ((pulse + i * 0.17) % 1.0)
                d.ellipse((hx - rp, hy - rp, hx + rp, hy + rp), outline=rgba(col, 0.40 * on), width=2)
                d.ellipse((hx - 5, hy - 5, hx + 5, hy + 5), fill=rgba(col, on))
            a = ease_out(smooth(0.0, 0.25, p))
            d.rounded_rectangle((96, 290, 152, 296), radius=3, fill=rgba(TEAL, a))
            tracked(d, (168, 282), "AIRSEVA  ·  INDIA URBAN ATMOSPHERE", fnt("demi", 16), rgba(TEAL_BRIGHT, a), trk=2.4)
            d.text((96, 332), "Air quality changes.", font=fnt("bold", 82), fill=rgba(TEXT_HI, a))
            d.text((96, 434), "Tomorrow matters.", font=fnt("bold", 82), fill=rgba(TEAL_BRIGHT, a))
            d.text((98, 558), "From reactive readings to leakage-safe next-day prediction.", font=fnt("regular", 26), fill=rgba(TEXT_BODY, 0.90 * a))

        elif seg_id == "s02_mission":
            self._header(d, "Project Motivation & Mission", "What Is AirSeva?", TEAL, smooth(0.0, 0.2, p))
            pillars = [
                ("01", "Next-Day AQI Forecasting", "Strict 23:00 IST causal cutoffs\nplus 06:00 & 12:00 same-day windows", EMERALD_LT),
                ("02", "Honest Uncertainty & Provenance", "Split-conformal 80% / 90% bands\nLive vs CAMS Proxy vs Replay badges", CYAN),
                ("03", "Actionable Exposure Guidance", "Non-clinical 5-tier advice tailored\nto conditions, weather & activity", AMBER),
            ]
            for i, (num, tit, sub, col) in enumerate(pillars):
                ap = ease_out(smooth(0.08 + i * 0.14, 0.34 + i * 0.14, p))
                x0 = 76 + i * 598
                y0 = 260 + int((1.0 - ap) * 28)
                d.rounded_rectangle((x0, y0, x0 + 572, y0 + 360), radius=20, fill=rgba(CARD, 0.94 * ap), outline=rgba(col, 0.65 * ap), width=2)
                d.rounded_rectangle((x0 + 38, y0 + 44, x0 + 104, y0 + 50), radius=3, fill=rgba(col, ap))
                d.text((x0 + 38, y0 + 72), num, font=fnt("bold", 48), fill=rgba(col, 0.92 * ap))
                d.text((x0 + 38, y0 + 152), tit, font=fnt("bold", 26), fill=rgba(TEXT_HI, ap))
                for li, ln in enumerate(sub.split("\n")):
                    d.text((x0 + 38, y0 + 210 + li * 34), ln, font=fnt("regular", 20), fill=rgba(TEXT_BODY, 0.92 * ap))
            d.text((76, 706), "27 Registered Indian Hubs  ·  Zero External CDNs  ·  MIT Open Source  ·  Platform v3.12", font=fnt("medium", 22), fill=rgba(TEXT_DIM, 0.95))

        elif seg_id == "s03_sources":
            self._header(d, "11 Unique Verified Data Sources (Zero Double-Counting)", "Multi-Source Atmospheric Data Ecosystem", CYAN, smooth(0.0, 0.2, p))
            left_s = [
                ("xKDR India AQ Archive", "152.47M / 182.28M hourly rows (2015–26)"),
                ("data.gov.in OGD CPCB", "566 live stns · 25/27 AirSeva hubs"),
                ("Open-Meteo NWP + BLH", "Temp, humidity, wind, precip, UV, BLH"),
                ("Open-Meteo CAMS Proxy", "Gridded PM2.5/PM10/NO2/SO2/CO/O3"),
                ("FMI SILAM v6.1 CTM", "0.2° hourly global chemical transport"),
                ("NASA FIRMS VIIRS", "Active-fire upwind FRP detections"),
            ]
            right_s = [
                ("Open-Meteo ERA5", "Offline historical (~5d delay; excluded live)"),
                ("ECMWF ADS CAMS 00Z", "Offline V3.12 residual ΔAQI research"),
                ("Legacy CPCB Daily", "city_day.csv (29,531 rows, V1/V2 baseline)"),
                ("NOAA GFS 850/925 hPa", "2023–24 (4.60 GB) — closed research"),
                ("NOAA GEFS-Aerosols", "2023–24 (2.59 GB) — CIs crossed zero"),
                ("OpenAQ v3 Hook", "Optional unconfigured key placeholder"),
            ]
            tracked(d, (76, 152), "ACTIVE OPERATIONAL SOURCES (6)", fnt("bold", 15), rgba(EMERALD_LT, 1.0), trk=1.8)
            for i, (t1, t2) in enumerate(left_s):
                ap = ease_out(smooth(0.03 + i * 0.06, 0.22 + i * 0.06, p))
                y = 190 + i * 112
                d.rounded_rectangle((76, y, 916, y + 92), radius=14, fill=rgba(CARD, 0.94 * ap), outline=rgba(EMERALD_LT, 0.55 * ap), width=2)
                d.ellipse((104, y + 38, 120, y + 54), fill=rgba(EMERALD_LT, ap))
                d.text((140, y + 16), t1, font=fnt("bold", 22), fill=rgba(TEXT_HI, ap))
                d.text((140, y + 50), t2, font=fnt("regular", 18), fill=rgba(TEXT_BODY, 0.90 * ap))

            tracked(d, (996, 152), "OFFLINE / RESEARCH / OPTIONAL HOOK (5 + 1)", fnt("bold", 15), rgba(AMBER, 1.0), trk=1.8)
            for i, (t1, t2) in enumerate(right_s):
                ap = ease_out(smooth(0.10 + i * 0.06, 0.30 + i * 0.06, p))
                y = 190 + i * 112
                col = SLATE if i == 5 else AMBER
                d.rounded_rectangle((996, y, 1844, y + 92), radius=14, fill=rgba(CARD, 0.90 * ap), outline=rgba(col, 0.45 * ap), width=2)
                d.ellipse((1024, y + 38, 1040, y + 54), fill=rgba(col, ap))
                d.text((1060, y + 16), t1, font=fnt("bold", 22), fill=rgba(TEXT_HI, ap))
                d.text((1060, y + 50), t2, font=fnt("regular", 18), fill=rgba(TEXT_BODY, 0.88 * ap))

        elif seg_id == "s04_architecture":
            self._header(d, "Zero-Leakage Pipeline & Dual-Track Serving", "System Architecture & Data Engineering", TEAL, smooth(0.0, 0.18, p))
            sc = 0.98 + 0.05 * p
            pic = self.sys_arch if p < 0.56 else self.data_flow
            ken_burns_paste(img, pic, W // 2, 545, sc, alpha=0.98)

        elif seg_id == "s05_evolution":
            self._header(d, "Iterative Promotion-Gated Engineering", "Model Development Journey  ·  V1 to V3.12", EMERALD_LT, smooth(0.0, 0.14, p))
            milestones = [
                ("V1 / V2", "Daily Baseline", "city_day.csv\n29.5k rows", SLATE),
                ("V3.0", "Hourly Multi-City", "R² 0.8386\nRetired later", ATMOS_BLUE),
                ("V3.2–V3.7", "Spatial & Horizons", "06:00 / 12:00\nNWP + BLH", CYAN),
                ("V3.8.1", "CHAMPION", "252f · Strict\n≤22:59 IST", EMERALD_LT),
                ("V3.9 RT", "LIVE OPS", "143f · OGD\n+ CAMS/SILAM", TEAL_BRIGHT),
                ("V3.10–11", "Collector & Audit", "Hourly Zstd\nSILAM audit", ATMOS_BLUE),
                ("V3.12", "SHADOW", "ADS CAMS Δ\nPlatform v3.12", AMBER),
            ]
            y_line = 470
            x_start, x_end = 150, 1770
            d.line([(x_start, y_line), (x_end, y_line)], fill=rgba(SLATE, 0.28), width=6)
            fill_x = x_start + (x_end - x_start) * ease_out(smooth(0.03, 0.56, p))
            d.line([(x_start, y_line), (fill_x, y_line)], fill=rgba(TEAL_BRIGHT, 0.95), width=6)

            for i, (ver, role, det, col) in enumerate(milestones):
                xm = x_start + i * (x_end - x_start) / (len(milestones) - 1)
                ap = ease_out(smooth(0.02 + i * 0.075, 0.16 + i * 0.075, p))
                is_hi = ver in ("V3.8.1", "V3.9 RT", "V3.12")
                r_dot = 22 if is_hi else 15
                d.ellipse((xm - r_dot, y_line - r_dot, xm + r_dot, y_line + r_dot), fill=rgba(BG, ap), outline=rgba(col, ap), width=4)
                d.ellipse((xm - 8, y_line - 8, xm + 8, y_line + 8), fill=rgba(col, ap))
                # Alternating top/bottom cards for crisp spacing
                top = (i % 2 == 0)
                cy0 = 216 if top else 530
                cw = 216
                d.rounded_rectangle((xm - cw // 2, cy0, xm + cw // 2, cy0 + 186), radius=16, fill=rgba(CARD, 0.94 * ap), outline=rgba(col, (0.90 if is_hi else 0.50) * ap), width=3 if is_hi else 2)
                d.line([(xm, cy0 + 186 if top else cy0), (xm, y_line - r_dot if top else y_line + r_dot)], fill=rgba(col, 0.65 * ap), width=2)
                vw = d.textlength(ver, font=fnt("bold", 26))
                d.text((xm - vw / 2, cy0 + 22), ver, font=fnt("bold", 26), fill=rgba(col, ap))
                rw = d.textlength(role, font=fnt("demi", 16))
                d.text((xm - rw / 2, cy0 + 62), role, font=fnt("demi", 16), fill=rgba(TEXT_HI, ap))
                for li, ln in enumerate(det.split("\n")):
                    lw = d.textlength(ln, font=fnt("regular", 16))
                    d.text((xm - lw / 2, cy0 + 100 + li * 26), ln, font=fnt("regular", 16), fill=rgba(TEXT_BODY, 0.92 * ap))
            d.text((76, 808), "Governance Rule: Newer versions never auto-replaced a stronger validated champion (champion_replaced = false).", font=fnt("medium", 21), fill=rgba(TEXT_BODY, 0.90))

        elif seg_id == "s06_research":
            self._header(d, "16 Archived Research Suites  +  2 Closed V3.8.2 Branches", "Disciplined Scientific Experimentation", VIOLET, smooth(0.0, 0.18, p))
            cards = [
                ("Consolidated Ensembles", "+0.0041 R², −0.32 RMSE\np=0.004 · Not auto-promoted", EMERALD_LT),
                ("V3.8.2 KD & DropRobust", "Proved observability gap\nClosed after AUC trade-off", AMBER),
                ("NOAA GFS 850/925 hPa", "731 dates · 4.60 GB\nRejected (disproved pilot)", CORAL),
                ("NOAA GEFS-Aerosols", "731 dates · 2.59 GB\nAll AP CIs crossed zero", CORAL),
                ("Neural / TCN / Copulas", "E1_GrandHybrid PR-AUC 0.805\nResearch challengers only", CYAN),
                ("Error-Correction & Reg.", "7-fold OOF & regional transfer\n0 BH-FDR sig gains vs V3.8.1", SLATE),
            ]
            for i, (tit, sub, col) in enumerate(cards):
                ap = ease_out(smooth(0.02 + i * 0.055, 0.18 + i * 0.055, p))
                col_i, row_i = i % 3, i // 3
                x0 = 76 + col_i * 598
                y0 = 204 + row_i * 288 + int((1.0 - ap) * 20)
                d.rounded_rectangle((x0, y0, x0 + 568, y0 + 246), radius=18, fill=rgba(CARD, 0.94 * ap), outline=rgba(col, 0.65 * ap), width=2)
                d.rounded_rectangle((x0 + 32, y0 + 34, x0 + 96, y0 + 40), radius=3, fill=rgba(col, ap))
                d.text((x0 + 32, y0 + 62), tit, font=fnt("bold", 26), fill=rgba(TEXT_HI, ap))
                for li, ln in enumerate(sub.split("\n")):
                    d.text((x0 + 32, y0 + 124 + li * 36), ln, font=fnt("regular", 21), fill=rgba(TEXT_BODY, 0.92 * ap))
            d.text((76, 804), "Chronological splits  ·  Val-Opt vs Val-Cal-Ext disjoint calibration  ·  7-day block bootstrap CIs  ·  BH-FDR guards", font=fnt("medium", 21), fill=rgba(TEXT_DIM, 0.96))

        elif seg_id == "s07_metrics":
            self._header(d, "Frozen Dev 2025–2026 Historical Benchmark (N = 15,429)  ·  R² ≠ Accuracy", "Verified Model Performance", EMERALD_LT, smooth(0.0, 0.14, p))
            metrics = [
                ("R² Score",        0.8425, 0.8050, 0.8457, 1.0,  "{:.4f}"),
                ("3-Class Acc %",   89.77,  88.01,  89.80,  100.0,"{:.2f}%"),
                ("Macro F1 %",      83.20,  77.82,  83.49,  100.0,"{:.2f}%"),
                ("HR Precision %",  84.64,  87.34,  85.33,  100.0,"{:.2f}%"),
                ("RMSE (lower is better)", 25.44,  28.30,  25.18,  35.0, "{:.2f}"),
                ("MAE (lower is better)",  14.44,  16.52,  14.22,  25.0, "{:.2f}"),
            ]
            # Legend pills
            leg = [("V3.8.1_2300_Clean (Historical Champion)", EMERALD_LT), ("V3.9_RT_Snapshot_Hybrid (Live Ops)", CYAN), ("V3.12_Residual (Shadow Only)", AMBER)]
            lx = 76
            for lbl, col in leg:
                tw = d.textlength(lbl, font=fnt("demi", 16))
                d.rounded_rectangle((lx, 148, lx + tw + 46, 186), radius=19, fill=rgba(CARD, 0.92), outline=rgba(col, 0.72), width=2)
                d.ellipse((lx + 14, 161, lx + 26, 173), fill=rgba(col, 1.0))
                d.text((lx + 34, 157), lbl, font=fnt("demi", 16), fill=rgba(TEXT_HI, 0.98))
                lx += tw + 68

            grow = ease_out(smooth(0.06, 0.65, p))
            for i, (mname, v1, v2, v3, vmax, fmt_s) in enumerate(metrics):
                col_i, row_i = i % 3, i // 3
                x0 = 76 + col_i * 598
                y0 = 224 + row_i * 290
                d.rounded_rectangle((x0, y0, x0 + 568, y0 + 256), radius=18, fill=rgba(CARD, 0.94), outline=rgba(TEAL, 0.34), width=2)
                d.text((x0 + 30, y0 + 22), mname, font=fnt("bold", 24), fill=rgba(TEXT_HI, 1.0))
                for bi, (val, col, tag) in enumerate(((v1, EMERALD_LT, "V3.8.1"), (v2, CYAN, "V3.9 RT"), (v3, AMBER, "V3.12"))):
                    by = y0 + 78 + bi * 54
                    d.text((x0 + 30, by + 4), tag, font=fnt("medium", 16), fill=rgba(TEXT_DIM, 0.95))
                    bx0, bx_max = x0 + 114, 344
                    d.rounded_rectangle((bx0, by + 6, bx0 + bx_max, by + 28), radius=10, fill=rgba(SLATE, 0.16))
                    bw = max(6, int(bx_max * (val / vmax) * grow))
                    d.rounded_rectangle((bx0, by + 6, bx0 + bw, by + 28), radius=10, fill=rgba(col, 0.95))
                    d.text((bx0 + bx_max + 14, by + 3), fmt_s.format(val), font=fnt("bold", 18), fill=rgba(col, 1.0))
            d.text((76, 822), "Full metrics, class-wise breakdown & limitations published in docs/COMPLETE_TECHNICAL_EVALUATION_REPORT.md", font=fnt("regular", 18), fill=rgba(TEXT_DIM, 0.95))

        elif seg_id == "s08_dashboard":
            self._header(d, "Live Flask Web Platform  ·  Zero External CDNs", "Interactive India AQI Map Dashboard", TEAL, smooth(0.0, 0.18, p))
            sc = 0.98 + 0.045 * p
            ken_burns_paste(img, self.br_dash, W // 2, 540, sc, alpha=1.0)

        elif seg_id == "s09_forecast":
            self._header(d, "Calibrated Uncertainty & 5-Tier Guidance", "Next-Day Forecast & Conformal Intervals", CYAN, smooth(0.0, 0.18, p))
            sc = 0.98 + 0.045 * p
            ken_burns_paste(img, self.br_fc, W // 2, 536, sc, alpha=1.0)
            # Crisp opaque bottom-right overlay card with real dynamic avatar showcase
            if p > 0.30:
                ap = ease_out(smooth(0.30, 0.50, p))
                mini = self.avatar_strip.resize((680, 212), Image.LANCZOS)
                card_ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                cd = ImageDraw.Draw(card_ov)
                cd.rounded_rectangle((1176, 704, 1872, 932), radius=14, fill=rgba(BG, 0.98), outline=rgba(TEAL, 0.78), width=2)
                card_ov.paste(mini, (1184, 712))
                if ap < 0.999:
                    card_ov.putalpha(card_ov.split()[3].point(lambda px: int(px * ap)))
                img.alpha_composite(card_ov)

        elif seg_id == "s10_health":
            self._header(d, "Non-Clinical Exposure Guidance  ·  26-Entry KB", "Environmental Health Intelligence 360°", EMERALD_LT, smooth(0.0, 0.18, p))
            if p < 0.48:
                ken_burns_paste(img, self.health_info, W // 2, 540, 0.98 + 0.04 * (p / 0.48), alpha=1.0)
            else:
                ken_burns_paste(img, self.br_hi, W // 2, 540, 0.99 + 0.04 * ((p - 0.48) / 0.52), alpha=1.0)

        elif seg_id == "s11_planner_analytics_voice":
            self._header(d, "Everyday Tools  ·  Multilingual Push-to-Talk", "Planner, City Comparison & AirSeva Voice", VIOLET, smooth(0.0, 0.16, p))
            # 3-step sliding carousel of REAL UI screenshots
            if p < 0.35:
                ken_burns_paste(img, self.br_pl, W // 2, 545, 1.12 + 0.04 * (p / 0.35), alpha=1.0)
            elif p < 0.68:
                u = (p - 0.35) / 0.33
                ken_burns_paste(img, self.br_an, W // 2, 545, 1.12 + 0.04 * u, alpha=1.0)
            else:
                u = (p - 0.68) / 0.32
                ken_burns_paste(img, self.br_vo, W // 2, 545, 1.12 + 0.04 * u, alpha=1.0)

        elif seg_id == "s12_outro":
            img.alpha_composite(self.hero_right)
            scrim = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            sd = ImageDraw.Draw(scrim)
            for x in range(int(W * 0.58)):
                u = x / (W * 0.58)
                a = 0.84 if u < 0.60 else 0.84 * (1.0 - smooth(0.60, 1.0, u))
                sd.line([(x, 0), (x, H)], fill=rgba(BG, a))
            img.alpha_composite(scrim)
            a = ease_out(smooth(0.0, 0.28, p))
            d.rounded_rectangle((112, 232, 174, 238), radius=3, fill=rgba(TEAL, a))
            tracked(d, (192, 224), "PLATFORM v3.12  ·  OPEN SOURCE (MIT)", fnt("demi", 16), rgba(TEAL_BRIGHT, a), trk=2.4)
            d.text((110, 272), "AirSeva", font=fnt("bold", 122), fill=rgba(TEXT_HI, a))
            d.text((112, 424), "Predictive Air Quality &", font=fnt("demi", 40), fill=rgba((226, 232, 240), a))
            d.text((112, 476), "Environmental Health Intelligence", font=fnt("demi", 40), fill=rgba((226, 232, 240), a))
            d.text((112, 560), "Predict the Air. Understand the Risk. Plan Your Day.", font=fnt("medium", 27), fill=rgba(TEAL_BRIGHT, a))
            d.rounded_rectangle((112, 636, 700, 694), radius=29, fill=rgba((10, 24, 38), 0.92 * a), outline=rgba(TEAL, 0.72 * a), width=2)
            d.text((146, 650), "github.com/NagulSyed123/AirSeva", font=fnt("bold", 24), fill=rgba(TEXT_HI, a))
            d.text((112, 728), "Syed Nagulmeera  ·  B.Tech CSE (AIML), SRM University AP", font=fnt("regular", 21), fill=rgba(TEXT_DIM, a))

        img.alpha_composite(ov)
        return img

    def render_at(self, t: float) -> Image.Image:
        # Locate active segment
        seg_idx = len(self.segs) - 1
        for i, s in enumerate(self.segs):
            if t < s["end"]:
                seg_idx = i
                break
        seg = self.segs[seg_idx]
        lt = max(0.0, t - seg["start"]) if seg_idx > 0 else t
        dur = seg["end"] - (seg["start"] if seg_idx > 0 else 0.0)
        cur = self.render_scene(seg["id"], lt, dur, t)

        # Smooth 0.35s crossfade into next scene
        rem = seg["end"] - t
        if seg_idx < len(self.segs) - 1 and 0.0 <= rem < 0.35:
            nxt = self.segs[seg_idx + 1]
            u = smooth(0.0, 0.35, 0.35 - rem)
            nxt_im = self.render_scene(nxt["id"], 0.0, nxt["end"] - nxt["start"], t)
            cur = Image.blend(cur.convert("RGB"), nxt_im.convert("RGB"), u).convert("RGBA")

        self._draw_subtitle_and_chrome(cur, t, seg, seg_idx)
        return cur.convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--encoder", default="/tmp/encode_mp4")
    ap.add_argument("--preview-dir", default="")
    args = ap.parse_args()

    exp = Path(args.export_dir)
    tl_path = exp / "narration_timeline.json"
    wav_path = exp / "airseva_narration_mix.wav"
    assert tl_path.exists() and wav_path.exists(), "Run generate_narration.py first!"

    r = ProductDemoRenderer(tl_path)
    total_dur = r.total_dur
    n_frames = int(math.ceil(total_dur * FPS))
    print(f"Rendering {n_frames} frames ({total_dur:.2f}s @ {FPS} fps, {W}x{H})...")

    if args.preview_dir:
        pdir = Path(args.preview_dir)
        pdir.mkdir(parents=True, exist_ok=True)
        for s in r.segs:
            mid_t = 0.5 * (s["start"] + s["speech_end"])
            r.render_at(mid_t).save(pdir / f"{s['id']}.png", format="PNG")
        print(f"Saved {len(r.segs)} preview stills to {pdir}")

    tmp = Path(tempfile.mkdtemp(prefix="airseva_demo_frames_"))
    try:
        for i in range(n_frames):
            t = i / FPS
            r.render_at(t).save(tmp / f"frame_{i:05d}.png", format="PNG", compress_level=1)
            if i > 0 and i % 300 == 0:
                print(f"  rendered {i}/{n_frames} ({100*i/n_frames:.0f}%)")
        out_mp4 = exp / "airseva_product_demo.mp4"
        subprocess.run(
            [args.encoder, str(tmp), str(FPS), str(out_mp4), str(wav_path), "8500000"],
            check=True,
        )
        print(f"WROTE {out_mp4} ({out_mp4.stat().st_size:,} B)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
