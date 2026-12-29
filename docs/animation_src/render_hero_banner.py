#!/usr/bin/env python3
"""
AirSeva — Cinematic 15-Second Seamless Animated GitHub Banner & Intro Renderer.

Generates:
  - docs/assets/airseva_hero_static.png      (1600x720 high-res static fallback)
  - docs/assets/airseva_cinematic_intro.mp4  (1600x720 @ 30 fps H.264 MP4, 15.0s)
  - docs/assets/airseva_hero_animated.gif    (900x405 @ 12 fps seamless GIF, ~2.5-4.8 MB target)

Also writes inspection keyframes to --preview-dir when passed.
All motion is periodic across [0, DURATION) so frame N wraps cleanly into frame 0.
Zero external assets fetched over network; uses verified repo data (animation_data.json & india_outline.json).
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
DATA_JSON = Path(__file__).resolve().parent / "animation_data.json"
OUTLINE_JSON = REPO_ROOT / "static" / "data" / "india_outline.json"
ASSETS_DIR = REPO_ROOT / "docs" / "assets"

ANATOMY_CANDIDATES = [
    Path(__file__).resolve().parent / "assets_local" / "cardiopulmonary_anatomy.jpg",
    Path.home() / ".gemini/antigravity/brain/8482f838-5226-48d8-9409-af95170da7c4/cardiopulmonary_anatomy_editorial_1798534880267.jpg",
]
HERO_BASE_CANDIDATES = [
    Path(__file__).resolve().parent / "assets_local" / "hero_art_base.jpg",
    Path.home() / ".gemini/antigravity/brain/8482f838-5226-48d8-9409-af95170da7c4/hero_art_base_1798534872644.jpg",
]

AVENIR = "/System/Library/Fonts/Avenir Next.ttc"
HELV = "/System/Library/Fonts/HelveticaNeue.ttc"

DURATION = 15.0
W, H = 1600, 720

# Palette — strictly AirSeva midnight-navy, emerald, cyan, atmospheric blue
BG = (6, 11, 20)            # #060B14
NAVY_MID = (11, 21, 36)     # #0B1524
CARD_BG = (12, 23, 38)
EMERALD = (16, 185, 129)    # #10B981
EMERALD_LT = (52, 211, 153) # #34D399
TEAL = (45, 212, 191)       # #2DD4BF
TEAL_BRIGHT = (94, 234, 212)
CYAN = (56, 189, 248)       # #38BDF8
ATMOS_BLUE = (96, 165, 250)
AMBER = (251, 191, 36)      # #FBBF24
ORANGE = (251, 146, 60)
CORAL = (248, 113, 113)
SLATE = (148, 163, 184)
TEXT_HI = (244, 247, 251)
TEXT_BODY = (203, 213, 225)
TEXT_DIM = (130, 150, 174)

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def fnt(weight: str, size: int) -> ImageFont.FreeTypeFont:
    key = (weight, size)
    if key not in _FONT_CACHE:
        idx = {"bold": 0, "demi": 2, "medium": 5, "regular": 7, "heavy": 8}[weight]
        try:
            _FONT_CACHE[key] = ImageFont.truetype(AVENIR, size, index=idx)
        except Exception:
            _FONT_CACHE[key] = ImageFont.truetype(HELV, size, index=1 if weight in ("bold", "demi", "heavy") else 0)
    return _FONT_CACHE[key]


def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = clamp01((x - edge0) / (edge1 - edge0))
    return t * t * (3.0 - 2.0 * t)


def ease_out_cubic(x: float) -> float:
    t = clamp01(x)
    return 1.0 - (1.0 - t) ** 3


def rgba(rgb: tuple[int, int, int], alpha: float) -> tuple[int, int, int, int]:
    return (rgb[0], rgb[1], rgb[2], int(max(0, min(255, round(alpha * 255)))))


def find_existing(paths: list[Path]) -> Path | None:
    for p in paths:
        if p.exists():
            return p
    return None


def tracked_text(d: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, font_obj: ImageFont.FreeTypeFont, fill: tuple[int, int, int, int], tracking: float = 0.0) -> None:
    x, y = xy
    for ch in text:
        d.text((x, y), ch, font=font_obj, fill=fill)
        x += d.textlength(ch, font=font_obj) + tracking


def draw_bezier_path(d: ImageDraw.ImageDraw, p0, p1, p2, p3, color, width=2, steps=48, t_max=1.0, dashed=False) -> list[tuple[float, float]]:
    pts = []
    n = max(2, int(steps * clamp01(t_max)))
    for i in range(n + 1):
        u = (i / steps)
        if u > t_max:
            u = t_max
        mu = 1.0 - u
        x = mu**3 * p0[0] + 3 * mu**2 * u * p1[0] + 3 * mu * u**2 * p2[0] + u**3 * p3[0]
        y = mu**3 * p0[1] + 3 * mu**2 * u * p1[1] + 3 * mu * u**2 * p2[1] + u**3 * p3[1]
        pts.append((x, y))
    if len(pts) >= 2:
        if dashed:
            for i in range(0, len(pts) - 1, 2):
                d.line([pts[i], pts[i + 1]], fill=color, width=width)
        else:
            d.line(pts, fill=color, width=width, joint="curve")
    return pts


def bezier_pt(p0, p1, p2, p3, u: float) -> tuple[float, float]:
    mu = 1.0 - u
    x = mu**3 * p0[0] + 3 * mu**2 * u * p1[0] + 3 * mu * u**2 * p2[0] + u**3 * p3[0]
    y = mu**3 * p0[1] + 3 * mu**2 * u * p1[1] + 3 * mu * u**2 * p2[1] + u**3 * p3[1]
    return (x, y)


def build_base_backdrop() -> Image.Image:
    """Deep midnight-navy sky with subtle atmospheric blue & teal radial gradients."""
    y_idx = np.linspace(0, 1, H)[:, None]
    x_idx = np.linspace(0, 1, W)[None, :]
    r = 5.0 + 7.0 * (1.0 - y_idx) * 0.3 + 5.0 * y_idx + 0.0 * x_idx
    g = 10.0 + 16.0 * np.exp(-((x_idx - 0.72) ** 2 / 0.14 + (y_idx - 0.45) ** 2 / 0.25)) + 6.0 * y_idx
    b = 18.0 + 26.0 * np.exp(-((x_idx - 0.68) ** 2 / 0.20 + (y_idx - 0.42) ** 2 / 0.30)) + 12.0 * y_idx
    # Soft upper-left atmospheric blue wash
    g += 7.0 * np.exp(-((x_idx - 0.18) ** 2 / 0.16 + (y_idx - 0.25) ** 2 / 0.22))
    b += 14.0 * np.exp(-((x_idx - 0.18) ** 2 / 0.16 + (y_idx - 0.25) ** 2 / 0.22))
    arr = np.stack([np.clip(r, 0, 255), np.clip(g, 0, 255), np.clip(b, 0, 255)], axis=-1).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB").convert("RGBA")


def build_skyline_layer(seed: int, depth: int) -> tuple[Image.Image, list[tuple[int, int, int, int]]]:
    """Build minimalist architectural Indian metropolitan skyline silhouette (parallax layer)."""
    rng = np.random.default_rng(seed)
    lw = W + 220
    img = Image.new("RGBA", (lw, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    base_y = H - (125 if depth == 0 else (72 if depth == 1 else 26))
    fill = (10, 20, 35, 210) if depth == 0 else ((8, 16, 28, 240) if depth == 1 else (5, 10, 18, 255))
    edge = (38, 82, 118, 65) if depth == 0 else ((32, 128, 134, 85) if depth == 1 else (45, 212, 191, 60))

    windows = []
    x = 0
    # Subtle iconic civic dome silhouette evocative of Indian metro skyline (far layer)
    if depth == 0:
        dx = 1040
        d.rectangle((dx - 64, base_y - 68, dx + 64, H), fill=fill)
        d.pieslice((dx - 46, base_y - 122, dx + 46, base_y - 30), 180, 360, fill=fill)
        d.line([(dx, base_y - 122), (dx, base_y - 144)], fill=edge, width=2)
        # twin minimalist minarets/spires
        for mx in (dx - 74, dx + 74):
            d.rectangle((mx - 6, base_y - 102, mx + 6, H), fill=fill)
            d.ellipse((mx - 7, base_y - 110, mx + 7, base_y - 96), fill=fill)

    while x < lw:
        bw = int(rng.integers(38, 92 if depth == 0 else (78 if depth == 1 else 110)))
        if depth == 0:
            bh = int(rng.integers(55, 165))
        elif depth == 1:
            bh = int(rng.integers(85, 265))
        else:
            bh = int(rng.integers(60, 190))
        top_y = base_y - bh
        # Occasional tapered modern tower crown
        if rng.random() < 0.25 and bw >= 50:
            d.rectangle((x, top_y + 18, x + bw, H), fill=fill)
            d.rectangle((x + 10, top_y, x + bw - 10, top_y + 20), fill=fill)
            if rng.random() < 0.5:
                d.line([(x + bw // 2, top_y), (x + bw // 2, top_y - 26)], fill=edge, width=2)
        elif rng.random() < 0.20:
            d.polygon([(x, H), (x, top_y + 16), (x + bw, top_y), (x + bw, H)], fill=fill)
        else:
            d.rectangle((x, top_y, x + bw, H), fill=fill)
        # Subtle rim edge
        d.line([(x, top_y + (18 if False else 0)), (x + bw, top_y + (18 if False else 0))], fill=edge, width=1)
        # Delicate distant tower window glints
        if depth >= 1 and bh > 95:
            rows = int(bh // 18)
            cols = max(1, (bw - 16) // 14)
            for rr in range(1, min(rows, 10)):
                for cc in range(cols):
                    if rng.random() < 0.14:
                        wx = x + 9 + cc * 14
                        wy = top_y + 16 + rr * 16
                        windows.append((wx, wy, 5, 3))
        x += bw + int(rng.integers(4, 18))

    # Ground fill strip
    d.rectangle((0, base_y + 4, lw, H), fill=fill)
    return img, windows


def project_india_rings(outline_rings, hubs: dict, box: tuple[float, float, float, float]):
    bx0, by0, bx1, by1 = box
    bw, bh = bx1 - bx0, by1 - by0
    lon_min, lon_max = 67.2, 98.0
    lat_min, lat_max = 6.2, 36.2
    cos_lat = math.cos(math.radians(22.0))
    raw_w = (lon_max - lon_min) * cos_lat
    raw_h = lat_max - lat_min
    sc = min(bw / raw_w, bh / raw_h)
    ox = bx0 + (bw - raw_w * sc) / 2.0
    oy = by0 + (bh - raw_h * sc) / 2.0

    def proj(lon: float, lat: float) -> tuple[float, float]:
        return (ox + (lon - lon_min) * cos_lat * sc, oy + (lat_max - lat) * sc)

    rings_px = [[proj(p[0], p[1]) for p in ring] for ring in outline_rings]
    hubs_px = {name: proj(info["lon"], info["lat"]) for name, info in hubs.items()}
    return rings_px, hubs_px


def prepare_anatomy_cutout(path: Path | None, target_h: int = 560) -> Image.Image | None:
    if not path or not path.exists():
        return None
    src = Image.open(path).convert("RGBA")
    bg_px = src.getpixel((16, 16))[:3]
    arr = np.array(src, dtype=np.float32)
    # Luminance-based alpha feathering so dark navy background dissolves completely!
    dist = np.sqrt(
        (arr[..., 0] - bg_px[0]) ** 2
        + (arr[..., 1] - bg_px[1]) ** 2
        + (arr[..., 2] - bg_px[2]) ** 2
    )
    alpha = np.clip((dist - 10.0) / 34.0, 0.0, 1.0)
    # Also softly fade outer 22% left/right edges
    nw_src = arr.shape[1]
    x_norm = np.linspace(0, 1, nw_src)[None, :]
    edge_x = np.clip(np.minimum(x_norm / 0.22, (1.0 - x_norm) / 0.22), 0.0, 1.0)
    y_norm = np.linspace(0, 1, arr.shape[0])[:, None]
    edge_y = np.clip(np.minimum(y_norm / 0.08, (1.0 - y_norm) / 0.10), 0.0, 1.0)
    final_a = np.clip(alpha * edge_x * edge_y * 255.0, 0, 255).astype(np.uint8)
    out = np.dstack([arr[..., :3].astype(np.uint8), final_a])
    im = Image.fromarray(out, mode="RGBA")
    # Crop tightly around center body silhouette
    crop_l = int(im.width * 0.24)
    crop_r = int(im.width * 0.76)
    im = im.crop((crop_l, 0, crop_r, im.height))
    sc = target_h / im.height
    return im.resize((int(im.width * sc), target_h), Image.LANCZOS)


def prepare_hero_art_right(path: Path | None) -> Image.Image | None:
    if not path or not path.exists():
        return None
    src = Image.open(path).convert("RGBA")
    sc = H / src.height
    nw = int(src.width * sc)
    r = src.resize((nw, H), Image.LANCZOS)
    mask = Image.new("L", (nw, H), 255)
    md = ImageDraw.Draw(mask)
    feath = 260
    for x in range(feath):
        u = x / feath
        md.line([(x, 0), (x, H)], fill=int(255 * u * u * (3 - 2 * u)))
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    canvas.paste(r, (W - nw, 0), mask)
    return canvas


class AirSevaBannerRenderer:
    def __init__(self) -> None:
        self.data = json.loads(DATA_JSON.read_text(encoding="utf-8"))
        self.outline = json.loads(OUTLINE_JSON.read_text(encoding="utf-8"))["rings"]
        self.base_bg = build_base_backdrop()
        self.sky0, _ = build_skyline_layer(101, 0)
        self.sky1, self.win1 = build_skyline_layer(202, 1)
        self.sky2, self.win2 = build_skyline_layer(303, 2)
        self.anatomy = prepare_anatomy_cutout(find_existing(ANATOMY_CANDIDATES), target_h=560)
        self.hero_right = prepare_hero_art_right(find_existing(HERO_BASE_CANDIDATES))

        # Periodic airborne particulate specs (guaranteed seamless loop over DURATION!)
        rng = np.random.default_rng(2026)
        self.particles = []
        for _ in range(88):
            self.particles.append({
                "x0": float(rng.uniform(0, W)),
                "y0": float(rng.uniform(40, H - 40)),
                "cycles_x": int(rng.choice([1, 1, 2])),
                "amp_y": float(rng.uniform(6, 26)),
                "phase": float(rng.uniform(0, 2 * math.pi)),
                "rad": float(rng.uniform(1.2, 3.6)),
                "alpha": float(rng.uniform(0.10, 0.36)),
                "col": TEAL if rng.random() < 0.65 else CYAN,
            })

        # India map layouts for Scenes 1/2/5
        self.rings_s1, self.hubs_s1 = project_india_rings(self.outline, self.data["hubs"], (820, 62, 1480, 658))
        self.rings_s2, self.hubs_s2 = project_india_rings(self.outline, self.data["hubs"], (520, 88, 1080, 626))
        self.absent_ogd = set(self.data.get("active_hubs_absent_ogd", ["Ernakulam", "Kochi"]))
        self.delhi_series = self.data["delhi_paired_oct_nov_2026"]

        # Precompute subtle India glowing fill mask for Scene 1 & 2
        self.india_s1_layer = self._prerender_india_map(self.rings_s1, glow_col=TEAL, fill_alpha=0.11, stroke_alpha=0.80)
        self.india_s2_layer = self._prerender_india_map(self.rings_s2, glow_col=CYAN, fill_alpha=0.13, stroke_alpha=0.85)

    def _prerender_india_map(self, rings_px, glow_col, fill_alpha=0.11, stroke_alpha=0.8) -> Image.Image:
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        # Soft outer glow
        glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        for ring in rings_px:
            if len(ring) >= 3:
                d.polygon(ring, fill=rgba(NAVY_MID, 0.55))
                d.polygon(ring, fill=rgba(glow_col, fill_alpha))
                gd.line(ring + [ring[0]], fill=rgba(glow_col, 0.50), width=6)
        glow = glow.filter(ImageFilter.GaussianBlur(7))
        layer.alpha_composite(glow)
        for ring in rings_px:
            if len(ring) >= 2:
                d.line(ring + [ring[0]], fill=rgba(glow_col, stroke_alpha), width=2)
        return layer

    def _draw_wind_and_particles(self, base: Image.Image, t: float, strength: float = 1.0) -> None:
        """Periodic wind streams & subtle PM2.5 bokeh flecks — seamless over t in [0, DURATION)."""
        if strength <= 0.01:
            return
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        omega = 2.0 * math.pi * (t / DURATION)

        # 6 laminar wind ribbons sweeping cleanly left -> right
        ribbons = [
            (150, 26, 2, 0.0, CYAN, 0.16, 2),
            (238, 34, 1, 1.1, TEAL, 0.19, 3),
            (336, 28, 2, 2.3, ATMOS_BLUE, 0.15, 2),
            (432, 38, 1, 3.6, TEAL_BRIGHT, 0.18, 3),
            (534, 24, 2, 4.7, CYAN, 0.13, 2),
            (618, 20, 1, 5.4, EMERALD_LT, 0.12, 2),
        ]
        for y_base, amp, k_freq, ph, col, al, lw in ribbons:
            pts = []
            for xi in range(0, W + 32, 32):
                xn = xi / W
                y = y_base + amp * math.sin(2.0 * math.pi * k_freq * xn - omega * 2.0 + ph)
                pts.append((xi, y))
            d.line(pts, fill=rgba(col, al * strength), width=lw, joint="curve")
            # Traveling bright airflow packet (periodic!)
            u_head = ((t / DURATION) * 2.0 + ph / (2.0 * math.pi)) % 1.0
            i_start = int(u_head * (len(pts) - 10))
            seg = pts[i_start:i_start + 9]
            if len(seg) >= 2:
                d.line(seg, fill=rgba(TEAL_BRIGHT, min(0.55, al * 2.6 * strength)), width=lw + 1)

        # Floating PM2.5 / dust bokeh specks
        for p in self.particles:
            px = (p["x0"] + (t / DURATION) * p["cycles_x"] * W) % W
            py = p["y0"] + p["amp_y"] * math.sin(omega + p["phase"])
            r = p["rad"]
            d.ellipse((px - r, py - r, px + r, py + r), fill=rgba(p["col"], p["alpha"] * strength))

        base.alpha_composite(ov)

    def _draw_scene1(self, t: float, alpha: float) -> Image.Image:
        """Scene 1 (0–3s): Indian metropolitan skyline with atmospheric haze transitioning to India map."""
        img = self.base_bg.copy()
        s_t = clamp01(t / 3.0)
        map_blend = smoothstep(0.45, 0.92, s_t)
        sky_fade = 1.0 - smoothstep(0.55, 0.95, s_t)

        # Subtle parallax skyward camera drift
        shift0 = -int(t * 14)
        shift1 = -int(t * 28)
        shift2 = -int(t * 44)
        if sky_fade > 0.01:
            sky_ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            sky_ov.alpha_composite(self.sky0, (shift0, int(map_blend * 95)))
            sky_ov.alpha_composite(self.sky1, (shift1, int(map_blend * 130)))
            # Faint window glints (steady low opacity, no flashy blinking)
            wd = ImageDraw.Draw(sky_ov)
            for wx, wy, ww, wh in self.win1:
                wd.rectangle((wx + shift1, wy + int(map_blend * 130), wx + shift1 + ww, wy + int(map_blend * 130) + wh), fill=rgba(TEAL_BRIGHT, 0.22))
            sky_ov.alpha_composite(self.sky2, (shift2, int(map_blend * 165)))
            for wx, wy, ww, wh in self.win2:
                wd.rectangle((wx + shift2, wy + int(map_blend * 165), wx + shift2 + ww, wy + int(map_blend * 165) + wh), fill=rgba(CYAN, 0.26))
            # Subtle stratified atmospheric haze band
            haze = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            hd = ImageDraw.Draw(haze)
            for yi in range(360, H, 2):
                f = (yi - 360) / (H - 360)
                hd.line([(0, yi), (W, yi)], fill=rgba((20, 48, 72), 0.26 * math.sin(f * math.pi)))
            sky_ov.alpha_composite(haze)
            if sky_fade < 0.999:
                a_ch = np.array(sky_ov.split()[3], dtype=np.float32) * sky_fade
                sky_ov.putalpha(Image.fromarray(a_ch.astype(np.uint8)))
            img.alpha_composite(sky_ov)

        self._draw_wind_and_particles(img, t, strength=1.0)

        # India scientific map rising smoothly in second half of Scene 1
        if map_blend > 0.01:
            m_ov = self.india_s1_layer.copy()
            # subtle zoom-in settling
            dy = int((1.0 - map_blend) * 32)
            a_ch = np.array(m_ov.split()[3], dtype=np.float32) * map_blend
            m_ov.putalpha(Image.fromarray(a_ch.astype(np.uint8)))
            img.alpha_composite(m_ov, (0, dy))
            # Faint hub dots waking up
            d_hub = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            dh = ImageDraw.Draw(d_hub)
            for idx, (name, (hx, hy)) in enumerate(self.hubs_s1.items()):
                on = smoothstep(0.50 + idx * 0.014, 0.88 + idx * 0.014, s_t)
                if on > 0:
                    dh.ellipse((hx - 5, hy + dy - 5, hx + 5, hy + dy + 5), fill=rgba(TEAL_BRIGHT, 0.72 * on))
            img.alpha_composite(d_hub)

        # Crisp left headline typography
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        txt_in = smoothstep(0.06, 0.26, s_t)
        y_off = int((1.0 - ease_out_cubic(txt_in)) * 18)

        d.rounded_rectangle((96, 224 + y_off, 144, 229 + y_off), radius=3, fill=rgba(TEAL, txt_in))
        tracked_text(d, (158, 217 + y_off), "INDIA URBAN ATMOSPHERE  ·  27 MONITORING HUBS", fnt("demi", 14), rgba(TEAL_BRIGHT, txt_in), tracking=2.1)
        d.text((94, 260 + y_off), "Air quality changes.", font=fnt("bold", 62), fill=rgba(TEXT_HI, txt_in))
        d.text((94, 336 + y_off), "Tomorrow matters.", font=fnt("bold", 62), fill=rgba(TEAL_BRIGHT, txt_in))
        d.text((96, 428 + y_off), "Forecasting atmospheric shifts across India before tomorrow arrives.", font=fnt("regular", 21), fill=rgba(TEXT_BODY, 0.88 * txt_in))

        # Scene index indicator (bottom left subtle)
        self._draw_scene_progress(d, 0, s_t)
        img.alpha_composite(ov)
        if alpha < 0.999:
            img.putalpha(int(alpha * 255))
        return img

    def _draw_scene2(self, t: float, alpha: float) -> Image.Image:
        """Scene 2 (3–6s): Multi-source atmospheric intelligence converging onto India map & pipeline."""
        img = self.base_bg.copy()
        s_t = clamp01((t - 3.0) / 3.0)
        self._draw_wind_and_particles(img, t, strength=0.65)
        img.alpha_composite(self.india_s2_layer)

        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        # Header top-left / centered above map
        txt_in = smoothstep(0.0, 0.22, s_t)
        d.rounded_rectangle((72, 46, 114, 50), radius=2, fill=rgba(CYAN, txt_in))
        tracked_text(d, (126, 39), "MULTI-SOURCE DATA INTEGRATION", fnt("demi", 13), rgba(CYAN, txt_in), tracking=2.0)
        d.text((72, 62), "Multi-Source Atmospheric Intelligence", font=fnt("bold", 38), fill=rgba(TEXT_HI, txt_in))

        # Left column: ACTIVE OPERATIONAL FEEDS
        op_sources = [
            ("OGD CPCB Live API", "566 stns · 25/27 hubs", EMERALD_LT, 184),
            ("Open-Meteo CAMS Proxy", "Gridded pollutants · 4d", TEAL, 274),
            ("Open-Meteo NWP + BLH", "Wind · Precip · Temp · UV", CYAN, 364),
            ("FMI SILAM v6.1 CTM", "0.2° hourly global CTM", ATMOS_BLUE, 454),
            ("NASA FIRMS VIIRS", "Upwind active-fire FRP", TEAL_BRIGHT, 544),
        ]
        # Right column: HISTORICAL / RESEARCH + Pipeline Hub
        res_sources = [
            ("xKDR Hourly Archive", "2015–2026 · 152M+ rows", AMBER, 200),
            ("ERA5 Reanalysis", "Offline historical (~5d lag)", SLATE, 292),
            ("ECMWF ADS CAMS 00Z", "Offline V3.12 research", AMBER, 384),
        ]

        # Pipeline Target node bottom right
        pipe_box = (1190, 492, 1528, 608)
        d.rounded_rectangle(pipe_box, radius=16, fill=rgba((10, 26, 36), 0.94), outline=rgba(TEAL, 0.85), width=2)
        d.text((1218, 512), "AIRSEVA PIPELINE", font=fnt("bold", 15), fill=rgba(TEAL_BRIGHT, 1.0))
        d.text((1218, 538), "CPCB NAQI QA · ≥16/24h", font=fnt("regular", 15), fill=rgba(TEXT_BODY, 0.92))
        d.text((1218, 562), "Strict IST cutoffs · 0 fabrication", font=fnt("regular", 14), fill=rgba(TEXT_DIM, 0.95))

        tracked_text(d, (72, 148), "OPERATIONAL LIVE FEEDS (SOLID)", fnt("bold", 12), rgba(EMERALD_LT, txt_in), tracking=1.6)
        for i, (name, sub, col, y) in enumerate(op_sources):
            appear = smoothstep(0.02 + i * 0.055, 0.20 + i * 0.055, s_t)
            x0, x1 = 72, 376
            d.rounded_rectangle((x0, y, x1, y + 70), radius=12, fill=rgba(CARD_BG, 0.90 * appear), outline=rgba(col, 0.65 * appear), width=2)
            d.ellipse((x0 + 18, y + 29, x0 + 30, y + 41), fill=rgba(col, appear))
            d.text((x0 + 42, y + 14), name, font=fnt("bold", 17), fill=rgba(TEXT_HI, appear))
            d.text((x0 + 42, y + 40), sub, font=fnt("regular", 14), fill=rgba(TEXT_BODY, 0.85 * appear))

            # Animated convergence arc -> Delhi / India map centroid
            tgt = self.hubs_s2.get(["Delhi", "Lucknow", "Bhopal", "Hyderabad", "Amritsar"][i], (800, 340))
            p0 = (x1 + 4, y + 35)
            p1 = (x1 + 110, y + 35)
            p2 = (tgt[0] - 90, tgt[1])
            p3 = tgt
            draw_bezier_path(d, p0, p1, p2, p3, rgba(col, 0.55 * appear), width=2, t_max=appear)
            if appear > 0.2:
                u = ((s_t * 1.4) + i * 0.19) % 1.0
                px, py = bezier_pt(p0, p1, p2, p3, u)
                d.ellipse((px - 5, py - 5, px + 5, py + 5), fill=rgba(col, 0.95 * appear))

        tracked_text(d, (1190, 162), "HISTORICAL / RESEARCH (DASHED)", fnt("bold", 12), rgba(AMBER, txt_in), tracking=1.6)
        for i, (name, sub, col, y) in enumerate(res_sources):
            appear = smoothstep(0.08 + i * 0.06, 0.26 + i * 0.06, s_t)
            x0, x1 = 1190, 1528
            d.rounded_rectangle((x0, y, x1, y + 70), radius=12, fill=rgba(CARD_BG, 0.86 * appear), outline=rgba(col, 0.55 * appear), width=2)
            d.ellipse((x0 + 18, y + 29, x0 + 30, y + 41), fill=rgba(col, appear))
            d.text((x0 + 42, y + 14), name, font=fnt("bold", 17), fill=rgba(TEXT_HI, appear))
            d.text((x0 + 42, y + 40), sub, font=fnt("regular", 14), fill=rgba(TEXT_BODY, 0.85 * appear))

            # Dashed connector from historical source -> pipeline node
            p0 = (x0 - 4, y + 35)
            p1 = (x0 - 75, y + 35)
            p2 = (pipe_box[0] - 80, 550)
            p3 = (pipe_box[0] - 4, 550)
            draw_bezier_path(d, p0, p1, p2, p3, rgba(col, 0.45 * appear), width=2, steps=44, t_max=appear, dashed=True)

        # Feed pulse from India map -> AirSeva pipeline
        hub_src = self.hubs_s2.get("Hyderabad", (780, 420))
        draw_bezier_path(d, hub_src, (990, 490), (1080, 550), (pipe_box[0] - 4, 550), rgba(TEAL, 0.72), width=3, t_max=smoothstep(0.25, 0.75, s_t))

        # Illuminate 27 real Indian hubs on the map (gentle pulsing)
        pulse_phase = 2.0 * math.pi * (t / 1.5)
        for idx, (city, (hx, hy)) in enumerate(self.hubs_s2.items()):
            on = smoothstep(0.08 + idx * 0.015, 0.35 + idx * 0.015, s_t)
            is_live = city not in self.absent_ogd
            col = EMERALD_LT if is_live else SLATE
            if on > 0.02:
                r_pulse = 6 + 9 * (0.5 + 0.5 * math.sin(pulse_phase + idx * 0.6))
                d.ellipse((hx - r_pulse, hy - r_pulse, hx + r_pulse, hy + r_pulse), outline=rgba(col, 0.36 * on), width=2)
                r_dot = 5.5 if city == "Delhi" else 4.0
                d.ellipse((hx - r_dot, hy - r_dot, hx + r_dot, hy + r_dot), fill=rgba(col, 0.96 * on))

        # Compact legend under map
        d.ellipse((634, 636, 644, 646), fill=rgba(EMERALD_LT, 0.95))
        d.text((652, 632), "25 Live OGD Hubs", font=fnt("medium", 14), fill=rgba(TEXT_BODY, 0.9))
        d.ellipse((806, 636, 816, 646), fill=rgba(SLATE, 0.95))
        d.text((824, 632), "2 Archive-Only (Ernakulam, Kochi)", font=fnt("medium", 14), fill=rgba(TEXT_DIM, 0.95))

        self._draw_scene_progress(d, 1, s_t)
        img.alpha_composite(ov)
        if alpha < 0.999:
            img.putalpha(int(alpha * 255))
        return img

    def _draw_scene3(self, t: float, alpha: float) -> Image.Image:
        """Scene 3 (6–9s): Genuine Delhi Oct–Nov 2026 observed vs V3.8.1 forecast with conformal band."""
        img = self.base_bg.copy()
        s_t = clamp01((t - 6.0) / 3.0)
        self._draw_wind_and_particles(img, t, strength=0.35)

        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        txt_in = smoothstep(0.0, 0.20, s_t)
        d.rounded_rectangle((72, 46, 114, 50), radius=2, fill=rgba(EMERALD_LT, txt_in))
        tracked_text(d, (126, 39), "ZERO-LEAKAGE MACHINE LEARNING  ·  REAL DELHI 2026 SERIES", fnt("demi", 13), rgba(EMERALD_LT, txt_in), tracking=1.9)
        d.text((72, 62), "Next-Day AQI Forecasting", font=fnt("bold", 40), fill=rgba(TEXT_HI, txt_in))

        # Left column: 4-step pipeline flow
        steps = [
            ("01", "Data Validation", "CPCB NAQI · [0, 500] cap", CYAN),
            ("02", "Causal Features", "252f strict ≤ 22:59 IST", TEAL),
            ("03", "Ensemble Models", "CatBoost + HistGBR", EMERALD_LT),
            ("04", "Conformal Spread", "80% / 90% Val-Cal-Ext", AMBER),
        ]
        px0, px1 = 72, 430
        for i, (num, title, sub, col) in enumerate(steps):
            ap = smoothstep(0.04 + i * 0.10, 0.26 + i * 0.10, s_t)
            y = 148 + i * 116
            d.rounded_rectangle((px0, y, px1, y + 90), radius=14, fill=rgba(CARD_BG, 0.92 * ap), outline=rgba(col, 0.65 * ap), width=2)
            d.text((px0 + 22, y + 20), num, font=fnt("bold", 26), fill=rgba(col, 0.9 * ap))
            d.text((px0 + 74, y + 18), title, font=fnt("bold", 19), fill=rgba(TEXT_HI, ap))
            d.text((px0 + 74, y + 48), sub, font=fnt("regular", 15), fill=rgba(TEXT_BODY, 0.86 * ap))
            if i < 3:
                d.line([(px0 + 38, y + 92), (px0 + 38, y + 114)], fill=rgba(col, 0.65 * ap), width=2)

        # Right card: REAL observed vs predicted AQI chart
        cx0, cy0, cx1, cy1 = 480, 142, 1528, 558
        d.rounded_rectangle((cx0, cy0, cx1, cy1), radius=18, fill=rgba((9, 18, 31), 0.94), outline=rgba(CYAN, 0.35), width=2)

        # Plot inner box
        gx0, gy0, gx1, gy1 = cx0 + 78, cy0 + 58, cx1 - 38, cy1 - 56
        gw, gh = gx1 - gx0, gy1 - gy0
        y_min, y_max = 60.0, 450.0

        def py_map(val: float) -> float:
            return gy1 - ((val - y_min) / (y_max - y_min)) * gh

        # Subtle gridlines & Y ticks
        for yv in (100, 200, 300, 400):
            yy = py_map(yv)
            col_g = rgba(CORAL, 0.45) if yv == 300 else rgba(SLATE, 0.16)
            if yv == 300:
                for xx in range(int(gx0), int(gx1), 16):
                    d.line([(xx, yy), (min(xx + 9, gx1), yy)], fill=col_g, width=2)
                d.text((gx0 + 10, yy - 22), "High-Risk Threshold (>300 AQI)", font=fnt("demi", 13), fill=rgba(CORAL, 0.90))
            else:
                d.line([(gx0, yy), (gx1, yy)], fill=col_g, width=1)
            d.text((cx0 + 24, yy - 9), str(yv), font=fnt("medium", 14), fill=rgba(TEXT_DIM, 0.95))

        # Chart header inside card (concise left title, generous gap before legend)
        d.text((gx0, cy0 + 20), "Delhi  ·  Oct 8–Nov 8, 2026  (N = 32 genuine pairs)", font=fnt("bold", 15.5), fill=rgba(TEXT_HI, 0.96))

        # Animated reveal along genuine paired Delhi series
        draw_prog = ease_out_cubic(clamp01((s_t - 0.08) / 0.72))
        n = len(self.delhi_series)
        k_float = max(1.0, draw_prog * (n - 1))
        k_full = int(k_float)
        hw80 = self.data["v381_metrics"]["hw80"]

        obs_pts, pred_pts, band_hi, band_lo = [], [], [], []
        for i in range(k_full + 1):
            xx = gx0 + (i / (n - 1)) * gw
            row = self.delhi_series[i]
            obs_pts.append((xx, py_map(row["obs"])))
            pred_pts.append((xx, py_map(row["v381"])))
            band_hi.append((xx, py_map(min(y_max, row["v381"] + hw80))))
            band_lo.append((xx, py_map(max(y_min, row["v381"] - hw80))))

        # Smooth partial tip segment
        if k_full < n - 1:
            frac = k_float - k_full
            r0, r1 = self.delhi_series[k_full], self.delhi_series[k_full + 1]
            xx = gx0 + (k_float / (n - 1)) * gw
            o_val = r0["obs"] + (r1["obs"] - r0["obs"]) * frac
            p_val = r0["v381"] + (r1["v381"] - r0["v381"]) * frac
            obs_pts.append((xx, py_map(o_val)))
            pred_pts.append((xx, py_map(p_val)))
            band_hi.append((xx, py_map(min(y_max, p_val + hw80))))
            band_lo.append((xx, py_map(max(y_min, p_val - hw80))))

        # Uncertainty polygon (80% split-conformal ±23.14 AQI)
        if len(band_hi) >= 2:
            poly = band_hi + list(reversed(band_lo))
            d.polygon(poly, fill=rgba(TEAL, 0.20))
            d.line(band_hi, fill=rgba(TEAL, 0.35), width=1)
            d.line(band_lo, fill=rgba(TEAL, 0.35), width=1)

        if len(obs_pts) >= 2:
            d.line(obs_pts, fill=rgba(TEXT_HI, 0.94), width=3, joint="curve")
            d.line(pred_pts, fill=rgba(EMERALD_LT, 0.96), width=3, joint="curve")
            ox_tip, oy_tip = obs_pts[-1]
            px_tip, py_tip = pred_pts[-1]
            d.ellipse((ox_tip - 5, oy_tip - 5, ox_tip + 5, oy_tip + 5), fill=rgba(TEXT_HI, 1.0))
            d.ellipse((px_tip - 6, py_tip - 6, px_tip + 6, py_tip + 6), fill=rgba(EMERALD_LT, 1.0), outline=rgba(BG, 0.9), width=2)

        # X axis labels
        for idx_lbl in (0, 10, 21, 31):
            xx = gx0 + (idx_lbl / (n - 1)) * gw
            lbl = self.delhi_series[idx_lbl]["date"][5:]
            tw = d.textlength(lbl, font=fnt("medium", 13))
            d.text((xx - tw / 2, gy1 + 12), lbl, font=fnt("medium", 13), fill=rgba(TEXT_DIM, 0.95))

        # Legend inside chart top-right
        lx = gx1 - 418
        ly = cy0 + 21
        d.line([(lx, ly + 8), (lx + 24, ly + 8)], fill=rgba(TEXT_HI, 0.95), width=3)
        d.text((lx + 30, ly), "Observed CPCB", font=fnt("medium", 14), fill=rgba(TEXT_BODY, 0.95))
        d.line([(lx + 150, ly + 8), (lx + 174, ly + 8)], fill=rgba(EMERALD_LT, 0.95), width=3)
        d.text((lx + 180, ly), "V3.8.1 Pred", font=fnt("medium", 14), fill=rgba(EMERALD_LT, 0.98))
        d.rectangle((lx + 278, ly + 3, lx + 298, ly + 13), fill=rgba(TEAL, 0.35), outline=rgba(TEAL, 0.7))
        d.text((lx + 304, ly), "80% Conformal", font=fnt("medium", 14), fill=rgba(TEAL_BRIGHT, 0.95))

        # Bottom distinction strip: Historical Benchmark Champion vs Operational Model
        d.rounded_rectangle((480, 576, 1054, 650), radius=14, fill=rgba((8, 28, 26), 0.94), outline=rgba(EMERALD_LT, 0.75), width=2)
        d.text((502, 588), "V3.8.1_2300_Clean  ·  Historical Benchmark Champion", font=fnt("bold", 15), fill=rgba(EMERALD_LT, 1.0))
        d.text((502, 616), "Dev 2025–26 (N=15,429):  R² 0.8425 · RMSE 25.44 · MAE 14.44 · Acc 89.77%", font=fnt("medium", 12.5), fill=rgba(TEXT_BODY, 0.95))

        d.rounded_rectangle((1072, 576, 1528, 650), radius=14, fill=rgba((10, 24, 38), 0.94), outline=rgba(CYAN, 0.75), width=2)
        d.text((1092, 588), "V3.9_RT_Snapshot_Hybrid  ·  Live Operational", font=fnt("bold", 15), fill=rgba(CYAN, 1.0))
        d.text((1092, 616), "Dev 2025–26:  R² 0.8050 · RMSE 28.30 · HR Prec 87.34%", font=fnt("medium", 12.5), fill=rgba(TEXT_BODY, 0.95))

        self._draw_scene_progress(d, 2, s_t)
        img.alpha_composite(ov)
        if alpha < 0.999:
            img.putalpha(int(alpha * 255))
        return img

    def _draw_scene4(self, t: float, alpha: float) -> Image.Image:
        """Scene 4 (9–12s): Scientific human anatomy + non-clinical 5-tier outdoor guidance."""
        img = self.base_bg.copy()
        s_t = clamp01((t - 9.0) / 3.0)
        self._draw_wind_and_particles(img, t, strength=0.30)

        # Gentle breathing / cardiac pulse behind anatomy (restrained, calm)
        breath = 0.5 + 0.5 * math.sin(2.0 * math.pi * ((t - 9.0) / 3.0))
        glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        cx_a, cy_a = 455, 396
        r_lung = 128 + 14 * breath
        gd.ellipse((cx_a - r_lung, cy_a - r_lung * 0.75, cx_a + r_lung, cy_a + r_lung * 0.75), fill=rgba(TEAL, 0.14 + 0.08 * breath))
        gd.ellipse((cx_a - 46, cy_a + 18, cx_a + 46, cy_a + 98), fill=rgba((244, 114, 94), 0.12 + 0.07 * (0.5 + 0.5 * math.sin(4.0 * math.pi * (t - 9.0) / 3.0))))
        glow = glow.filter(ImageFilter.GaussianBlur(34))
        img.alpha_composite(glow)

        if self.anatomy is not None:
            an_fade = smoothstep(0.0, 0.25, s_t)
            an = self.anatomy.copy()
            if an_fade < 0.999:
                a_ch = np.array(an.split()[3], dtype=np.float32) * an_fade
                an.putalpha(Image.fromarray(a_ch.astype(np.uint8)))
            img.alpha_composite(an, (cx_a - an.width // 2, 134))

        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        txt_in = smoothstep(0.0, 0.22, s_t)
        d.rounded_rectangle((72, 46, 114, 50), radius=2, fill=rgba(TEAL, txt_in))
        tracked_text(d, (126, 39), "ENVIRONMENTAL HEALTH INTELLIGENCE 360°", fnt("demi", 13), rgba(TEAL_BRIGHT, txt_in), tracking=2.0)
        d.text((72, 62), "From Pollution Forecasts to Personalized Exposure Guidance", font=fnt("bold", 34), fill=rgba(TEXT_HI, txt_in))

        # Restrained callout tags pinned directly to lung bronchial tree & heart
        c_ap = smoothstep(0.10, 0.32, s_t)
        d.ellipse((502, 466, 514, 478), fill=rgba(CYAN, c_ap), outline=rgba(TEXT_HI, c_ap), width=2)
        d.line([(514, 472), (620, 348), (656, 348)], fill=rgba(CYAN, 0.85 * c_ap), width=2)
        d.text((666, 330), "Airways & Lungs", font=fnt("bold", 16), fill=rgba(CYAN, c_ap))
        d.text((666, 352), "PM2.5 · PM10 · O3 · NO2", font=fnt("regular", 14), fill=rgba(TEXT_BODY, 0.9 * c_ap))

        d.ellipse((456, 520, 468, 532), fill=rgba((251, 146, 118), c_ap), outline=rgba(TEXT_HI, c_ap), width=2)
        d.line([(456, 526), (308, 496), (272, 496)], fill=rgba((251, 146, 118), 0.85 * c_ap), width=2)
        d.text((92, 478), "Cardiovascular", font=fnt("bold", 16), fill=rgba((251, 146, 118), c_ap))
        d.text((92, 500), "Systemic PM2.5 / CO strain", font=fnt("regular", 14), fill=rgba(TEXT_BODY, 0.9 * c_ap))

        # Right side: 5-tier outdoor activity recommendation card
        rx0, rx1 = 918, 1528
        d.rounded_rectangle((rx0, 146, rx1, 560), radius=18, fill=rgba((10, 20, 34), 0.94), outline=rgba(EMERALD_LT, 0.42), width=2)
        d.text((rx0 + 32, 172), "5-Tier Non-Clinical Guidance Framework", font=fnt("bold", 21), fill=rgba(TEXT_HI, 1.0))
        d.text((rx0 + 32, 204), "Combines AQI + Uncertainty + Weather Hazards + Profile + Activity", font=fnt("regular", 14), fill=rgba(TEXT_DIM, 0.96))

        tiers = [
            (EMERALD_LT, "You can go outside — normal precautions"),
            (AMBER, "You can go outside, but be careful"),
            (ORANGE, "Limit outdoor activities"),
            (CORAL, "Prefer staying indoors"),
            (SLATE, "Insufficient information to recommend"),
        ]
        for i, (col, label) in enumerate(tiers):
            ap = smoothstep(0.06 + i * 0.055, 0.24 + i * 0.055, s_t)
            y = 248 + i * 56
            d.rounded_rectangle((rx0 + 28, y, rx1 - 28, y + 46), radius=10, fill=rgba((16, 29, 46), 0.95 * ap), outline=rgba(col, 0.45 * ap), width=1)
            d.ellipse((rx0 + 46, y + 16, rx0 + 60, y + 30), fill=rgba(col, ap))
            d.text((rx0 + 74, y + 12), label, font=fnt("medium", 16), fill=rgba(TEXT_HI, ap))

        # Explicit non-clinical education disclaimer banner
        d.rounded_rectangle((918, 580, 1528, 646), radius=14, fill=rgba((24, 21, 14), 0.92), outline=rgba(AMBER, 0.65), width=1)
        d.rounded_rectangle((936, 594, 941, 632), radius=3, fill=rgba(AMBER, 0.95))
        d.text((956, 594), "NON-CLINICAL EDUCATIONAL GUIDANCE ONLY", font=fnt("bold", 12.5), fill=rgba(AMBER, 1.0))
        d.text((956, 615), "Does not diagnose disease, guarantee safety, or estimate personal illness risk.", font=fnt("regular", 13.5), fill=rgba(TEXT_BODY, 0.92))

        self._draw_scene_progress(d, 3, s_t)
        img.alpha_composite(ov)
        if alpha < 0.999:
            img.putalpha(int(alpha * 255))
        return img

    def _draw_scene5(self, t: float, alpha: float) -> Image.Image:
        """Scene 5 (12–15s): Harmonic brand reveal unifying map, wind, curve, and anatomy."""
        img = self.base_bg.copy()
        s_t = clamp01((t - 12.0) / 3.0)

        if self.hero_right is not None:
            r_fade = smoothstep(0.0, 0.25, s_t)
            hr = self.hero_right.copy()
            if r_fade < 0.999:
                a_ch = np.array(hr.split()[3], dtype=np.float32) * r_fade
                hr.putalpha(Image.fromarray(a_ch.astype(np.uint8)))
            img.alpha_composite(hr)

        self._draw_wind_and_particles(img, t, strength=0.70)

        # Subtle mini prediction sparkline card bottom-right echoing Scene 3
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        # Scrim left half for razor-sharp brand typography
        scrim = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        sd = ImageDraw.Draw(scrim)
        for x in range(int(W * 0.56)):
            u = x / (W * 0.56)
            a = 0.80 if u < 0.62 else 0.80 * (1.0 - smoothstep(0.62, 1.0, u))
            sd.line([(x, 0), (x, H)], fill=rgba(BG, a))
        img.alpha_composite(scrim)

        # Thin editorial outer border frame
        d.rounded_rectangle((22, 22, W - 22, H - 22), radius=18, outline=rgba(TEAL, 0.22), width=2)

        txt_in = smoothstep(0.04, 0.28, s_t)
        y_off = int((1.0 - ease_out_cubic(txt_in)) * 16)
        x0 = 88

        d.rounded_rectangle((x0, 134 + y_off, x0 + 50, 139 + y_off), radius=3, fill=rgba(TEAL, txt_in))
        tracked_text(d, (x0 + 64, 127 + y_off), "ENVIRONMENTAL INTELLIGENCE  ·  PLATFORM v3.12", fnt("demi", 14), rgba(TEAL_BRIGHT, txt_in), tracking=2.2)
        d.text((x0 - 3, 168 + y_off), "AirSeva", font=fnt("bold", 98), fill=rgba(TEXT_HI, txt_in))
        d.text((x0, 294 + y_off), "Predictive Air Quality &", font=fnt("demi", 34), fill=rgba((226, 232, 240), txt_in))
        d.text((x0, 338 + y_off), "Environmental Health Intelligence", font=fnt("demi", 34), fill=rgba((226, 232, 240), txt_in))
        d.text((x0, 408 + y_off), "Predict the Air. Understand the Risk. Plan Your Day.", font=fnt("medium", 23), fill=rgba(TEAL_BRIGHT, txt_in))

        chips = [
            ("V3.8.1 Benchmark Champion", EMERALD_LT),
            ("V3.9 RT Live", CYAN),
            ("27 Indian Hubs", TEAL),
            ("EN · HI · TE Voice", (167, 139, 250)),
        ]
        cx = x0
        cy = 486 + y_off
        for lbl, col in chips:
            tw = d.textlength(lbl, font=fnt("demi", 14))
            cw = tw + 50
            d.rounded_rectangle((cx, cy, cx + cw, cy + 38), radius=19, fill=rgba((11, 22, 36), 0.90 * txt_in), outline=rgba(col, 0.58 * txt_in), width=2)
            d.ellipse((cx + 15, cy + 13, cx + 27, cy + 25), fill=rgba(col, txt_in))
            d.text((cx + 36, cy + 9), lbl, font=fnt("demi", 14), fill=rgba(TEXT_HI, txt_in))
            cx += cw + 12

        d.text((x0, 568 + y_off), "Zero-Leakage IST Cutoffs  ·  Split-Conformal Intervals  ·  MIT Open Source", font=fnt("regular", 14), fill=rgba(TEXT_DIM, 0.95 * txt_in))

        # Mini animated observed-vs-pred sparkline pill bottom-right (ties Scene 3 & Scene 5)
        sx0, sy0, sx1, sy1 = 1236, 566, 1546, 666
        sp_in = smoothstep(0.18, 0.45, s_t)
        if sp_in > 0.02:
            d.rounded_rectangle((sx0, sy0, sx1, sy1), radius=12, fill=rgba((9, 18, 31), 0.88 * sp_in), outline=rgba(TEAL, 0.42 * sp_in), width=1)
            d.text((sx0 + 16, sy0 + 11), "Delhi V3.8.1 · R² 0.8425", font=fnt("demi", 12), fill=rgba(TEAL_BRIGHT, sp_in))
            pts_o, pts_p = [], []
            n = len(self.delhi_series)
            for i, row in enumerate(self.delhi_series):
                xx = sx0 + 16 + (i / (n - 1)) * (sx1 - sx0 - 32)
                yo = sy1 - 14 - ((row["obs"] - 60) / 380) * 52
                yp = sy1 - 14 - ((row["v381"] - 60) / 380) * 52
                pts_o.append((xx, yo))
                pts_p.append((xx, yp))
            d.line(pts_o, fill=rgba(TEXT_HI, 0.68 * sp_in), width=2)
            d.line(pts_p, fill=rgba(EMERALD_LT, 0.95 * sp_in), width=2)

        self._draw_scene_progress(d, 4, s_t)
        img.alpha_composite(ov)
        if alpha < 0.999:
            img.putalpha(int(alpha * 255))
        return img

    def _draw_scene_progress(self, d: ImageDraw.ImageDraw, active_idx: int, s_t: float) -> None:
        # Subtle 5-segment progress indicator along bottom center-left
        x0, y0 = 94, H - 30
        seg_w, gap = 36, 8
        for i in range(5):
            sx = x0 + i * (seg_w + gap)
            d.rounded_rectangle((sx, y0, sx + seg_w, y0 + 3), radius=2, fill=rgba(SLATE, 0.25))
            if i < active_idx:
                d.rounded_rectangle((sx, y0, sx + seg_w, y0 + 3), radius=2, fill=rgba(TEAL, 0.72))
            elif i == active_idx:
                d.rounded_rectangle((sx, y0, sx + max(3, seg_w * s_t), y0 + 3), radius=2, fill=rgba(TEAL_BRIGHT, 0.95))

    def render_frame(self, t: float) -> Image.Image:
        """Crossfade seamlessly between 5 scenes (0–3, 3–6, 6–9, 9–12, 12–15) and wrap 14.45->15.0 into t=0."""
        t = t % DURATION
        xf = 0.50  # smooth crossfade window (seconds)
        if t < 3.0 - xf:
            return self._draw_scene1(t, 1.0).convert("RGB")
        if t < 3.0:
            u = smoothstep(3.0 - xf, 3.0, t)
            return Image.blend(self._draw_scene1(t, 1.0).convert("RGB"), self._draw_scene2(max(3.0, t), 1.0).convert("RGB"), u)
        if t < 6.0 - xf:
            return self._draw_scene2(t, 1.0).convert("RGB")
        if t < 6.0:
            u = smoothstep(6.0 - xf, 6.0, t)
            return Image.blend(self._draw_scene2(t, 1.0).convert("RGB"), self._draw_scene3(max(6.0, t), 1.0).convert("RGB"), u)
        if t < 9.0 - xf:
            return self._draw_scene3(t, 1.0).convert("RGB")
        if t < 9.0:
            u = smoothstep(9.0 - xf, 9.0, t)
            return Image.blend(self._draw_scene3(t, 1.0).convert("RGB"), self._draw_scene4(max(9.0, t), 1.0).convert("RGB"), u)
        if t < 12.0 - xf:
            return self._draw_scene4(t, 1.0).convert("RGB")
        if t < 12.0:
            u = smoothstep(12.0 - xf, 12.0, t)
            return Image.blend(self._draw_scene4(t, 1.0).convert("RGB"), self._draw_scene5(max(12.0, t), 1.0).convert("RGB"), u)
        if t < 15.0 - 0.55:
            return self._draw_scene5(t, 1.0).convert("RGB")
        # Seamless wrap into Scene 1 frame t=0!
        u = smoothstep(15.0 - 0.55, 15.0, t)
        return Image.blend(self._draw_scene5(t, 1.0).convert("RGB"), self._draw_scene1(0.0, 1.0).convert("RGB"), u)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps-mp4", type=int, default=30)
    ap.add_argument("--fps-gif", type=int, default=12)
    ap.add_argument("--gif-width", type=int, default=800)
    ap.add_argument("--preview-dir", type=str, default="")
    ap.add_argument("--encoder", type=str, default="/tmp/encode_mp4")
    args = ap.parse_args()

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    renderer = AirSevaBannerRenderer()

    # 1. Static fallback (brand reveal peak clarity)
    static_img = renderer._draw_scene5(13.6, 1.0).convert("RGB")
    static_path = ASSETS_DIR / "airseva_hero_static.png"
    static_img.save(static_path, format="PNG", optimize=True)
    print(f"WROTE {static_path} ({static_path.stat().st_size:,} B)")

    # Optional preview keyframes for visual QA
    if args.preview_dir:
        pdir = Path(args.preview_dir)
        pdir.mkdir(parents=True, exist_ok=True)
        for label, ts in [
            ("scene1_1.2s", 1.2),
            ("scene1_2.4s", 2.4),
            ("scene2_4.5s", 4.5),
            ("scene3_7.8s", 7.8),
            ("scene4_10.6s", 10.6),
            ("scene5_13.6s", 13.6),
            ("loop_seam_14.85s", 14.85),
        ]:
            renderer.render_frame(ts).save(pdir / f"{label}.png", format="PNG")
        print(f"WROTE previews to {pdir}")

    # 2. Full-quality 1600x720 @ 30fps MP4 via native Swift AVAssetWriter
    tmp_dir = Path(tempfile.mkdtemp(prefix="airseva_banner_frames_"))
    try:
        n_frames = int(DURATION * args.fps_mp4)
        for i in range(n_frames):
            t = (i / args.fps_mp4)
            fr = renderer.render_frame(t)
            fr.save(tmp_dir / f"frame_{i:05d}.png", format="PNG", compress_level=1)
            if i > 0 and i % 90 == 0:
                print(f"  rendered MP4 frame {i}/{n_frames}")
        mp4_path = ASSETS_DIR / "airseva_cinematic_intro.mp4"
        subprocess.run(
            [args.encoder, str(tmp_dir), str(args.fps_mp4), str(mp4_path), "-", "6500000"],
            check=True,
        )
        print(f"WROTE {mp4_path} ({mp4_path.stat().st_size:,} B)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # 3. GitHub-compatible seamless GIF (~2-5 MB target, exact 20:9 aspect ratio)
    gw = args.gif_width
    gh = int(round(gw * H / W))
    n_gif = int(DURATION * args.fps_gif)
    gif_frames = []
    # Quantize with a shared representative global palette for zero palette flicker & compact size!
    samples = [renderer.render_frame(DURATION * s / 10.0).resize((gw, gh), Image.LANCZOS) for s in range(10)]
    strip = Image.new("RGB", (gw * 5, gh * 2))
    for idx, im in enumerate(samples):
        strip.paste(im, ((idx % 5) * gw, (idx // 5) * gh))
    palette_im = strip.quantize(colors=64, method=Image.Quantize.MEDIANCUT)

    for i in range(n_gif):
        t = (i / args.fps_gif)
        fr = renderer.render_frame(t).resize((gw, gh), Image.LANCZOS)
        q = fr.quantize(palette=palette_im, dither=Image.Dither.NONE)
        gif_frames.append(q)

    gif_path = ASSETS_DIR / "airseva_hero_animated.gif"
    duration_ms = int(round(1000.0 / args.fps_gif))
    gif_frames[0].save(
        gif_path,
        format="GIF",
        save_all=True,
        append_images=gif_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
        disposal=1,
    )
    print(f"WROTE {gif_path} size=({gw}x{gh}, {n_gif}f @ {args.fps_gif}fps) bytes={gif_path.stat().st_size:,}")


if __name__ == "__main__":
    main()
