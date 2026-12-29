"""Assemble the editable PowerPoint layout for Figure 1 (Cascadia)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.enum.text import PP_ALIGN

import pptx_helpers as pp

OUT_DIR = Path(__file__).resolve().parent / "output"
ASSETS = OUT_DIR / "assets_p2"

BLUE = "#1F5B78"
BLUE_MID = "#4F89A6"
BLUE_LT = "#D6E8F2"
BLUE_BG = "#EBF4F9"
RUST = "#C04A2B"
RUST_MID = "#DC7B5F"
RUST_LT = "#F6DFD7"
RUST_BG = "#FBECE6"
INK = "#1C252C"
SLATE = "#4D5E6B"
CARD_BG = "#F9FAFB"
CARD_BD = "#CDD6DD"
HAIR = "#D9E1E7"


def add_pic_fit(slide, img_path: Path, x: float, y: float, max_w: float, max_h: float,
                center_x: bool = True, center_y: bool = True):
    with Image.open(img_path) as im:
        iw, ih = im.size
    asp = iw / ih
    w = max_w
    h = w / asp
    if h > max_h:
        h = max_h
        w = h * asp
    px = x + (max_w - w) / 2.0 if center_x else x
    py = y + (max_h - h) / 2.0 if center_y else y
    slide.shapes.add_picture(str(img_path), pp.mm(px), pp.mm(py), pp.mm(w), pp.mm(h))
    return px, py, w, h


def add_panel_header(slide, x: float, y: float, letter: str, title: str, w_title: float = 205.0):
    pp.add_rect(slide, x, y, 7.2, 6.8, fill=INK, edge=None, rounded=True, radius=0.10)
    pp.add_text(slide, x, y, 7.2, 6.8, letter, size=15.0, color="#FFFFFF", bold=True, align=PP_ALIGN.CENTER)
    pp.add_text(slide, x + 9.2, y - 0.5, w_title, 7.8, title, size=16.0, color=INK, bold=True)


def draw_mini_sensor_card(slide, x: float, y: float, w: float, h: float, label: str, col: str, mode: str):
    """Flat-editorial miniature sensor trace card with delicate hairline border & left color accent stripe."""
    pp.add_rect(slide, x, y, w, h, fill="#FFFFFF", edge=CARD_BD, pt=0.65, rounded=True, radius=0.04)
    pp.add_rect(slide, x, y, 1.3, h, fill=col, edge=None)
    xs = np.linspace(0, 1, 28)
    if mode == "gnss":
        ys = 0.55 * np.sin(5 * np.pi * xs) * np.exp(-((xs - 0.5) / 0.4) ** 2) + 0.18 * np.cos(11 * np.pi * xs)
    elif mode == "tremor":
        ys = np.exp(-((xs - 0.35) / 0.12) ** 2) * 0.9 + np.exp(-((xs - 0.65) / 0.09) ** 2) * 0.65 - 0.35
    else:
        ys = 0.4 * np.sin(7 * np.pi * xs + 0.8) + 0.22 * np.cos(13 * np.pi * xs)
    pts = [(x + 2.8 + float(xi) * (w - 4.8), y + 4.4 - float(yi) * 2.4) for xi, yi in zip(xs, ys)]
    pp.add_polygon(slide, pts, fill=None, edge=col, pt=1.15, closed=False)
    pp.add_text(slide, x + 1.4, y + h - 5.3, w - 1.8, 5.1, label, size=10.8, color=INK, bold=True, align=PP_ALIGN.CENTER)


def draw_archive_stack(slide, x: float, y: float, w: float = 9.6, h: float = 7.4):
    """Sleek flat-editorial stacked episode archive icon (replaces dated 3D database cylinder clipart)."""
    for dx, dy, fc in [(2.2, -1.8, "#E3EEF4"), (1.1, -0.9, "#F1F6F9"), (0.0, 0.0, "#FFFFFF")]:
        pp.add_rect(slide, x + dx, y + dy, w, h, fill=fc, edge=BLUE, pt=0.75, rounded=True, radius=0.04)
    # Subtle micro-data bars inside top episode card
    pp.add_line(slide, x + 1.6, y + 2.2, x + w - 1.8, y + 2.2, color=BLUE, pt=0.9)
    pp.add_line(slide, x + 1.6, y + 3.9, x + w - 3.0, y + 3.9, color=BLUE_MID, pt=0.8)
    pp.add_line(slide, x + 1.6, y + 5.6, x + w - 2.3, y + 5.6, color=RUST_MID, pt=0.8)


def build_pptx() -> Path:
    prs = Presentation()
    prs.slide_width = pp.mm(340.0)
    prs.slide_height = pp.mm(268.0)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = pp.rgb("#FFFFFF")

    pp.add_line(slide, 117.5, 5.0, 117.5, 263.0, color=HAIR, pt=0.75)
    pp.add_line(slide, 121.0, 157.5, 336.0, 157.5, color=HAIR, pt=0.75)

    # =========================================================================
    # PANEL (a): PyGMT SRTM15+ Cascadia Map + Hairline Native Legend
    # =========================================================================
    add_panel_header(slide, 4.5, 4.5, "a", "Cascadia bathymetry & bands", w_title=106.0)

    map_path = ASSETS / "p2_map_pygmt.png"
    assert map_path.exists(), f"Missing {map_path}"
    add_pic_fit(slide, map_path, 4.0, 13.5, 111.0, 191.5, center_x=True, center_y=True)

    lx, ly, lw, lh = 5.5, 207.0, 108.5, 56.5
    pp.add_rect(slide, lx, ly, lw, lh, fill=CARD_BG, edge=CARD_BD, pt=0.65, rounded=True, radius=0.03)

    row_ys = [ly + 8.5 + i * 13.0 for i in range(4)]
    mx = lx + 8.5
    tx = lx + 16.5

    y0 = row_ys[0]
    pp.add_circle(slide, mx, y0, 2.35, fill=BLUE, edge=INK, pt=0.65)
    pp.add_text(slide, tx, y0 - 4.4, 90, 8.8, "Interior GNSS (B0–B7, training)", size=13.4, color=INK)

    y1 = row_ys[1]
    pp.add_polygon(slide, [(mx, y1 - 2.6), (mx - 2.8, y1 + 2.3), (mx + 2.8, y1 + 2.3)],
                   fill=RUST, edge=INK, pt=0.65)
    pp.add_text(slide, tx, y1 - 4.4, 90, 8.8, "Northern holdout (B8–B9)", size=13.4, color=INK)

    y2 = row_ys[2]
    pp.add_polygon(slide, [(mx, y2 - 2.8), (mx + 2.8, y2), (mx, y2 + 2.8), (mx - 2.8, y2)],
                   fill="#FFFFFF", edge=INK, pt=1.4)
    pp.add_text(slide, tx, y2 - 4.4, 90, 8.8, "Borehole strain (B003 / B004)", size=13.4, color=INK)

    y3 = row_ys[3]
    pp.add_line(slide, mx - 3.8, y3, mx + 3.8, y3, color=BLUE, pt=1.7)
    pp.add_polygon(slide, [(mx, y3 - 2.4), (mx - 1.8, y3), (mx + 1.8, y3)], fill=BLUE, edge=None)
    pp.add_text(slide, tx, y3 - 4.4, 90, 8.8, "Deformation Front & 48.25–48.75°N", size=12.4, color=SLATE)

    # =========================================================================
    # PANEL (b): Real-DEM 3D Cascadia Cutaway + Flat-Editorial Offline RL Loop
    # =========================================================================
    add_panel_header(slide, 121.0, 4.5, "b", "Subduction ETS archive & offline RL two-stage decision loop", w_title=210.0)

    pp.add_text(slide, 120.5, 13.8, 111.0, 7.0, "Cascadia ETS Physical Archive", size=13.5, color=INK, bold=True, align=PP_ALIGN.CENTER)
    add_pic_fit(slide, ASSETS / "p2_subduction_3d.png", 119.0, 23.0, 113.5, 130.5, center_x=True, center_y=True)

    pp.add_line(slide, 233.0, 17.0, 233.0, 152.5, color=HAIR, pt=0.70, dash="sysDot")

    pp.add_text(slide, 235.0, 13.8, 100.0, 7.0, "Offline RL Decision Loop", size=13.5, color=INK, bold=True, align=PP_ALIGN.CENTER)

    # 1. Three miniature flat-editorial sensor cards
    draw_mini_sensor_card(slide, 235.0, 24.5, 25.0, 12.0, "GNSS", BLUE, "gnss")
    draw_mini_sensor_card(slide, 235.0, 39.0, 25.0, 12.0, "Tremor", RUST, "tremor")
    draw_mini_sensor_card(slide, 235.0, 53.5, 25.0, 12.0, "Neigh.", SLATE, "neigh")

    for cy_s in (30.5, 45.0, 59.5):
        pp.add_line(slide, 260.0, cy_s, 265.2, cy_s, color=SLATE, pt=0.85)
    pp.add_line(slide, 265.2, 30.5, 265.2, 59.5, color=SLATE, pt=0.85)
    pp.add_line(slide, 265.2, 45.0, 270.2, 45.0, color=INK, pt=1.10, arrow_end=True, arrow_sz="sm")

    # 2. Belief-state vector s_t + sleek stacked k-NN archive icon
    pp.draw_vector_strip(slide, 271.0, 45.0, 21.5, 5, [BLUE, "#7EA9BF", BLUE_LT, "#FFFFFF", RUST_LT], w=3.5, edge=INK)
    pp.add_text(slide, 275.8, 41.0, 12.0, 8.0, "*s*_{t}", size=13.5, color=INK, bold=True)

    draw_archive_stack(slide, 289.2, 26.2, w=9.6, h=7.4)
    pp.add_text(slide, 301.8, 22.8, 34.0, 11.5, "**k-NN** archive\nmemory", size=11.4, color=INK, line_spacing=1.05)
    pp.add_line(slide, 288.4, 30.8, 276.2, 36.2, color=BLUE, pt=0.95, dash="dash", arrow_end=True, arrow_sz="sm")

    pp.add_line(slide, 272.7, 56.4, 272.7, 62.2, color=INK, pt=1.10, arrow_end=True, arrow_sz="sm")

    # 3. Bellman Q_h Ranking Bars + STIX Eq. (4)
    pp.add_rect(slide, 262.0, 62.8, 29.5, 13.5, fill=CARD_BG, edge=CARD_BD, pt=0.70, rounded=True, radius=0.04)
    pp.add_rect(slide, 262.0, 62.8, 1.4, 13.5, fill=BLUE, edge=None)
    pp.add_rect(slide, 265.0, 65.0, 20.0, 2.5, fill=BLUE, edge=None)
    pp.add_rect(slide, 265.0, 68.5, 12.8, 2.5, fill=BLUE_MID, edge=None)
    pp.add_rect(slide, 265.0, 72.0, 8.2, 2.5, fill=RUST_MID, edge=None)
    pp.add_text(slide, 293.0, 62.3, 36.0, 14.0, "Bellman *Q*_{h}\n**(Eq. 4)**", size=11.6, color=INK, bold=True, line_spacing=1.02)

    add_pic_fit(slide, ASSETS / "eq_p2_q.png", 234.0, 78.2, 67.5, 11.8, center_x=True, center_y=True)

    # 4. Day-23 Lock & 3-Class Probability Simplex Triangle p
    pp.add_line(slide, 272.7, 90.8, 272.7, 102.2, color=INK, pt=1.10, arrow_end=True, arrow_sz="sm")
    pp.draw_lock_icon(slide, 278.5, 96.2, s=0.95, color=INK)
    pp.add_text(slide, 282.3, 92.8, 20.0, 7.0, "Day 23", size=11.4, color=INK, bold=True)

    tx_c, ty_top, ty_bot = 272.7, 103.2, 117.2
    pp.add_polygon(slide, [(tx_c, ty_top), (tx_c - 8.0, ty_bot), (tx_c + 8.0, ty_bot)],
                   fill="#FFFFFF", edge=INK, pt=1.20)
    pp.add_line(slide, tx_c, ty_top + 1.0, tx_c, ty_bot, color=HAIR, pt=0.55)
    pp.add_circle(slide, tx_c + 1.3, ty_bot - 4.7, 1.35, fill=BLUE, edge=None)
    pp.add_text(slide, tx_c + 9.0, 106.2, 9.0, 8.0, "**p**", size=13.8, color=INK, bold=True)
    pp.add_text(slide, 234.0, 104.2, 30.0, 12.0, "Two-Stage Split\n**(Eq. 5)**", size=11.3, color=SLATE, bold=True,
                align=PP_ALIGN.RIGHT, line_spacing=1.05)

    # 5. Branching Arrows -> Sharp Editorial Two-Stage Cards (Evaluability & Cond. Direction)
    pp.add_line(slide, tx_c - 2.0, ty_bot + 0.5, 253.8, 132.5, color=BLUE, pt=1.35, arrow_end=True, arrow_sz="sm")
    pp.add_line(slide, tx_c + 2.0, ty_bot + 0.5, 294.5, 132.5, color=RUST, pt=1.35, arrow_end=True, arrow_sz="sm")

    pp.add_rect(slide, 234.5, 133.5, 39.0, 18.0, fill=BLUE_BG, edge=BLUE, pt=0.80, rounded=True, radius=0.05)
    pp.add_rect(slide, 234.5, 133.5, 39.0, 1.5, fill=BLUE, edge=None)
    pp.add_text(slide, 235.0, 134.8, 38.0, 16.4, "Sample avail.\n*p*_{eval}", size=12.2, color=BLUE, bold=True,
                align=PP_ALIGN.CENTER, line_spacing=1.05)

    pp.add_rect(slide, 276.5, 133.5, 45.0, 18.0, fill=RUST_BG, edge=RUST, pt=0.80, rounded=True, radius=0.05)
    pp.add_rect(slide, 276.5, 133.5, 45.0, 1.5, fill=RUST, edge=None)
    pp.add_text(slide, 277.0, 134.8, 44.0, 16.4, "Tremor dir.\n*p*_{cond}", size=12.2, color=RUST, bold=True,
                align=PP_ALIGN.CENTER, line_spacing=1.05)

    # 6. Sleek Curved Terracotta Delayed Brier Feedback Arc
    pp.add_arc_polyline(slide, cx=314.0, cy=105.0, rx=18.5, ry=30.8, deg0=58.0, deg1=-56.0,
                        color=RUST, pt=1.75, n=32, arrow_end=True, arrow_sz="sm")
    pp.add_text(slide, 298.5, 93.0, 31.0, 24.5, "Delayed\nBrier\nFeedback\n*(Days 35–83)*",
                size=10.4, color=RUST, bold=True, align=PP_ALIGN.CENTER, line_spacing=1.05)

    # =========================================================================
    # PANEL (c): Unified 84-Day Sequential Episode & Counterfactual Policy Switch
    # =========================================================================
    add_panel_header(slide, 121.0, 160.0, "c", "84-day episode and query switch after swapping early tremor", w_title=214.0)
    add_pic_fit(slide, ASSETS / "p2_pomdp_c.png", 120.5, 169.0, 215.5, 95.5, center_x=True, center_y=True)

    for shp in slide.shapes:
        try:
            shp.shadow.inherit = False
        except Exception:
            pass

    out_pptx = OUT_DIR / "Fig1_editable.pptx"
    prs.save(str(out_pptx))
    print(f"Saved editable PPTX -> {out_pptx}")
    return out_pptx


if __name__ == "__main__":
    build_pptx()
