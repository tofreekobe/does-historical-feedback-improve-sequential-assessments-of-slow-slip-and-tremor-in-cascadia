"""Assemble the editable PowerPoint layout for Figure 1 (Cascadia)."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.enum.text import PP_ALIGN

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "output"
ASSETS = OUT_DIR / "assets_p2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
import pptx_helpers as pp  # noqa: E402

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
    pp.add_text(slide, x + 9.2, y - 0.5, w_title, 7.8, title, size=15.5, color=INK, bold=True)


def draw_mini_sensor_card(slide, x: float, y: float, w: float, h: float, label: str, col: str, mode: str):
    pp.add_rect(slide, x, y, w, h, fill="#FFFFFF", edge=CARD_BD, pt=0.65, rounded=True, radius=0.04)
    pp.add_rect(slide, x, y, 1.3, h, fill=col, edge=None)
    xs = np.linspace(0, 1, 28)
    if mode == "gnss":
        ys = 0.55 * np.sin(5 * np.pi * xs) * np.exp(-((xs - 0.5) / 0.4) ** 2) + 0.18 * np.cos(11 * np.pi * xs)
    elif mode == "tremor":
        ys = np.exp(-((xs - 0.35) / 0.12) ** 2) * 0.9 + np.exp(-((xs - 0.65) / 0.09) ** 2) * 0.65 - 0.35
    else:
        ys = 0.4 * np.sin(7 * np.pi * xs + 0.8) + 0.22 * np.cos(13 * np.pi * xs)
    pts = [(x + 2.6 + float(xi) * (w - 4.4), y + 4.0 - float(yi) * 2.1) for xi, yi in zip(xs, ys)]
    pp.add_polygon(slide, pts, fill=None, edge=col, pt=1.1, closed=False)
    pp.add_text(slide, x + 1.2, y + h - 5.0, w - 1.5, 4.8, label, size=9.8, color=INK, bold=True, align=PP_ALIGN.CENTER)


def draw_archive_stack(slide, x: float, y: float, w: float = 9.0, h: float = 6.8):
    for dx, dy, fc in [(2.0, -1.6, "#E3EEF4"), (1.0, -0.8, "#F1F6F9"), (0.0, 0.0, "#FFFFFF")]:
        pp.add_rect(slide, x + dx, y + dy, w, h, fill=fc, edge=BLUE, pt=0.75, rounded=True, radius=0.04)
    pp.add_line(slide, x + 1.5, y + 2.0, x + w - 1.6, y + 2.0, color=BLUE, pt=0.85)
    pp.add_line(slide, x + 1.5, y + 3.6, x + w - 2.8, y + 3.6, color=BLUE_MID, pt=0.75)
    pp.add_line(slide, x + 1.5, y + 5.2, x + w - 2.1, y + 5.2, color=RUST_MID, pt=0.75)


def build_pptx() -> Path:
    prs = Presentation()
    prs.slide_width = pp.mm(340.0)
    prs.slide_height = pp.mm(268.0)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = pp.rgb("#FFFFFF")

    pp.add_line(slide, 117.5, 5.0, 117.5, 263.0, color=HAIR, pt=0.75)
    pp.add_line(slide, 121.0, 157.5, 336.0, 157.5, color=HAIR, pt=0.75)

    # PANEL (a): PyGMT SRTM15+ Cascadia Map
    add_panel_header(slide, 4.5, 4.5, "a", "Cascadia bathymetry & bands", w_title=106.0)
    add_pic_fit(slide, ASSETS / "p2_map_pygmt.png", 4.0, 13.5, 111.0, 191.5, center_x=True, center_y=True)

    lx, ly, lw, lh = 5.5, 207.0, 108.5, 56.5
    pp.add_rect(slide, lx, ly, lw, lh, fill=CARD_BG, edge=CARD_BD, pt=0.65, rounded=True, radius=0.03)
    row_ys = [ly + 8.5 + i * 13.0 for i in range(4)]
    mx, tx = lx + 8.5, lx + 16.5

    pp.add_circle(slide, mx, row_ys[0], 2.35, fill=BLUE, edge=INK, pt=0.65)
    pp.add_text(slide, tx, row_ys[0] - 4.4, 90, 8.8, "Interior GNSS (B0–B7, training)", size=13.2, color=INK)

    pp.add_polygon(slide, [(mx, row_ys[1] - 2.6), (mx - 2.8, row_ys[1] + 2.3), (mx + 2.8, row_ys[1] + 2.3)],
                   fill=RUST, edge=INK, pt=0.65)
    pp.add_text(slide, tx, row_ys[1] - 4.4, 90, 8.8, "Northern holdout (B8–B9)", size=13.2, color=INK)

    pp.add_polygon(slide, [(mx, row_ys[2] - 2.8), (mx + 2.8, row_ys[2]), (mx, row_ys[2] + 2.8), (mx - 2.8, row_ys[2])],
                   fill="#FFFFFF", edge=INK, pt=1.4)
    pp.add_text(slide, tx, row_ys[2] - 4.4, 90, 8.8, "Borehole strain (B003 / B004)", size=13.2, color=INK)

    pp.add_line(slide, mx - 3.8, row_ys[3], mx + 3.8, row_ys[3], color=BLUE, pt=1.7)
    pp.add_polygon(slide, [(mx, row_ys[3] - 2.4), (mx - 1.8, row_ys[3]), (mx + 1.8, row_ys[3])], fill=BLUE, edge=None)
    pp.add_text(slide, tx, row_ys[3] - 4.4, 90, 8.8, "Deformation Front & 48.25–48.75°N", size=12.2, color=SLATE)

    # PANEL (b): Schematic Subduction Cutaway + STRICTLY SEPARATED Training vs. Frozen Test Replay!
    add_panel_header(slide, 121.0, 4.5, "b", "Schematic margin archive, historical fit & frozen test replay", w_title=212.0)

    pp.add_text(slide, 120.5, 13.5, 108.0, 6.5, "Cascadia ETS Archive (Schematic)", size=12.8, color=INK, bold=True, align=PP_ALIGN.CENTER)
    add_pic_fit(slide, ASSETS / "p2_subduction_3d.png", 119.0, 20.5, 110.5, 127.5, center_x=True, center_y=True)
    pp.add_text(slide, 119.5, 148.8, 110.0, 6.5,
                "Schematic: locked 0–20 km, ETS 25–45 km, ~40 mm/yr (Hyndman & Wang 1995)",
                size=8.7, color=SLATE, italic=True, align=PP_ALIGN.CENTER)

    pp.add_line(slide, 231.0, 16.0, 231.0, 153.5, color=HAIR, pt=0.70, dash="sysDot")

    # RIGHT HALF OF PANEL (b): Two distinct framed zones so training feedback NEVER loops from test evaluation!
    # Zone 1 (Top): Historical Training Fit (2010–2022, interior B0–B7) — delayed outcomes feed Q_h HERE ONLY
    pp.add_rect(slide, 233.5, 14.0, 102.0, 52.5, fill=BLUE_BG, edge=BLUE_MID, pt=0.80, rounded=True, radius=0.04)
    pp.add_rect(slide, 233.5, 14.0, 102.0, 6.8, fill=BLUE, edge=None)
    pp.add_text(slide, 235.0, 14.2, 99.0, 6.4, "**1. Historical fit (2010–2022, B0–B7):** Bellman *Q*_{h} trained",
                size=10.6, color="#FFFFFF", bold=True, align=PP_ALIGN.LEFT)

    draw_archive_stack(slide, 237.5, 25.0, w=9.5, h=7.0)
    pp.add_text(slide, 250.2, 22.8, 43.0, 11.5, "Past Days 0–20 +\nDays 35–83 labels\n(**18-NN** memory)",
                size=9.8, color=INK, line_spacing=1.05)

    # Historical-only feedback arrow from past Days 35-83 to Q_h
    pp.add_line(slide, 293.5, 29.0, 300.0, 29.0, color=BLUE, pt=1.15, arrow_end=True, arrow_sz="sm")
    pp.add_rect(slide, 300.5, 22.8, 32.5, 13.0, fill="#FFFFFF", edge=BLUE, pt=0.80, rounded=True, radius=0.04)
    pp.add_text(slide, 301.2, 23.4, 31.0, 12.0, "Bellman *Q*_{h}\n**(Eq. 4)**", size=10.8, color=BLUE, bold=True,
                align=PP_ALIGN.CENTER, line_spacing=1.05)

    add_pic_fit(slide, ASSETS / "eq_p2_q.png", 236.0, 39.2, 97.0, 12.5, center_x=True, center_y=True)
    pp.add_text(slide, 236.0, 53.2, 97.0, 11.5,
                "Historical Days 35–83 Brier outcomes fit *Q*_{h}; weights **frozen** before 2023–2026 replay",
                size=9.4, color=SLATE, italic=True, align=PP_ALIGN.CENTER, line_spacing=1.05)

    # Arrow carrying FROZEN policy down into Zone 2 (no upward arrow back!)
    pp.add_line(slide, 284.5, 66.5, 284.5, 74.5, color=INK, pt=1.35, arrow_end=True, arrow_sz="sm")
    pp.add_text(slide, 286.5, 67.5, 50.0, 5.8, "Frozen policy (no test refit)", size=9.4, color=INK, bold=True)

    # Zone 2 (Bottom): Frozen Replay (2023–2026) -> Within-task query update -> Lock Day 23 -> Two-stage scoring
    pp.add_rect(slide, 233.5, 75.0, 102.0, 78.5, fill=CARD_BG, edge=CARD_BD, pt=0.80, rounded=True, radius=0.04)
    pp.add_rect(slide, 233.5, 75.0, 102.0, 6.8, fill=INK, edge=None)
    pp.add_text(slide, 235.0, 75.2, 99.0, 6.4, "**2. Frozen replay (2023–2026):** query & scoring",
                size=10.6, color="#FFFFFF", bold=True, align=PP_ALIGN.LEFT)

    # Three Days 0-20 candidate sources
    draw_mini_sensor_card(slide, 235.5, 84.5, 28.0, 11.2, "Local GNSS", BLUE, "gnss")
    draw_mini_sensor_card(slide, 235.5, 97.5, 28.0, 11.2, "Tremor", RUST, "tremor")
    draw_mini_sensor_card(slide, 235.5, 110.5, 28.0, 11.2, "Local−Neigh.", SLATE, "neigh")

    for cy_s in (90.1, 103.1, 116.1):
        pp.add_line(slide, 263.5, cy_s, 267.8, cy_s, color=SLATE, pt=0.80)
    pp.add_line(slide, 267.8, 90.1, 267.8, 116.1, color=SLATE, pt=0.80)
    pp.add_line(slide, 267.8, 103.1, 272.5, 103.1, color=INK, pt=1.05, arrow_end=True, arrow_sz="sm")

    # Within-task state update s_t & Day-23 Lock
    pp.draw_vector_strip(slide, 273.5, 103.1, 20.5, 5, [BLUE, "#7EA9BF", BLUE_LT, "#FFFFFF", RUST_LT], w=3.2, edge=INK)
    pp.add_text(slide, 277.8, 99.2, 10.0, 7.5, "*s*_{t}", size=12.4, color=INK, bold=True)
    pp.add_text(slide, 272.0, 84.0, 32.0, 8.5, "Days 0–20\nstate", size=9.2, color=SLATE, align=PP_ALIGN.CENTER, line_spacing=1.0)

    pp.add_line(slide, 287.0, 103.1, 294.5, 103.1, color=INK, pt=1.05, arrow_end=True, arrow_sz="sm")
    pp.draw_lock_icon(slide, 299.5, 100.0, s=0.90, color=INK)
    pp.add_text(slide, 293.0, 105.5, 20.0, 6.2, "Day 23", size=9.8, color=INK, bold=True, align=PP_ALIGN.CENTER)

    # Forecast simplex p
    tx_c, ty_top, ty_bot = 321.0, 91.0, 104.5
    pp.add_polygon(slide, [(tx_c, ty_top), (tx_c - 7.5, ty_bot), (tx_c + 7.5, ty_bot)],
                   fill="#FFFFFF", edge=INK, pt=1.15)
    pp.add_circle(slide, tx_c + 1.2, ty_bot - 4.4, 1.3, fill=BLUE, edge=None)
    pp.add_text(slide, tx_c - 9.0, 105.2, 18.0, 6.2, "Lock **p**", size=10.4, color=INK, bold=True, align=PP_ALIGN.CENTER)

    # Held-out Days 35-83 Two-stage diagnostics (Eq. 5) — NO loop back to Q_h!
    pp.add_text(slide, 265.0, 114.2, 68.0, 5.4, "Held-out Days 35–83 (Eq. 5)",
                size=8.8, color=SLATE, italic=True, align=PP_ALIGN.CENTER)
    pp.add_line(slide, 321.0, 111.5, 321.0, 122.0, color=INK, pt=1.05)
    pp.add_line(slide, 261.0, 122.0, 321.0, 122.0, color=INK, pt=1.05)
    pp.add_line(slide, 261.0, 122.0, 261.0, 128.5, color=BLUE, pt=1.20, arrow_end=True, arrow_sz="sm")
    pp.add_line(slide, 309.0, 122.0, 309.0, 128.5, color=RUST, pt=1.20, arrow_end=True, arrow_sz="sm")

    pp.add_rect(slide, 236.5, 129.0, 47.0, 21.0, fill=BLUE_BG, edge=BLUE, pt=0.80, rounded=True, radius=0.05)
    pp.add_rect(slide, 236.5, 129.0, 47.0, 1.4, fill=BLUE, edge=None)
    pp.add_text(slide, 237.2, 130.6, 45.6, 18.5, "Match eligibility\n*q* = *p*_{eval}", size=11.0, color=BLUE, bold=True,
                align=PP_ALIGN.CENTER, line_spacing=1.05)

    pp.add_rect(slide, 286.5, 129.0, 46.5, 21.0, fill=RUST_BG, edge=RUST, pt=0.80, rounded=True, radius=0.05)
    pp.add_rect(slide, 286.5, 129.0, 46.5, 1.4, fill=RUST, edge=None)
    pp.add_text(slide, 287.2, 130.6, 45.1, 18.5, "Cond. contrast\ndir. **r** (Eq. 5)", size=11.0, color=RUST, bold=True,
                align=PP_ALIGN.CENTER, line_spacing=1.05)

    # PANEL (c): 84-day episode and query-switch example
    add_panel_header(slide, 121.0, 160.0, "c", "84-day replay: swapping early tremor switches Query 2 (outcome fixed)", w_title=214.0)
    add_pic_fit(slide, ASSETS / "p2_pomdp_c.png", 120.5, 169.0, 215.5, 95.5, center_x=True, center_y=True)

    for shp in slide.shapes:
        try:
            shp.shadow.inherit = False
        except Exception:
            pass

    prs.core_properties.author = ""
    prs.core_properties.last_modified_by = ""
    prs.core_properties.comments = ""
    prs.core_properties.title = "Cascadia Figure 1"

    out_pptx = OUT_DIR / "Fig1_editable.pptx"
    prs.save(str(out_pptx))
    print(f"Saved P2 publication editable PPTX -> {out_pptx}")
    return out_pptx


if __name__ == "__main__":
    build_pptx()
