"""Self-contained OOXML helpers and STIX math rendering for editable PowerPoint figures."""
from __future__ import annotations

import math
import re
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn
from pptx.util import Cm, Pt


def mm(val: float):
    """Convert millimetres to python-pptx length units."""
    return Cm(val / 10.0)


def rgb(hex_str: str) -> RGBColor:
    """Convert a #RRGGBB hex string to RGBColor."""
    h = hex_str.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def set_dash(line, kind: str = "dash") -> None:
    ln = line._get_or_add_ln()
    for child in list(ln):
        if child.tag.endswith("prstDash"):
            ln.remove(child)
    ln.append(parse_xml(
        f'<a:prstDash xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" val="{kind}"/>'
    ))


def set_arrow(line, tail: bool = True, head: bool = False, size: str = "med") -> None:
    ln = line._get_or_add_ln()
    for tag in ("headEnd", "tailEnd"):
        for child in list(ln):
            if child.tag.endswith(tag):
                ln.remove(child)
    if head:
        ln.append(parse_xml(
            f'<a:headEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            f'type="triangle" w="{size}" len="{size}"/>'
        ))
    if tail:
        ln.append(parse_xml(
            f'<a:tailEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            f'type="triangle" w="{size}" len="{size}"/>'
        ))


def set_alpha(shape, alpha_pct: int) -> None:
    sp_pr = shape._element.spPr
    solid = sp_pr.find(qn("a:solidFill"))
    if solid is not None and len(solid):
        clr = solid[0]
        for child in list(clr):
            if child.tag.endswith("alpha"):
                clr.remove(child)
        clr.append(parse_xml(
            f'<a:alpha xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            f'val="{alpha_pct * 1000}"/>'
        ))


def add_line(slide, x0: float, y0: float, x1: float, y1: float, color: str = "#4D5E6B",
             pt: float = 1.1, dash: str | None = None, arrow_end: bool = False,
             arrow_both: bool = False, arrow_sz: str = "med"):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, mm(x0), mm(y0), mm(x1), mm(y1))
    conn.line.color.rgb = rgb(color)
    conn.line.width = Pt(pt)
    if dash:
        set_dash(conn.line, dash)
    if arrow_both:
        set_arrow(conn.line, tail=True, head=True, size=arrow_sz)
    elif arrow_end:
        set_arrow(conn.line, tail=True, head=False, size=arrow_sz)
    return conn


def add_polygon(slide, pts: list[tuple[float, float]], fill: str | None = None,
                edge: str | None = None, pt: float = 0.8, closed: bool = True,
                dash: str | None = None, alpha: int | None = None):
    fb = slide.shapes.build_freeform(mm(pts[0][0]), mm(pts[0][1]))
    fb.add_line_segments([(mm(x), mm(y)) for x, y in pts[1:]], close=closed)
    shp = fb.convert_to_shape()
    if fill and closed:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
        if alpha is not None:
            set_alpha(shp, alpha)
    else:
        shp.fill.background()
    if edge:
        shp.line.color.rgb = rgb(edge)
        shp.line.width = Pt(pt)
        if dash:
            set_dash(shp.line, dash)
    else:
        shp.line.fill.background()
    return shp


def add_rect(slide, x: float, y: float, w: float, h: float, fill: str | None = None,
             edge: str | None = None, pt: float = 0.8, dash: str | None = None,
             rounded: bool = False, radius: float = 0.12, alpha: int | None = None):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(kind, mm(x), mm(y), mm(w), mm(h))
    if rounded and shp.adjustments:
        shp.adjustments[0] = radius
    if fill:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
        if alpha is not None:
            set_alpha(shp, alpha)
    else:
        shp.fill.background()
    if edge:
        shp.line.color.rgb = rgb(edge)
        shp.line.width = Pt(pt)
        if dash:
            set_dash(shp.line, dash)
    else:
        shp.line.fill.background()
    return shp


def add_circle(slide, cx: float, cy: float, r: float, fill: str | None = None,
               edge: str | None = None, pt: float = 1.0, dash: str | None = None,
               alpha: int | None = None):
    shp = slide.shapes.add_shape(MSO_SHAPE.OVAL, mm(cx - r), mm(cy - r), mm(2 * r), mm(2 * r))
    if fill:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
        if alpha is not None:
            set_alpha(shp, alpha)
    else:
        shp.fill.background()
    if edge:
        shp.line.color.rgb = rgb(edge)
        shp.line.width = Pt(pt)
        if dash:
            set_dash(shp.line, dash)
    else:
        shp.line.fill.background()
    return shp


def add_arc_polyline(slide, cx: float, cy: float, rx: float, ry: float, deg0: float, deg1: float,
                     color: str = "#1F5B78", pt: float = 1.2, n: int = 24,
                     arrow_end: bool = False, arrow_sz: str = "sm"):
    angs = np.linspace(math.radians(deg0), math.radians(deg1), n)
    pts = [(cx + rx * math.cos(a), cy + ry * math.sin(a)) for a in angs]
    shp = add_polygon(slide, pts, fill=None, edge=color, pt=pt, closed=False)
    if arrow_end:
        x1, y1 = pts[-1]
        x0, y0 = pts[-3]
        ang = math.atan2(y1 - y0, x1 - x0)
        hl = 2.0 if arrow_sz == "sm" else 2.6
        hw = 1.15 if arrow_sz == "sm" else 1.5
        tip = (x1 + 0.3 * math.cos(ang), y1 + 0.3 * math.sin(ang))
        left = (x1 - hl * math.cos(ang) - hw * math.sin(ang), y1 - hl * math.sin(ang) + hw * math.cos(ang))
        right = (x1 - hl * math.cos(ang) + hw * math.sin(ang), y1 - hl * math.sin(ang) - hw * math.cos(ang))
        add_polygon(slide, [tip, left, right], fill=color, edge=None, closed=True)
    return shp


def add_text(slide, x: float, y: float, w: float, h: float, text: str,
             size: float = 10.0, color: str = "#1C252C", bold: bool = False,
             italic: bool = False, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE,
             font: str = "Arial", line_spacing: float = 1.08):
    tb = slide.shapes.add_textbox(mm(x), mm(y), mm(w), mm(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Cm(0.02)
    for line_idx, raw_line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if line_idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        for b_idx, b_chunk in enumerate(raw_line.split("**")):
            is_bold = bold or bool(b_idx % 2)
            for i_chunk in re.split(r"(\*[^*{}\n]+\*)", b_chunk):
                if not i_chunk:
                    continue
                wrapped_i = len(i_chunk) >= 2 and i_chunk.startswith("*") and i_chunk.endswith("*")
                is_italic = italic or wrapped_i
                clean = i_chunk[1:-1] if wrapped_i else i_chunk
                for part in re.split(r"(\^\{[^}]+\}|_\{[^}]+\})", clean):
                    if not part:
                        continue
                    is_sup = part.startswith("^{")
                    is_sub = part.startswith("_{")
                    run = p.add_run()
                    run.text = part[2:-1] if (is_sup or is_sub) else part
                    run.font.name = font
                    run.font.size = Pt(size)
                    run.font.bold = is_bold
                    run.font.italic = is_italic
                    run.font.color.rgb = rgb(color)
                    if is_sup or is_sub:
                        r_pr = run._r.get_or_add_rPr()
                        r_pr.set("baseline", "32000" if is_sup else "-25000")
    return tb


def draw_vector_strip(slide, x: float, cy: float, h: float, n_cells: int, colors: list[str],
                      w: float = 2.8, edge: str = "#4D5E6B") -> None:
    ch = h / n_cells
    y0 = cy - h / 2.0
    for i in range(n_cells):
        add_rect(slide, x, y0 + i * ch, w, ch, fill=colors[i % len(colors)], edge=edge, pt=0.45)


def draw_lock_icon(slide, cx: float, cy: float, s: float = 1.0, color: str = "#1C252C") -> None:
    bw, bh = 4.0 * s, 3.1 * s
    add_arc_polyline(slide, cx, cy - 0.65 * s, 1.25 * s, 1.55 * s, 180.0, 360.0, color=color, pt=1.45 * s, n=20)
    add_rect(slide, cx - bw / 2, cy - 0.75 * s, bw, bh, fill=color, edge=None, rounded=True, radius=0.18)
    add_circle(slide, cx, cy + 0.75 * s, 0.55 * s, fill="#FFFFFF", edge=None)


def render_math(expr: str, out: Path, fontsize: float = 14.0, color: str = "#1C252C", dpi: int = 600) -> None:
    """Render a LaTeX math string using STIX fonts onto a transparent high-DPI PNG."""
    mpl.rcParams.update({
        "mathtext.fontset": "stix",
        "font.family": "STIXGeneral",
        "axes.unicode_minus": True,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(6.0, 0.8), dpi=dpi)
    fig.patch.set_alpha(0.0)
    fig.text(0.5, 0.5, expr, ha="center", va="center", fontsize=fontsize, color=color)
    fig.savefig(out, dpi=dpi, transparent=True, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
