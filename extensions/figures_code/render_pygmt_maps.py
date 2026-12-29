"""Render shaded-relief SRTM and SRTM15+ study-area maps using PyGMT / GMT 6."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pygmt

ROOT = Path(__file__).resolve().parents[2]
OLD_P1 = ROOT / "实测重构02" / "P1"
OLD_P2 = ROOT / "实测重构02" / "P2"
RAW_P2 = ROOT / "互补与取证03" / "独立形变"
FAULTS_JSON = ROOT / "实测重构02" / "独立复算" / "cgs_fault_traces.geojson"

OUT_DIR = Path(__file__).resolve().parent / "output"
A1 = OUT_DIR / "assets_p1"
A2 = OUT_DIR / "assets_p2"
A1.mkdir(parents=True, exist_ok=True)
A2.mkdir(parents=True, exist_ok=True)

# Pure ASCII scratch folder for GMT C library file I/O on Windows
import tempfile
ASCII_TMP = Path(tempfile.mkdtemp(prefix="pygmt_maps_"))

COOL = "#1F5B78"
WARM = "#C04A2B"
INK = "#1C252C"
SLATE = "#4D5E6B"


def write_editorial_cpts():
    """Write custom muted, low-chroma editorial elevation/bathymetry CPT files (no neon rainbow!)."""
    # 1. Parkfield land topography CPT (250 m to 1150 m: refined Swiss pale alabaster to soft warm slate-stone)
    pkf_cpt = ASCII_TMP / "editorial_pkf.cpt"
    pkf_cpt.write_text(
        "# Editorial muted Swiss relief CPT for Parkfield Coast Ranges (m)\n"
        "250   250/250/248   450   244/243/239\n"
        "450   244/243/239   650   236/234/228\n"
        "650   236/234/228   880   225/222/215\n"
        "880   225/222/215   1150  212/207/199\n"
        "B     250/250/248\n"
        "F     206/201/193\n"
        "N     255/255/255\n",
        encoding="utf-8",
    )

    # 2. Cascadia bathymetry + topography CPT (-4500 m to +3500 m: desaturated ocean blue + subtle warm stone)
    cas_cpt = ASCII_TMP / "editorial_cas.cpt"
    cas_cpt.write_text(
        "# Editorial muted bathymetry & topography CPT for Cascadia (m)\n"
        "-4500 190/213/227   -2800 206/224/235\n"
        "-2800 206/224/235   -1200 221/234/242\n"
        "-1200 221/234/242   0     235/243/248\n"
        "0     247/247/245   450   241/240/235\n"
        "450   241/240/235   1200  232/229/222\n"
        "1200  232/229/222   2200  220/216/208\n"
        "2200  220/216/208   3500  206/201/192\n"
        "B     184/208/223\n"
        "F     198/193/184\n"
        "N     255/255/255\n",
        encoding="utf-8",
    )
    return pkf_cpt, cas_cpt


def render_parkfield_pygmt(pkf_cpt: Path):
    sites = pd.read_csv(OLD_P1 / "station_geometry.csv").set_index("station")
    faults = json.loads(FAULTS_JSON.read_bytes())

    # Region strictly matching the Parkfield array (approx [-4, 6.3] km E, [-7.1, 3.3] km N of XMD1)
    region = [-120.535, -120.410, 35.875, 35.975]
    fig = pygmt.Figure()
    pygmt.config(
        FONT_ANNOT_PRIMARY="8.5p,Helvetica,#1C252C",
        FONT_LABEL="9.5p,Helvetica,#1C252C",
        MAP_FRAME_TYPE="plain",
        MAP_FRAME_PEN="0.7p,#4D5E6B",
        MAP_TICK_PEN_PRIMARY="0.6p,#4D5E6B",
        MAP_TICK_LENGTH_PRIMARY="3p",
        FORMAT_GEO_MAP="ddd.xxF",
    )

    # High-resolution SRTM 1-arcsecond (~30 m) shaded topography, smoothly anti-aliased!
    grid_raw = pygmt.datasets.load_earth_relief(resolution="01s", region=region)
    grid = pygmt.grdfilter(grid=grid_raw, filter="g0.10", distance=4)
    fig.grdimage(
        grid=grid,
        region=region,
        projection="M9.6c",
        cmap=str(pkf_cpt),
        shading="+a315+nt0.42+m0",
        frame=["WSen", "xa0.04", "ya0.03"],
    )
    # Subtle topographic contour hairlines every 100 m
    fig.grdcontour(grid=grid, levels=100, pen="0.25p,#8E9AA3@60")

    # Exact CGS mapped San Andreas fault traces
    for feat in faults["features"]:
        g = feat["geometry"]
        lines = [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]
        for ln in lines:
            arr = np.asarray(ln, float)
            fig.plot(x=arr[:, 0], y=arr[:, 1], pen="1.20p,#3B4750")

    # Plot station groups (strict 2-hue: Cool Steel-Blue = Borehole strain A; Warm Terracotta = Creep B/C)
    # A: B073, B075 (open triangles); B076 (filled triangle)
    for st in ("B073", "B075"):
        fig.plot(x=sites.loc[st, "lon"], y=sites.loc[st, "lat"], style="t0.32c", fill="white", pen=f"1.35p,{COOL}")
    if "B076" in sites.index:
        fig.plot(x=sites.loc["B076", "lon"], y=sites.loc["B076", "lat"], style="t0.30c", fill=COOL, pen="0.8p,white")
    # B: XMD1, XMM1, XVA1* (filled terracotta circles)
    for st in ("XMD1", "XMM1", "XVA1"):
        fig.plot(x=sites.loc[st, "lon"], y=sites.loc[st, "lat"], style="c0.26c", fill=WARM, pen="0.7p,white")
    # C: XPK2, XTA1 (open terracotta diamonds)
    for st in ("XPK2", "XTA1"):
        fig.plot(x=sites.loc[st, "lon"], y=sites.loc[st, "lat"], style="d0.30c", fill="white", pen=f"1.35p,{WARM}")

    # Crisp station annotations with clean subtle light halo so terrain never obscures text
    label_specs = {
        "B073": (0.004, 0.003, "LB", COOL, True),
        "B075": (0.004, 0.003, "LB", COOL, True),
        "B076": (-0.004, 0.004, "RB", COOL, False),
        "XMM1": (0.004, 0.003, "LB", INK, False),
        "XMD1": (-0.004, -0.003, "RT", INK, False),
        "XVA1": (-0.005, -0.003, "RT", INK, True),
        "XPK2": (0.004, 0.003, "LB", INK, False),
        "XTA1": (0.004, 0.003, "LB", INK, False),
    }
    for st, (dx, dy, just, col, is_b) in label_specs.items():
        if st not in sites.index:
            continue
        lbl = f"{st}*" if st == "XVA1" else st
        fnt = f"8.5p,Helvetica-Bold,{col}" if is_b else f"8.2p,Helvetica,{col}"
        fig.text(x=sites.loc[st, "lon"] + dx, y=sites.loc[st, "lat"] + dy, text=lbl,
                 justify=just, font=fnt, fill="white@30", clearance="1p/1p")

    # Fault strike arrow (320° NW) using explicit PyGMT vector syntax + crisp label
    fig.plot(data=[[ -120.506, 35.948, 320.0, 1.15 ]], style="V0.18c+e+h0.5", pen=f"1.1p,{INK}", fill=INK)
    fig.text(x=-120.517, y=35.945, text="320° (NW)", justify="CM", font=f"7.6p,Helvetica-Bold,{SLATE}",
             fill="white@25", clearance="1.2p/1.2p")
    fig.text(x=-120.461, y=35.936, text="2–3 km", justify="CM", font=f"8.0p,Helvetica-BoldOblique,{WARM}",
             fill="white@20", clearance="1.2p/1.2p")
    fig.text(x=-120.461, y=35.930, text="blind gaps", justify="CM", font=f"8.0p,Helvetica-BoldOblique,{WARM}",
             fill="white@20", clearance="1.2p/1.2p")
    fig.text(x=-120.483, y=35.968, text="Middle Mountain", justify="CM", font="7.6p,Helvetica-Oblique,#4D5E6B",
             fill="white@35", clearance="1p/1p")
    fig.text(x=-120.449, y=35.906, text="San Andreas Fault", justify="CM", angle=-44,
             font="7.5p,Helvetica-Oblique,#3B4750", fill="white@35", clearance="1p/1p")

    # Scale bar neatly inside top-right corner with clean inward margin
    with pygmt.config(FONT_ANNOT_PRIMARY="7.2p,Helvetica,#1C252C", FONT_LABEL="7.2p,Helvetica,#1C252C"):
        fig.basemap(map_scale="jTR+w2k+o0.32c/0.46c+f+lkm", box="+gwhite@15+p0.45p,#B8C4CE")

    # Clean California regional inset (bottom left)
    with fig.inset(position="jBL+w2.55c/2.75c+o0.22c/0.22c", box="+gwhite+p0.6p,#7F8E9B"):
        fig.coast(region=[-124.8, -114.0, 32.2, 42.3], projection="M2.55c",
                  land="#ECEFF2", water="#DFECF4", shorelines="0.4p,#6A7A86", borders="2/0.35p,#9BA6B0")
        fig.plot(x=[-123.0, -121.4, -120.485, -119.5, -117.6, -115.8],
                 y=[38.2, 36.8, 35.943, 35.1, 34.3, 33.4], pen="0.9p,#5A6770")
        fig.plot(x=-120.485, y=35.943, style="a0.28c", fill=WARM, pen="0.4p,white")
        fig.text(x=-119.4, y=36.3, text="PKF", justify="LM", font=f"6.8p,Helvetica-Bold,{WARM}")
        fig.text(x=-117.6, y=40.3, text="CA", justify="CM", font="7.0p,Helvetica,#4D5E6B")

    # Subtle compact elevation colorbar at bottom
    with pygmt.config(FONT_ANNOT_PRIMARY="7.5p,Helvetica,#4D5E6B", FONT_LABEL="8.0p,Helvetica,#4D5E6B",
                      MAP_TICK_LENGTH_PRIMARY="2p"):
        fig.colorbar(cmap=str(pkf_cpt), position="JBC+w5.2c/0.20c+o0c/0.75c+h",
                     frame=["xa300", "x+lElevation (m)"])

    tmp_png = ASCII_TMP / "p1_map_pygmt.png"
    fig.savefig(tmp_png, dpi=600, transparent=True, crop=True)
    out_png = A1 / "p1_map_pygmt.png"
    shutil.copy2(tmp_png, out_png)
    print(f"Saved PyGMT Parkfield shaded-relief map -> {out_png}")


def render_cascadia_pygmt(cas_cpt: Path):
    m = pd.read_csv(OLD_P2 / "outputs/stations_UNR.csv")
    locs = []
    for site in ("B003", "B004"):
        md = (RAW_P2 / "raw/strain" / f"{site}.README.txt").read_text(encoding="utf8", errors="replace")
        hit = re.search(r"Latitude\s+([\d.-]+)\s+Longitude\s+([\d.-]+)", md)
        assert hit
        locs.append((float(hit[2]), float(hit[1])))
    b_lons, b_lats = zip(*locs)

    region = [-129.2, -121.3, 40.25, 50.75]
    fig = pygmt.Figure()
    pygmt.config(
        FONT_ANNOT_PRIMARY="8.5p,Helvetica,#1C252C",
        FONT_LABEL="9.5p,Helvetica,#1C252C",
        MAP_FRAME_TYPE="plain",
        MAP_FRAME_PEN="0.7p,#4D5E6B",
        MAP_TICK_PEN_PRIMARY="0.6p,#4D5E6B",
        MAP_TICK_LENGTH_PRIMARY="3p",
        FORMAT_GEO_MAP="dddF",
    )

    # Shaded bathymetry + topography (SRTM15+ v2.7 1-arcminute!)
    grid = pygmt.datasets.load_earth_relief(resolution="01m", region=region)
    fig.grdimage(
        grid=grid,
        region=region,
        projection="M6.8c",
        cmap=str(cas_cpt),
        shading="+a315+nt0.48+m0",
        frame=["WSen", "xa3", "ya3"],
    )
    # Crisp shoreline + political borders
    fig.coast(shorelines="0.65p,#3E4E59", resolution="i",
              borders=["1/0.55p,#6E7E8A,--", "2/0.40p,#8E9CA6,."])

    # Approximate Cascadia Subduction Deformation Front (trench toe along base of continental slope)
    trench_lon = [-125.05, -125.15, -125.25, -125.45, -125.60, -125.85, -126.25, -126.90, -127.65, -128.45]
    trench_lat = [40.40,   41.50,   42.80,   44.00,   45.20,   46.40,   47.60,   48.70,   49.65,   50.45]
    fig.plot(x=trench_lon, y=trench_lat, pen="0.95p,#2E5E7A", style="f0.45c/0.11c+r+t", fill="#2E5E7A")
    fig.text(x=-126.75, y=44.6, text="Cascadia", justify="CM", angle=78, font="7.6p,Helvetica-Oblique,#2E5E7A")
    fig.text(x=-126.35, y=44.4, text="Deformation Front", justify="CM", angle=78, font="7.0p,Helvetica-Oblique,#2E5E7A")
    fig.text(x=-127.55, y=43.05, text="Juan de Fuca", justify="CM", font="7.6p,Helvetica-Oblique,#34617B")
    fig.text(x=-127.55, y=42.62, text="Plate", justify="CM", font="7.6p,Helvetica-Oblique,#34617B")

    # 1-degree latitude band dividers (40.5 to 50.5) & excluded buffer strip 48.25-48.75°N
    for lat_b in np.arange(40.5, 51.0, 1.0):
        fig.plot(x=[-129.2, -121.3], y=[lat_b, lat_b], pen="0.45p,#6F7F8A,.")
    fig.plot(x=[-129.2, -121.3, -121.3, -129.2, -129.2], y=[48.25, 48.25, 48.75, 48.75, 48.25],
             fill="p28+b#EBF0F3@30+f#9AA7B2", pen="0.45p,#8C99A4")
    fig.text(x=-126.95, y=48.50, text="Excluded buffer (48.25°–48.75°N)", justify="CM",
             font="6.3p,Helvetica-Oblique,#4D5E6B", fill="#F2F5F7@15", clearance="1p/0.8p")

    # GNSS stations: B0-B7 interior (Cool Steel-Blue circles) vs B8-B9 northern holdout (Warm Terracotta triangles)
    sel_in = m.band.lt(8)
    sel_ho = m.band.ge(8)
    fig.plot(x=m.loc[sel_in, "lon"], y=m.loc[sel_in, "lat"], style="c0.145c", fill=COOL, pen="0.30p,white")
    fig.plot(x=m.loc[sel_ho, "lon"], y=m.loc[sel_ho, "lat"], style="t0.205c", fill=WARM, pen="0.35p,white")

    # Borehole strainmeters B003/B004 (crisp open charcoal diamonds) + callout stopping cleanly outside marker
    fig.plot(x=b_lons, y=b_lats, style="d0.26c", fill="white", pen=f"1.15p,{INK}")
    fig.plot(x=[-124.55, -127.15], y=[48.03, 46.75], pen=f"0.85p,{INK}")
    fig.text(x=-128.95, y=46.55, text="B003 / B004", justify="LT",
             font=f"8.2p,Helvetica-Bold,{INK}", fill="white@20", clearance="1.2p/1.2p")

    # Right-margin B0-B9 band labels (no_clip=True!)
    for b_idx in range(10):
        y_mid = 41.0 + b_idx
        if b_idx == 7:
            y_mid = 47.86
        elif b_idx == 8:
            y_mid = 49.14
        col_b = WARM if b_idx >= 8 else COOL
        fig.text(x=-121.05, y=y_mid, text=f"B{b_idx}", justify="LM", no_clip=True,
                 font=f"8.0p,Helvetica-Bold,{col_b}")

    # Scale bar cleanly inside bottom-left Pacific Ocean with clean inward margin
    with pygmt.config(FONT_ANNOT_PRIMARY="7.3p,Helvetica,#1C252C", FONT_LABEL="7.3p,Helvetica,#1C252C"):
        fig.basemap(map_scale="jBL+w200k+o0.30c/0.26c+f+lkm", box="+gwhite@15+p0.45p,#B8C4CE")

    # Compact bathymetry/elevation colorbar at bottom
    with pygmt.config(FONT_ANNOT_PRIMARY="7.5p,Helvetica,#4D5E6B", FONT_LABEL="8.0p,Helvetica,#4D5E6B",
                      MAP_TICK_LENGTH_PRIMARY="2p"):
        fig.colorbar(cmap=str(cas_cpt), position="JBC+w5.4c/0.20c+o0c/0.78c+h",
                     frame=["xa2000", "x+lElevation / Bathymetry (m)"])

    tmp_png = ASCII_TMP / "p2_map_pygmt.png"
    fig.savefig(tmp_png, dpi=600, transparent=True, crop=True)
    out_png = A2 / "p2_map_pygmt.png"
    shutil.copy2(tmp_png, out_png)
    print(f"Saved PyGMT Cascadia shaded-relief bathymetry/topography map -> {out_png}")


if __name__ == "__main__":
    pkf_cpt, cas_cpt = write_editorial_cpts()
    render_parkfield_pygmt(pkf_cpt)
    render_cascadia_pygmt(cas_cpt)
