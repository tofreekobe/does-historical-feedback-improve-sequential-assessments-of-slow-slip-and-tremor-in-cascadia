"""Render 3D DEM-draped geological block cutaways for Figure 1 using Matplotlib and xarray."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, LinearSegmentedColormap
from matplotlib.patches import Polygon, Rectangle
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[2]
PPT_DIR = Path(__file__).resolve().parent / "output"
P1_ASSETS = PPT_DIR / "assets_p1"
P2_ASSETS = PPT_DIR / "assets_p2"
P1_ASSETS.mkdir(parents=True, exist_ok=True)
P2_ASSETS.mkdir(parents=True, exist_ok=True)

STUDIES = Path(__file__).resolve().parents[2]
OLD = STUDIES / "实测重构02"

DEM_PKF = Path.home() / ".gmt" / "server" / "earth" / "earth_relief" / "earth_relief_01s_g" / "N35W121.earth_relief_01s_g.nc"
DEM_CAS = Path.home() / ".gmt" / "server" / "earth" / "earth_relief" / "earth_relief_01m_g" / "N30W150.earth_relief_01m_g.nc"

# Editorial 2-hue palette + muted geological neutrals
BLUE = "#1F5B78"
BLUE_DK = "#123C52"
BLUE_MID = "#4F89A6"
BLUE_LT = "#D6E8F2"
RUST = "#C04A2B"
RUST_DK = "#8C2F18"
RUST_MID = "#D8775A"
RUST_LT = "#F6DFD7"
INK = "#1C252C"
SLATE = "#4A5A66"
MUTE = "#7A8994"

HALO = [pe.withStroke(linewidth=2.4, foreground="#FFFFFF", alpha=0.88)]
HALO_SOFT = [pe.withStroke(linewidth=2.0, foreground="#FFFFFF", alpha=0.72)]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "text.color": INK,
    "axes.unicode_minus": True,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
})


def _hex_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=float) / 255.0


def _blend(base: np.ndarray, overlay: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = np.clip(alpha, 0.0, 1.0)[..., None]
    return base * (1.0 - a) + overlay * a


# =============================================================================
# 1. PARKFIELD REAL-DEM 3D FAULT-ZONE CUTAWAY (p1_block_3d.png)
# =============================================================================
def render_parkfield_3d_cutaway():
    sites = pd.read_csv(OLD / "P1/station_geometry.csv").set_index("station")
    origin = sites.loc["XMD1"]
    strike = np.deg2rad(320.0)
    coslat = np.cos(np.deg2rad(origin.lat))

    def latlon_to_sn(lat, lon):
        ex = (lon - origin.lon) * 111.320 * coslat
        ny = (lat - origin.lat) * 110.960
        s = ex * np.sin(strike) + ny * np.cos(strike)
        n = ex * np.cos(strike) - ny * np.sin(strike)
        return s, n

    def sn_to_latlon(s, n):
        ex = s * np.sin(strike) + n * np.cos(strike)
        ny = s * np.cos(strike) - n * np.sin(strike)
        lon = origin.lon + ex / (111.320 * coslat)
        lat = origin.lat + ny / 110.960
        return lat, lon

    st_sn = {name: latlon_to_sn(row.lat, row.lon) for name, row in sites.iterrows()}

    # True geographic swath spanning XMM1 (+2.25 km), XMD1 (0 km), B073 (-0.46 km, +1.18 km NE), XVA1 (-3.11 km)
    s_nw, s_se = 2.95, -4.05
    n_min, n_max = 0.0, 2.25

    def sn_to_uv(s, n):
        u = (s_nw - s) / (s_nw - s_se)
        v = (n - n_min) / (n_max - n_min)
        return u, v

    ds = xr.open_dataset(DEM_PKF)
    sub = ds["z"].sel(lat=slice(35.89, 35.99), lon=slice(-120.54, -120.42))
    lats, lons, z_raw = sub.lat.values, sub.lon.values, sub.values.astype(float)
    ds.close()
    interp_dem = RegularGridInterpolator((lats, lons), z_raw, bounds_error=False, fill_value=np.nanmean(z_raw))

    nu, nv = 240, 120
    u_vec = np.linspace(0.0, 1.0, nu)
    v_vec = np.linspace(0.0, 1.0, nv)
    U, V = np.meshgrid(u_vec, v_vec)
    S_grid = s_nw - U * (s_nw - s_se)
    N_grid = n_min + V * (n_max - n_min)
    LAT_g, LON_g = sn_to_latlon(S_grid, N_grid)
    Z_elev_m = gaussian_filter(interp_dem(np.stack([LAT_g, LON_g], axis=-1)), sigma=1.1)

    z0_m = float(np.percentile(Z_elev_m, 15))
    Z_surf = -((Z_elev_m - z0_m) / 1000.0) * 0.68

    # Elevated viewing angle (+1.45*v upward, +1.30*v rightward) lifts B073 cleanly onto the NE hillside
    # well above the fault trace & blind-gap ribbon -> ZERO overlap with fault patches!
    def proj(u, v, z):
        u, v, z = np.asarray(u, dtype=float), np.asarray(v, dtype=float), np.asarray(z, dtype=float)
        x = 1.20 + 6.95 * u + 1.35 * v
        y = 3.12 - 0.85 * u + 1.48 * v - 1.46 * z
        return x, y

    fig = plt.figure(figsize=(6.95, 3.50), dpi=600)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0.005, 0.015, 0.99, 0.97])
    ax.set_facecolor("none")
    ax.set_xlim(-0.05, 11.15)
    ax.set_ylim(-0.34, 5.75)
    ax.axis("off")

    # 0. Soft ambient drop shadow beneath the 3D crustal block
    for k, (dy_sh, alp_sh) in enumerate([(0.16, 0.045), (0.10, 0.065), (0.055, 0.085)]):
        p0, p1, p2, p3 = proj(0.0, 0.0, 1.50), proj(1.0, 0.0, 1.50), proj(1.0, 1.0, 1.50), proj(0.0, 1.0, 1.50)
        sh_pts = [
            (p0[0] + 0.04, p0[1] - dy_sh),
            (p1[0] + 0.06, p1[1] - dy_sh),
            (p2[0] + 0.13, p2[1] - dy_sh * 0.65),
            (p3[0] + 0.07, p3[1] - dy_sh * 0.65),
        ]
        ax.add_patch(Polygon(sh_pts, closed=True, fc=INK, ec="none", alpha=alp_sh, zorder=0.5 + 0.05 * k))

    # 1. REAL SRTMGL1 TOPOGRAPHIC SURFACE WITH DIRECTIONAL NW HILLSHADE
    pkf_cmap = LinearSegmentedColormap.from_list(
        "pkf_earth",
        [(0.00, "#E7DFCE"), (0.28, "#DFD5BE"), (0.58, "#CFC5AB"), (0.82, "#BEB69A"), (1.00, "#ACA58D")],
    )
    ls = LightSource(azdeg=312, altdeg=36)
    dx_m = (s_nw - s_se) * 1000.0 / (nu - 1)
    dy_m = (n_max - n_min) * 1000.0 / (nv - 1)
    rgb_topo = ls.shade(Z_elev_m, cmap=pkf_cmap, vert_exag=2.4, dx=dx_m, dy=dy_m, blend_mode="soft", fraction=0.92)[:, :, :3]
    rgb_topo = np.clip(rgb_topo * (1.0 - 0.05 * V[..., None] - 0.04 * np.exp(-V[..., None] / 0.05)), 0.0, 1.0)

    Xt, Yt = proj(U, V, Z_surf)
    ax.pcolormesh(Xt, Yt, rgb_topo, shading="gouraud", antialiased=True, rasterized=True, zorder=2.0)
    ax.contour(Xt, Yt, Z_elev_m, levels=np.arange(500, 1050, 50), colors="#8D8572", linewidths=0.28, alpha=0.45, zorder=2.3)

    # True station (u, v) coordinates
    u_xmm, _ = sn_to_uv(*st_sn["XMM1"])
    u_xmd, _ = sn_to_uv(*st_sn["XMD1"])
    u_xva, _ = sn_to_uv(*st_sn["XVA1"])
    u_b73, v_b73 = sn_to_uv(*st_sn["B073"])

    # Subtle secondary fault strand & translucent Terracotta blind-gap corridor along real XMD1-XVA1 gap
    u_sec = np.linspace(u_xmd + 0.05, 0.94, 50)
    v_sec = 0.13 + 0.016 * np.sin(8.0 * u_sec)
    z_sec = np.array([Z_surf[int(vi * (nv - 1)), int(ui * (nu - 1))] for ui, vi in zip(u_sec, v_sec)])
    ax.plot(*proj(u_sec, v_sec, z_sec), color="#5C5346", ls=(0, (3.2, 2.2)), lw=0.72, alpha=0.82, zorder=3.2)

    ug = np.linspace(u_xmd + 0.04, u_xva - 0.04, 50)
    z_gf = np.interp(ug, u_vec, Z_surf[0, :])
    z_gb = np.interp(ug, u_vec, Z_surf[int(0.18 * (nv - 1)), :])
    g_pts = list(zip(*proj(ug, np.zeros_like(ug), z_gf))) + list(zip(*proj(ug[::-1], np.full_like(ug, 0.18), z_gb[::-1])))
    ax.add_patch(Polygon(g_pts, closed=True, fc=RUST, ec="none", alpha=0.15, zorder=2.8))
    ax.plot(*proj(ug, np.full_like(ug, 0.18), z_gb), color=RUST, ls=(0, (2.5, 2.0)), lw=0.65, alpha=0.72, zorder=3.0)

    # 2. PIXEL-BAKED CONTINUOUS GEOLOGICAL FRONT FAULT CUTAWAY FACE (v = 0)
    rng = np.random.default_rng(42)
    nz_w = 240
    z_frac = np.linspace(0.0, 1.0, nz_w)
    Uf, Ff = np.meshgrid(u_vec, z_frac)
    z_top_front = Z_surf[0, :][None, :]
    z_bot_front = 1.50
    Zf = z_top_front + Ff * (z_bot_front - z_top_front)

    h_alluv = 0.14 + 0.022 * np.sin(5.2 * Uf + 0.6)
    h_base = 0.70 + 0.028 * np.cos(4.4 * Uf - 0.3)

    c_alluv_top, c_alluv_bot = _hex_rgb("#DCD2BF"), _hex_rgb("#CDC3AE")
    c_sed_top, c_sed_bot = _hex_rgb("#E1E6EA"), _hex_rgb("#C9D3DC")
    c_bas_top, c_bas_bot = _hex_rgb("#B9C6D1"), _hex_rgb("#93A4B3")

    t_alluv = np.clip((Zf - z_top_front) / np.maximum(h_alluv - z_top_front, 0.05), 0.0, 1.0)
    t_sed = np.clip((Zf - h_alluv) / np.maximum(h_base - h_alluv, 0.1), 0.0, 1.0)
    t_bas = np.clip((Zf - h_base) / np.maximum(z_bot_front - h_base, 0.1), 0.0, 1.0)

    rgb_alluv = c_alluv_top * (1 - t_alluv[..., None]) + c_alluv_bot * t_alluv[..., None]
    rgb_sed = c_sed_top * (1 - t_sed[..., None]) + c_sed_bot * t_sed[..., None]
    rgb_bas = c_bas_top * (1 - t_bas[..., None]) + c_bas_bot * t_bas[..., None]

    w_sed = 1.0 / (1.0 + np.exp(-(Zf - h_alluv) / 0.012))
    w_bas = 1.0 / (1.0 + np.exp(-(Zf - h_base) / 0.014))
    rgb_wall = rgb_alluv * (1 - w_sed[..., None]) + rgb_sed * w_sed[..., None]
    rgb_wall = rgb_wall * (1 - w_bas[..., None]) + rgb_bas * w_bas[..., None]

    sed_bands = 0.022 * np.sin(2.0 * np.pi * (Zf * 9.5 + 0.18 * Uf + 0.06 * np.sin(6.0 * Uf)))
    sed_mask = w_sed * (1.0 - w_bas)
    grain_fine = gaussian_filter(rng.normal(0.0, 1.0, size=Uf.shape), sigma=(0.9, 1.4))
    foliation = gaussian_filter(rng.normal(0.0, 1.0, size=Uf.shape), sigma=(0.6, 4.5))
    texture = sed_bands * sed_mask + 0.012 * grain_fine + 0.016 * foliation * w_bas
    ao_top = 1.0 - 0.08 * np.exp(-np.maximum(Zf - z_top_front, 0.0) / 0.06)
    ao_corner = 1.0 - 0.05 * (Uf ** 3)
    rgb_wall = np.clip((rgb_wall + texture[..., None]) * ao_top[..., None] * ao_corner[..., None], 0.0, 1.0)

    # PHYSICAL SMOOTH CONTOURED DISLOCATION SLIP PATCHES (strictly non-overlapping & clipped inside fault face!)
    def slip_field(u_c, z_c, ru, rz, p_exp=2.8):
        r = ((Uf - u_c) / ru) ** 2 + ((Zf - z_c) / rz) ** 2
        return np.exp(-0.5 * (r ** (p_exp / 2.0)))

    # Smooth boundary gates so contours stay strictly below surface trace (and clean across 0.7 km contact)
    below_surf = 1.0 / (1.0 + np.exp(-(Zf - (z_top_front + 0.03)) / 0.015))
    above_base = 1.0 / (1.0 + np.exp((Zf - (h_base - 0.01)) / 0.022))
    below_base = 1.0 / (1.0 + np.exp(-(Zf - (h_base + 0.02)) / 0.022))

    # Patch 1: Buried (0.70-1.40 km)
    u_p1 = 0.20
    s1 = gaussian_filter(slip_field(u_p1, 1.07, 0.092, 0.21, p_exp=2.6) * below_base, sigma=1.2)
    # Patch 2: Surface-reaching directly at XMD1 (0-0.66 km)
    u_p2 = u_xmd
    s2 = gaussian_filter(slip_field(u_p2, 0.30, 0.068, 0.22, p_exp=2.6) * below_surf * above_base, sigma=1.2)
    # Patch 3: Surface-reaching centered inside the real XMD1-XVA1 blind gap (0-0.66 km)
    u_p3 = 0.5 * (u_xmd + u_xva) + 0.015
    s3 = gaussian_filter(slip_field(u_p3, 0.30, 0.068, 0.22, p_exp=2.6) * below_surf * above_base, sigma=1.2)

    c_blue_core, c_blue_edge = _hex_rgb(BLUE), _hex_rgb(BLUE_MID)
    c_rust_core, c_rust_edge = _hex_rgb(RUST), _hex_rgb(RUST_MID)

    rgb_wall = _blend(rgb_wall, c_blue_edge * (1 - s1[..., None]) + c_blue_core * s1[..., None], 0.88 * np.clip(s1 * 1.15, 0, 1))
    rgb_wall = _blend(rgb_wall, c_rust_edge * (1 - s2[..., None]) + c_rust_core * s2[..., None], 0.88 * np.clip(s2 * 1.15, 0, 1))
    rgb_wall = _blend(rgb_wall, _hex_rgb("#E58A6D"), 0.36 * np.clip(s3 * 1.15, 0, 1))

    Xf, Yf = proj(Uf, np.zeros_like(Uf), Zf)
    ax.pcolormesh(Xf, Yf, rgb_wall, shading="gouraud", antialiased=True, rasterized=True, zorder=4.0)

    # Front fault wall clip polygon so NO contour line can ever stray above the fault trace!
    front_poly_pts = list(zip(*proj(u_vec, np.zeros_like(u_vec), Z_surf[0, :]))) + \
                     list(zip(*proj(u_vec[::-1], np.zeros_like(u_vec), np.full_like(u_vec, 1.50))))
    clip_patch = Polygon(front_poly_pts, closed=True, transform=ax.transData)

    for cs in [
        ax.contour(Xf, Yf, s1, levels=[0.30, 0.60, 0.85], colors=["#0E3042", "#CBE2EE", "#FFFFFF"],
                   linewidths=[0.72, 0.52, 0.42], alpha=0.88, zorder=4.5),
        ax.contour(Xf, Yf, s2, levels=[0.30, 0.60, 0.85], colors=[RUST_DK, "#F8D5C8", "#FFFFFF"],
                   linewidths=[0.72, 0.52, 0.42], alpha=0.88, zorder=4.5),
        ax.contour(Xf, Yf, s3, levels=[0.30, 0.62], colors=[RUST, RUST_DK],
                   linewidths=[1.00, 0.68], linestyles=["dashed", "dashed"], alpha=0.92, zorder=4.5),
    ]:
        cs.set_clip_path(clip_patch)

    # Hairline stratigraphic contact (0.7 km)
    ax.plot(*proj(u_vec, np.zeros_like(u_vec), h_base[0, :]), color="#556673", ls=(0, (3.5, 2.5)), lw=0.60, alpha=0.85, zorder=4.6)

    # 3. PIXEL-BAKED SHADED RIGHT SIDE CUTAWAY FACE (u = 1)
    Vr, Fr = np.meshgrid(v_vec, z_frac)
    z_top_right = Z_surf[:, -1][None, :]
    Zr = z_top_right + Fr * (z_bot_front - z_top_right)
    h_alluv_r = 0.14 + 0.022 * np.sin(5.2 + 0.6)
    h_base_r = 0.70 + 0.028 * np.cos(4.4 - 0.3)

    tr_a = np.clip((Zr - z_top_right) / np.maximum(h_alluv_r - z_top_right, 0.05), 0.0, 1.0)
    tr_s = np.clip((Zr - h_alluv_r) / np.maximum(h_base_r - h_alluv_r, 0.1), 0.0, 1.0)
    tr_b = np.clip((Zr - h_base_r) / np.maximum(z_bot_front - h_base_r, 0.1), 0.0, 1.0)
    r_a = c_alluv_top * (1 - tr_a[..., None]) + c_alluv_bot * tr_a[..., None]
    r_s = c_sed_top * (1 - tr_s[..., None]) + c_sed_bot * tr_s[..., None]
    r_b = c_bas_top * (1 - tr_b[..., None]) + c_bas_bot * tr_b[..., None]
    wr_s = 1.0 / (1.0 + np.exp(-(Zr - h_alluv_r) / 0.012))
    wr_b = 1.0 / (1.0 + np.exp(-(Zr - h_base_r) / 0.014))
    rgb_right = (r_a * (1 - wr_s[..., None]) + r_s * wr_s[..., None]) * (1 - wr_b[..., None]) + r_b * wr_b[..., None]
    grain_r = gaussian_filter(rng.normal(0.0, 1.0, size=Vr.shape), sigma=(0.9, 1.4))
    rgb_right = np.clip((rgb_right + 0.010 * grain_r[..., None]) * 0.87 * (1.0 - 0.06 * np.exp(-np.maximum(Zr - z_top_right, 0.0) / 0.06)[..., None]), 0.0, 1.0)

    Xr, Yr = proj(np.ones_like(Vr), Vr, Zr)
    ax.pcolormesh(Xr, Yr, rgb_right, shading="gouraud", antialiased=True, rasterized=True, zorder=4.0)
    ax.plot(*proj(np.ones_like(v_vec), v_vec, np.full_like(v_vec, h_base_r)), color="#4B5B67", ls=(0, (3.5, 2.5)), lw=0.55, alpha=0.80, zorder=4.6)

    # Delicate 0.50 pt structural edges
    for pts_edge in [
        list(zip(*proj(np.zeros(2), np.zeros(2), [Z_surf[0, 0], 1.50]))),
        list(zip(*proj(np.ones(2), np.zeros(2), [Z_surf[0, -1], 1.50]))),
        list(zip(*proj(np.ones(2), np.ones(2), [Z_surf[-1, -1], 1.50]))),
        list(zip(*proj([0.0, 1.0], [0.0, 0.0], [1.50, 1.50]))),
        list(zip(*proj([1.0, 1.0], [0.0, 1.0], [1.50, 1.50]))),
        list(zip(*proj(u_vec, np.ones_like(u_vec), Z_surf[-1, :]))),
        list(zip(*proj(np.zeros_like(v_vec), v_vec, Z_surf[:, 0]))),
        list(zip(*proj(np.ones_like(v_vec), v_vec, Z_surf[:, -1]))),
    ]:
        ax.plot([p[0] for p in pts_edge], [p[1] for p in pts_edge], color="#4D5B66", lw=0.50, alpha=0.85, zorder=5.2)

    # Mapped San Andreas Fault surface trace
    ax.plot(*proj(u_vec, np.zeros_like(u_vec), Z_surf[0, :]), color=INK, lw=1.35, zorder=6.0)

    # 4. SLEEK REALISTIC 241 m BOREHOLE STRAINMETER (B073) ON NE HILLSIDE + SUBTLE ELASTIC SENSITIVITY LOBE
    z_b73_surf = float(Z_surf[int(v_b73 * (nv - 1)), int(u_b73 * (nu - 1))])
    bx, by_top = proj(u_b73, v_b73, z_b73_surf)
    _, by_bot = proj(u_b73, v_b73, z_b73_surf + 0.30)  # true 241 m vertical borehole staying cleanly on NE hillside!

    # Subtle translucent elastic strain sensitivity plume around downhole Gladwin canister (zero overlap with Patch 3!)
    gx_l = np.linspace(bx - 0.88, bx + 0.62, 100)
    gy_l = np.linspace(by_bot - 0.52, by_bot + 0.48, 100)
    GX, GY = np.meshgrid(gx_l, gy_l)
    lobe = np.exp(-0.5 * (((GX - (bx - 0.10)) / 0.34) ** 2 + ((GY - (by_bot - 0.05)) / 0.22) ** 2))
    rgba_lobe = np.zeros((*lobe.shape, 4))
    rgba_lobe[..., :3] = _hex_rgb(BLUE)
    rgba_lobe[..., 3] = 0.22 * (lobe ** 1.35)
    ax.imshow(rgba_lobe, extent=[gx_l[0], gx_l[-1], gy_l[0], gy_l[-1]], origin="lower", interpolation="bilinear", zorder=6.2)
    ax.contour(GX, GY, lobe, levels=[0.30, 0.58, 0.82], colors=[BLUE], linewidths=[0.50, 0.65, 0.80],
               linestyles=["dotted", "solid", "solid"], alpha=0.72, zorder=6.4)

    ax.plot([bx, bx], [by_bot, by_top], color="#FFFFFF", lw=2.2, alpha=0.78, zorder=7.8)
    ax.plot([bx, bx], [by_bot, by_top], color=BLUE_DK, lw=1.10, zorder=8.0)
    ax.plot(bx, by_top + 0.05, marker="^", ms=6.0, mfc="#FFFFFF", mec=BLUE, mew=1.35, zorder=8.8)
    ax.add_patch(Rectangle((bx - 0.048, by_bot - 0.12), 0.096, 0.17, fc=BLUE, ec=BLUE_DK, lw=0.60, zorder=8.5))
    ax.text(bx + 0.16, by_top + 0.07, "B073", ha="left", va="center", fontsize=8.0, fontweight="bold",
            color=BLUE_DK, path_effects=HALO, zorder=9.2)

    # 5. MINIMALIST OBLIQUE 30 m INVAR-WIRE CREEPMETERS AT TRUE XMM1, XMD1, XVA1 POSITIONS
    def draw_real_creepmeter(u_c, label_txt, dx_lbl=0.0, dy_lbl=0.18, ha_lbl="center"):
        z_c0 = float(np.interp(u_c, u_vec, Z_surf[0, :]))
        z_c1 = float(np.interp(u_c + 0.025, u_vec, Z_surf[int(0.11 * (nv - 1)), :]))
        p_sw = proj(u_c - 0.022, -0.04, z_c0)
        p_ne = proj(u_c + 0.028, 0.11, z_c1)
        ax.plot([p_sw[0], p_ne[0]], [p_sw[1] + 0.02, p_ne[1] + 0.02], color="#FFFFFF", lw=2.2, alpha=0.80, zorder=8.3)
        ax.plot([p_sw[0], p_ne[0]], [p_sw[1] + 0.02, p_ne[1] + 0.02], color=RUST, lw=1.35, zorder=8.6)
        for px, py in (p_sw, p_ne):
            ax.plot(px, py + 0.02, marker="s", ms=3.0, mfc=INK, mec="#FFFFFF", mew=0.45, zorder=9.0)
        ax.text(p_ne[0] + dx_lbl, p_ne[1] + dy_lbl, label_txt, ha=ha_lbl, va="bottom",
                fontsize=7.7, fontweight="bold", color=INK, path_effects=HALO, zorder=9.3)
        return p_ne

    draw_real_creepmeter(u_xmm, "XMM1", dx_lbl=0.02, dy_lbl=0.16)
    cm_xmd = draw_real_creepmeter(u_xmd, "XMD1", dx_lbl=-0.10, dy_lbl=0.18)
    cm_xva = draw_real_creepmeter(u_xva, "XVA1*", dx_lbl=0.10, dy_lbl=0.04, ha_lbl="left")

    # 6. CLEAN SLIP-PATCH LABELS DIRECTLY OVER THE CONTOURED SLIP LOBES
    c1 = proj(u_p1, 0.0, 1.07)
    ax.text(c1[0], c1[1], "1  Buried\n(0.7 km)", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#FFFFFF", zorder=8.5)
    c2 = proj(u_p2, 0.0, 0.30)
    ax.text(c2[0], c2[1], "2  At line\n(0 km)", ha="center", va="center", fontsize=8.1, fontweight="bold", color="#FFFFFF", zorder=8.5)
    c3 = proj(u_p3, 0.0, 0.30)
    ax.text(c3[0], c3[1], "3  In gap /\noff-strand\n(0 km)", ha="center", va="center", fontsize=7.6, fontweight="bold",
            color=RUST_DK, path_effects=HALO_SOFT, zorder=8.5)

    # 7. EDITORIAL CALLOUTS, BLIND-GAP SPAN, MOTION ARROW, DEPTH SCALE & STRATIGRAPHY
    ax.text(0.42, 5.46, "Modality A: Borehole strain", ha="left", va="center", fontsize=9.3, fontweight="bold", color=BLUE, zorder=10)
    ax.text(0.42, 5.13, "(241 m Gladwin tensor; wide aperture)", ha="left", va="center", fontsize=8.0, color=SLATE, zorder=10)
    ax.annotate("", xy=(bx - 0.08, by_top + 0.14), xytext=(2.20, 4.98),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.95, shrinkA=0, shrinkB=2,
                                connectionstyle="arc3,rad=0.12"), zorder=10)

    ax.text(5.20, 5.46, "Modality B: Surface creep", ha="left", va="center", fontsize=9.3, fontweight="bold", color=RUST, zorder=10)
    ax.text(5.20, 5.13, "(30 m oblique invar wires across fault)", ha="left", va="center", fontsize=8.0, color=SLATE, zorder=10)
    ax.annotate("", xy=(cm_xmd[0] + 0.02, cm_xmd[1] + 0.40), xytext=(5.50, 4.98),
                arrowprops=dict(arrowstyle="-|>", color=RUST, lw=0.95, shrinkA=0, shrinkB=2,
                                connectionstyle="arc3,rad=-0.10"), zorder=10)
    ax.annotate("", xy=(cm_xva[0] - 0.03, cm_xva[1] + 0.14), xytext=(8.25, 4.98),
                arrowprops=dict(arrowstyle="-|>", color=RUST, lw=0.85, ls="--", shrinkA=0, shrinkB=2,
                                connectionstyle="arc3,rad=-0.16"), zorder=10)

    # Clean 2-3 km blind-gap span bracket directly along the shaded surface corridor (well BELOW B073!)
    gl = proj(u_xmd + 0.055, 0.12, float(np.interp(u_xmd + 0.055, u_vec, Z_surf[int(0.12 * (nv - 1)), :])))
    gr = proj(u_xva - 0.045, 0.12, float(np.interp(u_xva - 0.045, u_vec, Z_surf[int(0.12 * (nv - 1)), :])))
    ax.annotate("", xy=(gr[0], gr[1] + 0.02), xytext=(gl[0], gl[1] + 0.02),
                arrowprops=dict(arrowstyle="<->", color=RUST, lw=1.10), zorder=9.6)
    ax.text(0.5 * (gl[0] + gr[0]) + 0.56, 0.5 * (gl[1] + gr[1]) + 0.15, "2–3 km blind gap",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=RUST_DK,
            path_effects=HALO, zorder=9.8)

    # Right-lateral plate motion arrow on upper-right NE hills
    a_s = proj(0.69, 0.72, float(Z_surf[int(0.72 * (nv - 1)), int(0.69 * (nu - 1))]))
    a_e = proj(0.94, 0.72, float(Z_surf[int(0.72 * (nv - 1)), int(0.94 * (nu - 1))]))
    ax.annotate("", xy=a_e, xytext=a_s, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.20), zorder=9.5)
    ax.text(0.5 * (a_s[0] + a_e[0]) + 0.08, 0.5 * (a_s[1] + a_e[1]) + 0.18, "Right-lateral (SE)",
            ha="center", va="center", fontsize=7.8, fontweight="bold", color=INK, path_effects=HALO, zorder=9.8)

    # NW / SE tags & hairline depth scale
    nw_p = proj(0.0, 0.0, float(Z_surf[0, 0]))
    se_p = proj(1.0, 0.0, 1.50)
    ax.text(nw_p[0] - 0.14, nw_p[1] + 0.18, "NW", ha="right", va="bottom", fontsize=9.0, fontweight="bold", color=INK)
    ax.text(se_p[0] + 0.12, se_p[1] - 0.06, "SE", ha="left", va="top", fontsize=9.0, fontweight="bold", color=INK)

    dx_bar = nw_p[0] - 0.44
    z0_y, z7_y, z15_y = proj(0.0, 0.0, 0.0)[1], proj(0.0, 0.0, 0.70)[1], proj(0.0, 0.0, 1.50)[1]
    ax.plot([dx_bar, dx_bar], [z0_y, z15_y], color=SLATE, lw=0.85, zorder=8)
    for zy, lbl in [(z0_y, "0 km"), (z7_y, "0.7 km"), (z15_y, "1.5 km")]:
        ax.plot([dx_bar - 0.07, dx_bar + 0.07], [zy, zy], color=SLATE, lw=0.85, zorder=8)
        ax.text(dx_bar - 0.13, zy, lbl, ha="right", va="center", fontsize=8.0, color=SLATE, fontweight="bold")
    ax.text(dx_bar - 0.16, z0_y + 0.36, "Depth", ha="right", va="center", fontsize=8.1, color=INK, fontweight="bold")

    rx_lbl = proj(1.0, 1.0, 0.0)[0] + 0.16
    ax.text(rx_lbl, proj(1.0, 1.0, 0.42)[1], "Neogene\nsediments", ha="left", va="center", fontsize=7.9, color=SLATE)
    ax.text(rx_lbl, proj(1.0, 1.0, 1.12)[1], "Crystalline\nbasement", ha="left", va="center", fontsize=7.9, color=SLATE)

    out_path = P1_ASSETS / "p1_block_3d.png"
    fig.savefig(out_path, dpi=600, transparent=True)
    plt.close(fig)
    print(f"Rendered polished real-DEM 3D Parkfield cutaway -> {out_path}")


# =============================================================================
# 2. CASCADIA REAL-DEM/BATHYMETRY 3D SUBDUCTION CUTAWAY (p2_subduction_3d.png)
# =============================================================================
def render_cascadia_3d_cutaway():
    # Real SRTM15+ swath centered directly across Mt. Rainier (46.85 N) & Willapa/Puget margin (46.50-47.18 N)
    ds = xr.open_dataset(DEM_CAS)
    sub = ds["z"].sel(lat=slice(46.42, 47.24), lon=slice(-126.55, -121.05))
    lats, lons, z_raw = sub.lat.values, sub.lon.values, sub.values.astype(float)
    ds.close()
    interp_cas = RegularGridInterpolator((lats, lons), z_raw, bounds_error=False, fill_value=0.0)

    nu, nv = 260, 100
    u_vec = np.linspace(0.0, 1.0, nu)
    v_vec = np.linspace(0.0, 1.0, nv)
    U, V = np.meshgrid(u_vec, v_vec)
    LON_g = -126.55 + U * (-121.05 - (-126.55))
    LAT_g = 46.50 + V * (47.15 - 46.50)
    Z_elev_m = gaussian_filter(interp_cas(np.stack([LAT_g, LON_g], axis=-1)), sigma=0.75)

    # Tasteful Earth-journal vertical relief exaggeration: ocean (-2.8 km -> +6.5 km), land (+4.04 km Mt. Rainier -> -13.2 km!)
    Z_surf_km = np.where(Z_elev_m >= 0.0, -(Z_elev_m / 1000.0) * 3.15, -(Z_elev_m / 1000.0) * 2.25)
    Z_surf_km = np.clip(Z_surf_km, -13.5, 6.8)

    def proj(u, v, d_km):
        u, v, d_km = np.asarray(u, dtype=float), np.asarray(v, dtype=float), np.asarray(d_km, dtype=float)
        x = 0.25 + 8.65 * u + 1.45 * v
        y = 5.45 + 1.25 * v - (d_km / 60.0) * 5.20
        return x, y

    fig = plt.figure(figsize=(4.65, 3.68), dpi=600)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0.115, 0.025, 0.875, 0.955])
    ax.set_facecolor("none")
    ax.set_xlim(-0.25, 10.85)
    ax.set_ylim(-0.28, 8.75)
    ax.axis("off")

    # 0. Soft ambient drop shadow beneath lithospheric block
    for k, (dy_sh, alp_sh) in enumerate([(0.18, 0.04), (0.11, 0.06), (0.06, 0.08)]):
        p0, p1, p2, p3 = proj(0, 0, 60), proj(1, 0, 60), proj(1, 1, 60), proj(0, 1, 60)
        sh_pts = [(p0[0] + 0.06, p0[1] - dy_sh), (p1[0] + 0.08, p1[1] - dy_sh),
                  (p2[0] + 0.14, p2[1] - dy_sh * 0.6), (p3[0] + 0.08, p3[1] - dy_sh * 0.6)]
        ax.add_patch(Polygon(sh_pts, closed=True, fc=INK, ec="none", alpha=alp_sh, zorder=0.4 + 0.05 * k))

    # 1. REAL SRTM15+ BATHYMETRY & CONTINENTAL TOPOGRAPHY (NW directional hillshade)
    ls = LightSource(azdeg=315, altdeg=34)
    bathy_cmap = LinearSegmentedColormap.from_list("cas_bathy", [(0.0, "#507891"), (0.55, "#749CB4"), (0.90, "#9ABBD0"), (1.0, "#B4CFE0")])
    land_cmap = LinearSegmentedColormap.from_list(
        "cas_land",
        [(0.00, "#D9E0D4"), (0.26, "#C7CEBE"), (0.52, "#B7B3A3"), (0.74, "#A09D95"), (0.89, "#D5D9DC"), (1.00, "#F6F8FA")],
    )
    z_bathy_norm = np.clip((Z_elev_m + 3000.0) / 3000.0, 0.0, 1.0)
    z_land_norm = np.clip(Z_elev_m / 3500.0, 0.0, 1.0)
    illum = ls.hillshade(Z_elev_m, vert_exag=3.2, dx=1600.0, dy=1100.0)
    illum_mod = 0.68 + 0.44 * illum
    rgb_bathy = bathy_cmap(z_bathy_norm)[..., :3] * illum_mod[..., None]
    rgb_land = land_cmap(z_land_norm)[..., :3] * illum_mod[..., None]
    is_land = 1.0 / (1.0 + np.exp(-Z_elev_m / 45.0))
    rgb_surf = np.clip(rgb_bathy * (1.0 - is_land[..., None]) + rgb_land * is_land[..., None], 0.0, 1.0)
    rgb_surf = np.clip(rgb_surf * (1.0 - 0.04 * V[..., None]) + 0.04 * V[..., None] * np.array([0.93, 0.95, 0.97]), 0.0, 1.0)

    Xt, Yt = proj(U, V, Z_surf_km)
    ax.pcolormesh(Xt, Yt, rgb_surf, shading="gouraud", antialiased=True, rasterized=True, zorder=2.0)

    # Translucent glass-like Pacific Ocean water prism at z = 0 km
    ocean_rgba = np.zeros((nv, nu, 4))
    submerged = np.clip(-Z_elev_m / 120.0, 0.0, 1.0)
    ocean_rgba[..., 0] = 0.56 + 0.14 * (1.0 - submerged)
    ocean_rgba[..., 1] = 0.76 + 0.10 * (1.0 - submerged)
    ocean_rgba[..., 2] = 0.87 + 0.06 * (1.0 - submerged)
    ocean_rgba[..., 3] = 0.42 * submerged * (0.85 + 0.15 * (1.0 - V))
    Xo, Yo = proj(U, V, np.zeros_like(U))
    ax.pcolormesh(Xo, Yo, ocean_rgba, shading="gouraud", antialiased=True, rasterized=True, zorder=2.6)
    ax.contour(Xt, Yt, Z_elev_m, levels=[0.0], colors=["#3F647B"], linewidths=0.55, alpha=0.85, zorder=2.8)

    # 2. REALISTIC SLAB2-INSPIRED SUBDUCTION CUTAWAY (v = 0, 0-60 km)
    def slab_top_km(u):
        return 6.0 + 54.0 * (np.maximum(u - 0.18, 0.0) / 0.65) ** 1.48

    def moho_km(u):
        return 30.5 + 6.5 * np.clip((u - 0.42) / 0.58, 0.0, 1.0)

    nz_w = 280
    d_frac = np.linspace(0.0, 1.0, nz_w)
    Uf, Ff = np.meshgrid(u_vec, d_frac)
    d_top_front = Z_surf_km[0, :][None, :]
    Df = d_top_front + Ff * (60.0 - d_top_front)

    slab_t = slab_top_km(Uf)
    slab_c = slab_t + 6.8
    slab_m = slab_t + 20.5
    moho_d = moho_km(Uf)

    rng = np.random.default_rng(2026)
    grain = gaussian_filter(rng.normal(0.0, 1.0, size=Uf.shape), sigma=(0.9, 1.3))
    fine_grain = gaussian_filter(rng.normal(0.0, 1.0, size=Uf.shape), sigma=(0.6, 3.2))

    t_ast = np.clip(Df / 60.0, 0.0, 1.0)
    rgb_ast = _hex_rgb("#E5DFD7") * (1 - t_ast[..., None]) + _hex_rgb("#D4CCC2") * t_ast[..., None]
    t_cr = np.clip((Df - d_top_front) / np.maximum(moho_d - d_top_front, 8.0), 0.0, 1.0)
    rgb_crust = _hex_rgb("#EFECE6") * (1 - t_cr[..., None]) + _hex_rgb("#DDD9D0") * t_cr[..., None]
    rgb_wedge = _hex_rgb("#CDD4CF") * (1 - 0.35 * t_cr[..., None]) + _hex_rgb("#B5BFB9") * (0.35 * t_cr[..., None])
    t_sl = np.clip(Df / 60.0, 0.0, 1.0)
    rgb_slab_m = _hex_rgb("#AEBFCA") * (1 - 0.3 * t_sl[..., None]) + _hex_rgb("#93A7B5") * (0.3 * t_sl[..., None])
    rgb_slab_c = _hex_rgb("#5D7688") * (1 - 0.3 * t_sl[..., None]) + _hex_rgb("#425868") * (0.3 * t_sl[..., None])

    rgb_wall = rgb_ast.copy()
    m_crust = (1.0 / (1.0 + np.exp((Df - moho_d) / 0.55))) * (1.0 / (1.0 + np.exp((Df - slab_t) / 0.45)))
    rgb_wall = _blend(rgb_wall, rgb_crust, m_crust)

    backstop_u = 0.46 - 0.0022 * np.maximum(Df, 0.0)
    m_wedge = (
        (1.0 / (1.0 + np.exp(-(Uf - 0.18) / 0.012)))
        * (1.0 / (1.0 + np.exp((Uf - backstop_u) / 0.015)))
        * (1.0 / (1.0 + np.exp((Df - slab_t) / 0.40)))
    )
    rgb_wall = _blend(rgb_wall, rgb_wedge, m_wedge)

    # Subtle dehydration/magma ascent beneath real Cascade arc (u ~ 0.87)
    magma = np.exp(-0.5 * ((Uf - 0.86) / 0.045) ** 2) * np.exp(-0.5 * ((Df - 35.0) / 17.0) ** 2)
    magma *= (1.0 / (1.0 + np.exp((Df - slab_t) / 1.5)))
    rgb_wall = _blend(rgb_wall, _hex_rgb("#D99B87"), 0.22 * magma)

    m_sl_m = (1.0 / (1.0 + np.exp(-(Df - slab_c) / 0.45))) * (1.0 / (1.0 + np.exp((Df - slab_m) / 0.65)))
    m_sl_c = (1.0 / (1.0 + np.exp(-(Df - slab_t) / 0.35))) * (1.0 / (1.0 + np.exp((Df - slab_c) / 0.40)))
    rgb_wall = _blend(rgb_wall, rgb_slab_m, m_sl_m)
    rgb_wall = _blend(rgb_wall, rgb_slab_c, m_sl_c)

    ao_top = 1.0 - 0.07 * np.exp(-np.maximum(Df - d_top_front, 0.0) / 2.6)
    rgb_wall = np.clip((rgb_wall + (0.011 * grain + 0.008 * fine_grain)[..., None]) * ao_top[..., None], 0.0, 1.0)

    # Continuous Gaussian Deep ETS shear glow (25-45 km)
    dist_interface = Df - slab_t
    ets_depth_env = (1.0 / (1.0 + np.exp(-(Df - 24.5) / 1.8))) * (1.0 / (1.0 + np.exp((Df - 45.5) / 1.8)))
    ets_glow = np.exp(-0.5 * (dist_interface / 4.2) ** 2) * ets_depth_env
    ets_core = np.exp(-0.5 * (dist_interface / 1.55) ** 2) * ets_depth_env
    rgb_wall = _blend(rgb_wall, _hex_rgb(RUST_MID), 0.48 * ets_glow)
    rgb_wall = _blend(rgb_wall, _hex_rgb(RUST), 0.78 * ets_core)

    Xf, Yf = proj(Uf, np.zeros_like(Uf), Df)
    ax.pcolormesh(Xf, Yf, rgb_wall, shading="gouraud", antialiased=True, rasterized=True, zorder=4.0)

    # Translucent front glass ocean column
    d_sea_front = Z_surf_km[0, :]
    sub_f = d_sea_front > 0.0
    if np.any(sub_f):
        uf_oc, df_oc = u_vec[sub_f], d_sea_front[sub_f]
        oc_pts = list(zip(*proj(uf_oc, np.zeros_like(uf_oc), np.zeros_like(uf_oc)))) + \
                 list(zip(*proj(uf_oc[::-1], np.zeros_like(uf_oc), df_oc[::-1])))
        ax.add_patch(Polygon(oc_pts, closed=True, fc="#6CA0BE", ec="none", alpha=0.58, zorder=4.3))
        ax.plot(*proj(uf_oc, np.zeros_like(uf_oc), np.zeros_like(uf_oc)), color="#3A6E8C", lw=0.65, alpha=0.85, zorder=4.5)

    # Imbricate thrust splays in accretionary prism
    for u_th in (0.24, 0.30, 0.36):
        tu = np.linspace(0.0, 1.0, 24)
        ut = u_th + 0.065 * tu
        dt_start = float(slab_top_km(u_th))
        dt_end = float(np.interp(u_th + 0.065, u_vec, d_sea_front))
        dt = dt_start + (dt_end - dt_start) * (tu ** 0.72)
        ax.plot(*proj(ut, np.zeros_like(ut), dt), color="#677470", lw=0.48, alpha=0.78, zorder=4.6)

    # Hairline slab contacts & Moho
    u_sl_vis = u_vec[slab_top_km(u_vec) <= 60.0]
    ax.plot(*proj(u_sl_vis, np.zeros_like(u_sl_vis), slab_top_km(u_sl_vis)), color="#334756", lw=0.65, alpha=0.85, zorder=4.7)
    u_sc_vis = u_vec[slab_top_km(u_vec) + 6.8 <= 60.0]
    ax.plot(*proj(u_sc_vis, np.zeros_like(u_sc_vis), slab_top_km(u_sc_vis) + 6.8), color="#526878", lw=0.45, alpha=0.75, zorder=4.7)
    m_moho = moho_km(u_vec) < slab_top_km(u_vec)
    ax.plot(*proj(u_vec[m_moho], np.zeros_like(u_vec[m_moho]), moho_km(u_vec[m_moho])), color="#5A6975", ls=(0, (3.2, 2.2)), lw=0.72, alpha=0.88, zorder=4.9)

    # 3. LOCKED MEGATHRUST + REALISTIC MICRO-TREMOR HYPOCENTER CLOUD
    m_lock = (slab_top_km(u_vec) >= 7.0) & (slab_top_km(u_vec) <= 21.0)
    ax.plot(*proj(u_vec[m_lock], np.zeros_like(u_vec[m_lock]), slab_top_km(u_vec[m_lock])), color=INK, lw=2.6, solid_capstyle="butt", zorder=5.5)

    m_ets = (slab_top_km(u_vec) >= 25.0) & (slab_top_km(u_vec) <= 45.0)
    u_ets_seg = u_vec[m_ets]
    ax.plot(*proj(u_ets_seg, np.zeros_like(u_ets_seg), slab_top_km(u_ets_seg)), color=RUST_DK, lw=1.6, alpha=0.90, zorder=5.6)

    rng_tr = np.random.default_rng(77)
    n_tr = 56
    u_tr = rng_tr.uniform(float(u_ets_seg[0]) + 0.008, float(u_ets_seg[-1]) - 0.008, n_tr)
    d_tr = slab_top_km(u_tr) + rng_tr.normal(0.0, 1.55, n_tr)
    sz_tr = rng_tr.uniform(2.5, 11.5, n_tr)
    x_tr, y_tr = proj(u_tr, np.zeros(n_tr), d_tr)
    ax.scatter(x_tr, y_tr, s=sz_tr * 1.9, c=RUST, alpha=0.35, edgecolors="none", zorder=5.8)
    ax.scatter(x_tr, y_tr, s=sz_tr * 0.55, c="#FFF4EE", edgecolors=RUST_DK, linewidths=0.35, alpha=0.92, zorder=6.0)

    # Subtle upward elastic deformation rays reaching BOTH coastal GNSS and B003 borehole cleanly!
    u_ets_mid = float(np.mean(u_ets_seg))
    d_ets_mid = float(slab_top_km(u_ets_mid))
    p_ets_src = proj(u_ets_mid, 0.0, d_ets_mid - 1.5)
    # Ray 1 -> coastal GNSS tripod (u=0.51, v=0.22)
    p_g1 = proj(0.51, 0.22, float(Z_surf_km[int(0.22 * (nv - 1)), int(0.51 * (nu - 1))]))
    # Ray 2 -> B003 downhole sensor tip (u=0.615, v=0.0, depth+8.5)
    p_b3_tip = proj(0.615, 0.0, float(Z_surf_km[0, int(0.615 * (nu - 1))]) + 8.5)
    for p_dst, rad in [(p_g1, -0.11), (p_b3_tip, -0.09)]:
        ax.annotate(
            "", xy=p_dst, xytext=p_ets_src,
            arrowprops=dict(arrowstyle="-|>", color=RUST, lw=0.72, ls=(0, (3.0, 2.2)),
                            alpha=0.68, shrinkA=4, shrinkB=4, connectionstyle=f"arc3,rad={rad}"),
            zorder=5.9,
        )

    # 4. PIXEL-BAKED SHADED RIGHT SIDE CUTAWAY FACE (u = 1)
    Vr, Fr = np.meshgrid(v_vec, d_frac)
    d_top_r = Z_surf_km[:, -1][None, :]
    Dr = d_top_r + Fr * (60.0 - d_top_r)
    moho_r = float(moho_km(1.0))
    tr_cr = np.clip((Dr - d_top_r) / np.maximum(moho_r - d_top_r, 8.0), 0.0, 1.0)
    tr_as = np.clip(Dr / 60.0, 0.0, 1.0)
    r_cr = _hex_rgb("#EFECE6") * (1 - tr_cr[..., None]) + _hex_rgb("#DDD9D0") * tr_cr[..., None]
    r_as = _hex_rgb("#E5DFD7") * (1 - tr_as[..., None]) + _hex_rgb("#D4CCC2") * tr_as[..., None]
    mr_cr = 1.0 / (1.0 + np.exp((Dr - moho_r) / 0.55))
    rgb_right = _blend(r_as, r_cr, mr_cr)
    grain_r = gaussian_filter(rng.normal(0.0, 1.0, size=Vr.shape), sigma=(0.9, 1.3))
    rgb_right = np.clip((rgb_right + 0.010 * grain_r[..., None]) * 0.87, 0.0, 1.0)

    Xr, Yr = proj(np.ones_like(Vr), Vr, Dr)
    ax.pcolormesh(Xr, Yr, rgb_right, shading="gouraud", antialiased=True, rasterized=True, zorder=4.0)
    ax.plot(*proj(np.ones_like(v_vec), v_vec, np.full_like(v_vec, moho_r)), color="#52606B", ls=(0, (3.2, 2.2)), lw=0.62, alpha=0.80, zorder=4.6)

    # Delicate 0.50 pt structural edges
    for pts_e in [
        list(zip(*proj([0.0, 0.0], [0.0, 0.0], [0.0, 60.0]))),
        list(zip(*proj([1.0, 1.0], [0.0, 0.0], [float(Z_surf_km[0, -1]), 60.0]))),
        list(zip(*proj([1.0, 1.0], [1.0, 1.0], [float(Z_surf_km[-1, -1]), 60.0]))),
        list(zip(*proj([0.0, 1.0], [0.0, 0.0], [60.0, 60.0]))),
        list(zip(*proj([1.0, 1.0], [0.0, 1.0], [60.0, 60.0]))),
        list(zip(*proj(u_vec, np.ones_like(u_vec), np.minimum(Z_surf_km[-1, :], 0.0)))),
        list(zip(*proj(np.zeros_like(v_vec), v_vec, np.zeros_like(v_vec)))),
        list(zip(*proj(np.ones_like(v_vec), v_vec, Z_surf_km[:, -1]))),
    ]:
        ax.plot([p[0] for p in pts_e], [p[1] for p in pts_e], color="#4C5B66", lw=0.50, alpha=0.85, zorder=6.2)

    # 5. MINIMALIST TECHNICAL SURFACE INSTRUMENTS (COASTAL GNSS + B003 BOREHOLE)
    for u_g, v_g in [(0.51, 0.22), (0.60, 0.62)]:
        d_g = float(Z_surf_km[int(v_g * (nv - 1)), int(u_g * (nu - 1))])
        gx, gy = proj(u_g, v_g, d_g)
        ax.plot([gx - 0.10, gx, gx + 0.10], [gy, gy + 0.23, gy], color=INK, lw=0.85, zorder=7.8)
        ax.plot(gx, gy + 0.27, marker="o", ms=4.7, mfc=BLUE, mec="#FFFFFF", mew=0.55, zorder=8.2)

    u_b3 = 0.615
    d_b3 = float(Z_surf_km[0, int(u_b3 * (nu - 1))])
    bx3, by3 = proj(u_b3, 0.0, d_b3)
    _, by3_bot = proj(u_b3, 0.0, d_b3 + 8.5)
    ax.plot([bx3, bx3], [by3_bot, by3], color="#FFFFFF", lw=1.9, alpha=0.72, zorder=7.6)
    ax.plot([bx3, bx3], [by3_bot, by3], color=INK, lw=0.95, zorder=7.9)
    ax.plot(bx3, by3 + 0.06, marker="D", ms=5.0, mfc="#FFFFFF", mec=INK, mew=1.1, zorder=8.4)
    ax.text(bx3 + 0.16, by3 + 0.05, "B003", ha="left", va="center", fontsize=7.7, fontweight="bold",
            color=INK, path_effects=HALO, zorder=8.8)

    # 6. CLEAN EDITORIAL LABELS, DEPTH AXIS & WELL-SEPARATED ARROWS!
    ax.plot([-0.08, -0.08], [proj(0, 0, 0)[1], proj(0, 0, 60)[1]], color=SLATE, lw=0.85)
    for dk in (0, 20, 40, 60):
        yk = proj(0, 0, dk)[1]
        ax.plot([-0.19, -0.08], [yk, yk], color=SLATE, lw=0.85)
        ax.text(-0.26, yk, str(dk), ha="right", va="center", fontsize=7.8, color=SLATE, fontweight="bold")
    ax.text(-0.74, proj(0, 0, 30)[1], "Depth (km)", ha="center", va="center", rotation=90,
            fontsize=8.2, fontweight="bold", color=INK)

    # Slab motion vector cleanly INSIDE the lower slab mantle (completely separated from Locked Megathrust arrow!)
    p_va = proj(0.32, 0.0, float(slab_top_km(0.32)) + 12.5)
    p_vb = proj(0.47, 0.0, float(slab_top_km(0.47)) + 12.5)
    ax.annotate("", xy=p_vb, xytext=p_va, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.25), zorder=8.2)
    ax.text(0.50, proj(0, 0, 45.5)[1], "Juan de Fuca Slab\n(~40 mm/yr)", ha="left", va="center",
            fontsize=8.0, fontweight="bold", color=INK, zorder=8.8)

    # Pacific Ocean label
    p_oc = proj(0.12, 0.56, 0.0)
    ax.text(p_oc[0], p_oc[1], "Pacific\nOcean", ha="center", va="center", fontsize=7.9, fontweight="bold", color=BLUE_DK, zorder=8.5)

    # Sky callouts with crisp pointers
    ax.text(2.25, 8.22, "Accretionary\nprism", ha="center", va="center", fontsize=7.9, color=INK, zorder=9)
    p_ac = proj(0.32, 0.14, float(Z_surf_km[int(0.14 * (nv - 1)), int(0.32 * (nu - 1))]))
    ax.annotate("", xy=(p_ac[0], p_ac[1] + 0.06), xytext=(2.45, 7.68),
                arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=0.80), zorder=9)

    ax.text(5.80, 8.22, "GNSS + B003\nstrainmeter", ha="center", va="center", fontsize=8.0, fontweight="bold", color=BLUE, zorder=9)
    p_gn = proj(0.60, 0.62, float(Z_surf_km[int(0.62 * (nv - 1)), int(0.60 * (nu - 1))]))
    ax.annotate("", xy=(p_gn[0], p_gn[1] + 0.34), xytext=(5.90, 7.68),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.82), zorder=9)

    # Locate real Mt. Rainier summit peak for Cascade arc pointer
    j_pk, i_pk = np.unravel_index(np.argmax(Z_elev_m), Z_elev_m.shape)
    p_pk = proj(u_vec[i_pk], v_vec[j_pk], Z_surf_km[j_pk, i_pk])
    ax.text(9.05, 8.22, "Cascade\nvolcanic arc", ha="center", va="center", fontsize=7.9, color=INK, zorder=9)
    ax.annotate("", xy=(p_pk[0] + 0.02, p_pk[1] + 0.08), xytext=(8.85, 7.68),
                arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=0.80), zorder=9)

    # Locked megathrust callout (cleanly higher up -> ZERO meeting with slab velocity vector!)
    ax.text(1.48, proj(0, 0, 19.0)[1], "Locked\nmegathrust", ha="center", va="center", fontsize=7.9, fontweight="bold", color=INK, zorder=9)
    p_lk_pt = proj(0.33, 0.0, float(slab_top_km(0.33)) + 0.2)
    ax.annotate("", xy=p_lk_pt, xytext=(2.25, proj(0, 0, 17.5)[1]),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.85), zorder=9)

    ax.text(7.05, proj(0, 0, 19.5)[1], "North American\nforearc crust", ha="center", va="center", fontsize=7.6, color=SLATE, zorder=9)
    ax.text(8.75, proj(0, 0, 38.0)[1], "Moho", ha="right", va="top", fontsize=7.4, color=SLATE, fontweight="bold", zorder=9)

    # Compact Deep ETS Zone callout sitting 100% INSIDE the front cutaway wall (x <= 8.75 -> zero edge crossing!)
    ax.text(7.68, proj(0, 0, 49.0)[1], "Deep ETS Zone\n(25–45 km)\nSlow slip & tremor", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=RUST_DK,
            bbox=dict(boxstyle="square,pad=0.14", fc="#FFFFFF", ec=RUST_MID, lw=0.55, alpha=0.92), zorder=9.5)
    p_et_pt = proj(u_ets_mid + 0.05, 0.0, float(slab_top_km(u_ets_mid + 0.05)) + 1.2)
    ax.annotate("", xy=p_et_pt, xytext=(6.62, proj(0, 0, 45.8)[1]),
                arrowprops=dict(arrowstyle="-|>", color=RUST_DK, lw=0.85), zorder=9.4)

    out_path = P2_ASSETS / "p2_subduction_3d.png"
    fig.savefig(out_path, dpi=600, transparent=True)
    plt.close(fig)
    print(f"Rendered polished real-DEM 3D Cascadia subduction cutaway -> {out_path}")


if __name__ == "__main__":
    render_parkfield_3d_cutaway()
    render_cascadia_3d_cutaway()
    print("3D DEM cutaway panels rendered.")
