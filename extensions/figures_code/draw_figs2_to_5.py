"""Generate Figures 2-5 for the Cascadia slow-slip and tremor study."""
from __future__ import annotations

import gzip
import re
import tarfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath

OUT = Path(__file__).resolve().parent / "output"
STUDIES = Path(__file__).resolve().parents[2]
ARCH = STUDIES / "互补与取证03"
P = ARCH / "P2"
OLD = STUDIES / "实测重构02" / "P2"
RAW = ARCH / "独立形变"
D07 = STUDIES / "双稿大修07" / "P2"
DIAG_DIR = Path(__file__).resolve().parents[1] / "diagnostics"
DIAG_DIR = Path(__file__).resolve().parents[1] / "diagnostics"

W = 170.0 / 25.4  # Exact 1:1 embedding width (170 mm) — ZERO shrink!

BLUE = "#1F5B78"
BLUE_MID = "#4F89A6"
BLUE_LT = "#D6E8F2"
BLUE_BG = "#EAF3F8"
RUST = "#C04A2B"
RUST_MID = "#DC7B5F"
RUST_LT = "#F6DFD7"
RUST_BG = "#FAEEE9"
INK = "#1C252C"
SLATE = "#4D5E6B"
MUTE = "#7A8994"
GRID = "#E6ECEF"
RULE = "#B8C4CC"
BAND = "#F5F8FA"

TARGETS = ["phase_matched", "anchor", "open"]
NAMES = ["Matched phase", "Lagged speed", "Spatial term"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.labelsize": 8.2,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.3,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": SLATE,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.linewidth": 0.72,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.unicode_minus": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "lines.solid_capstyle": "round",
    "hatch.linewidth": 0.55,
})


def badge(fig, x, y, letter, title):
    fig.text(
        x, y, f" {letter} ", ha="left", va="center", fontsize=8.4, fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.16,rounding_size=0.18", facecolor=INK, edgecolor="none"),
    )
    fig.text(x + 0.030, y, title, ha="left", va="center", fontsize=8.5, fontweight="bold", color=INK)


def save_fig(fig, num):
    for ext in ("png", "pdf", "eps"):
        kw = {"dpi": 600} if ext == "png" else {}
        fig.savefig(OUT / f"Fig{num}.{ext}", facecolor="white", **kw)
    plt.close(fig)
    print(f"Saved P2 Fig{num}.{{png,pdf,eps}}")


def dual(name, suffix=""):
    return pd.concat([pd.read_csv(p / (name + suffix + ".csv")) for p in [P, P / "phase"]], ignore_index=True)


def all_adjudications():
    old = dual("adjudications").query("2023 <= year <= 2025").assign(release="2023-25")
    new = dual("adjudications", "_2026").query("year == 2026").assign(release="2026")
    return pd.concat([old, new], ignore_index=True)


def draw_sankey_ribbon(ax, x0, y0_lo, y0_hi, x1, y1_lo, y1_hi, color):
    dx = (x1 - x0) * 0.48
    verts = [
        (x0, y0_lo), (x0 + dx, y0_lo), (x1 - dx, y1_lo), (x1, y1_lo),
        (x1, y1_hi), (x1 - dx, y1_hi), (x0 + dx, y0_hi), (x0, y0_hi), (x0, y0_lo),
    ]
    codes = [
        MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", zorder=1))


def draw_fig2():
    """Fig. 2: (a) Spatiotemporal evaluability matrix (2023-2026) + stacked target proportions,
    (b) LIVE seasonal GNSS velocity distribution (180-day vs causally deseasonalized) proving why Epoch II collapses,
    (c) Compact two-window tremor contrast scatter (D1 vs D2) with integrated +-0.05 zoom inset.
    """
    y = all_adjudications()
    y["status"] = np.select([y.valid.eq(0), y.label.eq(1), y.label.eq(-1)], [3, 0, 1], default=2)
    q = y[y.expr.eq("phase_matched")].copy()
    epochs = sorted(q.epoch.unique())

    # LIVE seasonal GNSS velocity series (2023-2025) comparing original 180-day vs causal harmonic deseasonalized!
    obs = pd.read_pickle(OLD / "data/features_UNR.pkl")
    obs["date"] = pd.to_datetime(obs["date"])
    obs["doy"] = obs["date"].dt.dayofyear
    obs["year"] = obs["date"].dt.year
    # Fit causal annual + semiannual harmonic strictly on 2010-2022 interior (B0-B7)
    tr_o = obs[(obs["year"] <= 2022) & (obs["band"] < 8)].dropna(subset=["v"])
    harm = {}
    for b in range(10):
        sub_b = obs[(obs["year"] <= 2022) & (obs["band"] == b)].dropna(subset=["v"])
        if len(sub_b) < 200:
            sub_b = tr_o
        ang = 2.0 * np.pi * sub_b["doy"].to_numpy() / 365.25
        X = np.column_stack([np.ones_like(ang), np.cos(ang), np.sin(ang), np.cos(2 * ang), np.sin(2 * ang)])
        beta, _, _, _ = np.linalg.lstsq(X, sub_b["v"].to_numpy(), rcond=None)
        harm[b] = beta
    t_o = obs[(obs["year"] >= 2023) & (obs["year"] <= 2025)].dropna(subset=["v"]).copy()
    ang_t = 2.0 * np.pi * t_o["doy"].to_numpy() / 365.25
    X_t = np.column_stack([np.ones_like(ang_t), np.cos(ang_t), np.sin(ang_t), np.cos(2 * ang_t), np.sin(2 * ang_t)])
    pred_seas = np.array([X_t[i] @ harm[int(b)] for i, b in enumerate(t_o["band"])])
    t_o["v_deseas"] = t_o["v"] - pred_seas

    def season_of_doy(d):
        if 51 <= d <= 99:
            return "Epoch I\n(Feb–Apr)"
        if 165 <= d <= 213:
            return "Epoch II\n(Jun–Aug)"
        if 279 <= d <= 327:
            return "Epoch III\n(Oct–Nov)"
        return None
    t_o["seas"] = t_o["doy"].map(season_of_doy)
    t_s = t_o.dropna(subset=["seas"]).copy()

    fig = plt.figure(figsize=(W, 150.0 / 25.4))

    # --- Panel (a): Top-Left — 10-band x 12-epoch matrix + Top-Right — Stacked proportions ---
    badge(fig, 0.02, 0.968, "a", "Matched-phase sample availability (2023–2026) & outcome shares")
    ax_m = fig.add_axes([0.075, 0.595, 0.555, 0.310])
    ax_m.set(xlim=(-0.5, 11.5), ylim=(-0.5, 9.5))
    axcodes = [("+", BLUE), ("−", RUST), ("•", INK), ("×", "#7D8B93")]
    for r in q.itertuples():
        j = epochs.index(r.epoch)
        i = r.band
        ax_m.add_patch(Rectangle((j - 0.48, i - 0.46), 0.96, 0.92,
                                 facecolor=[BLUE_LT, RUST_LT, "#EDF1F3", "white"][r.status],
                                 edgecolor="#C6CFD4", lw=0.4))
        txt, col = axcodes[r.status]
        ax_m.text(j, i, txt, color=col, ha="center", va="center",
                  fontsize=9.5 if r.status < 2 else (8.0 if r.status == 2 else 6.8),
                  fontweight="bold" if r.status < 2 else "normal")
    for xx in (2.5, 5.5, 8.5):
        ax_m.axvline(xx, color=SLATE, lw=0.85)
    ax_m.axhline(7.5, color=INK, ls="--", lw=0.85)
    ax_m.set(yticks=[0, 2, 4, 6, 8, 9], ylabel="Latitude band", xticks=range(12), xticklabels=["I", "II", "III"] * 4)
    ax_m.tick_params(length=0, labelsize=7.2)
    for sp in ax_m.spines.values():
        sp.set_visible(False)
    for j, yr in enumerate(range(2023, 2027)):
        ax_m.text(3 * j + 1, 9.85, str(yr), ha="center", clip_on=False, fontweight="bold", fontsize=7.8)
    for j, ep_id in enumerate(epochs):
        cnt = int(q[q.epoch.eq(ep_id)].valid.sum())
        ax_m.text(j, -1.65, str(cnt), ha="center", va="center", clip_on=False, fontsize=7.2,
                  color=RUST if (j % 3 == 1 and cnt == 0) else INK, fontweight="bold" if (j % 3 == 1 and cnt == 0) else "normal")
    ax_m.text(-0.6, -1.65, "Eval/10", ha="right", va="center", clip_on=False, fontsize=7.0, color=SLATE)
    fig.text(0.075, 0.515, "+ Positive   − Contrary   • Indeterminate   × Insufficient  |  Epoch II: 0/40 (causal detrending recovers 12/40)",
             fontsize=6.9, color=SLATE)

    # Compact stacked target proportions right beside the matrix!
    ax_st = fig.add_axes([0.745, 0.595, 0.230, 0.310])
    y_rows, y_lbls, bars = [], [], []
    cur = 0.0
    for e, nm in zip(TARGETS, ["Phase", "Speed", "Spatial"]):
        for is26, tag in [(False, "23–25"), (True, "26")]:
            f = y[(y.expr == e) & (y.year.eq(2026) == is26)]
            bars.append([int((f.status == k).sum()) for k in range(4)])
            y_lbls.append(f"{nm} '{tag}")
            y_rows.append(cur)
            cur += 1.0
        cur += 0.45
    ba = np.array(bars, float)
    pct = 100.0 * ba / ba.sum(axis=1, keepdims=True)
    left = np.zeros(len(y_rows))
    for k, (fc, ec, ht) in enumerate([(BLUE, BLUE, ""), (RUST, RUST, ""), ("#B9C7CE", SLATE, ""), ("#F4F6F7", "#AEB8BE", "///")]):
        ax_st.barh(y_rows, pct[:, k], left=left, height=0.72, color=fc, edgecolor=ec, lw=0.45, hatch=ht)
        for ri, (pv, cv, lf) in enumerate(zip(pct[:, k], ba[:, k], left)):
            if cv > 0 and pv >= 18:
                ax_st.text(lf + pv / 2, y_rows[ri], f"{int(cv)}", ha="center", va="center", fontsize=6.6,
                           color="white" if k < 2 else INK)
        left += pct[:, k]
    ax_st.set(xlim=(0, 100), ylim=(cur - 0.8, -0.6), xticks=[0, 50, 100], yticks=y_rows, yticklabels=y_lbls,
              xlabel="Tasks (%)")
    ax_st.tick_params(axis="y", length=0, labelsize=6.9)
    ax_st.spines["left"].set_visible(False)

    # --- Panel (b): Bottom-Left — LIVE Seasonal GNSS Velocity Distortion (180-day vs Deseasonalized) ---
    badge(fig, 0.02, 0.455, "b", "Seasonal velocity bias causing Epoch II collapse (2023–25)")
    ax_v = fig.add_axes([0.105, 0.085, 0.405, 0.315])
    ax_v.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_v.axhline(0, color=INK, ls="--", lw=0.95, zorder=2)
    ax_v.axhspan(-0.42, 0.0, fc="#FDF6F3", ec="none", zorder=0)
    ax_v.text(2.42, -0.35, "v ≤ 0 excluded\nfrom matching", ha="right", va="bottom", fontsize=6.8, color=RUST, fontweight="bold")

    seas_list = ["Epoch I\n(Feb–Apr)", "Epoch II\n(Jun–Aug)", "Epoch III\n(Oct–Nov)"]
    for si, sname in enumerate(seas_list):
        sub_s = t_s[t_s["seas"] == sname]
        for off, col_name, col, lbl in [
            (-0.18, "v", RUST, "Original 180-day median"),
            (+0.18, "v_deseas", BLUE, "Causal harmonic detrended"),
        ]:
            arr = sub_s[col_name].to_numpy()
            q10, q25, q50, q75, q90 = np.quantile(arr, [0.10, 0.25, 0.50, 0.75, 0.90])
            ax_v.vlines(si + off, q10, q90, color=col, lw=0.95, zorder=3)
            ax_v.add_patch(Rectangle((si + off - 0.11, q25), 0.22, q75 - q25,
                                     fc=RUST_LT if col == RUST else BLUE_LT, ec=col, lw=0.95, zorder=4))
            ax_v.hlines(q50, si + off - 0.11, si + off + 0.11, color=col, lw=1.8, zorder=5)
            # Fraction v > 0 annotation cleanly above each box
            fpos = 100.0 * (arr > 0).mean()
            ax_v.text(si + off, q90 + 0.025, f"{fpos:.0f}%", ha="center", va="bottom", fontsize=6.5,
                      fontweight="bold", color=col)
    ax_v.text(0.02, 0.96, "% days with v > 0 shown above whiskers", transform=ax_v.transAxes,
              fontsize=6.5, color=SLATE, va="top")
    ax_v.set(xlim=(-0.55, 2.55), ylim=(-0.38, 0.44), xticks=[0, 1, 2], xticklabels=seas_list,
             yticks=[-0.3, -0.15, 0.0, 0.15, 0.3], ylabel="Westward velocity (mm/day)")
    ax_v.legend(handles=[
        Patch(fc=RUST_LT, ec=RUST, lw=0.9, label="180-day baseline"),
        Patch(fc=BLUE_LT, ec=BLUE, lw=0.9, label="Causal harmonic"),
    ], frameon=False, loc="lower left", fontsize=6.8)

    # --- Panel (c): Bottom-Right — Compact Two-Window Tremor Scatter + Zoom Inset! ---
    badge(fig, 0.560, 0.455, "c", "Two-window tremor contrasts (38 matched tasks)")
    ax_sc = fig.add_axes([0.625, 0.085, 0.350, 0.315])
    ev_q = q[q["valid"].eq(1)].copy()
    ax_sc.add_patch(Rectangle((0.02, 0.02), 0.30, 0.30, fc=BLUE_BG, ec="none", zorder=0))
    ax_sc.add_patch(Rectangle((-0.32, -0.32), 0.30, 0.30, fc=RUST_BG, ec="none", zorder=0))
    for v_t in (-0.02, 0.02):
        ax_sc.axvline(v_t, color=MUTE, ls="--", lw=0.65, zorder=1)
        ax_sc.axhline(v_t, color=MUTE, ls="--", lw=0.65, zorder=1)
    for rel, mk, sz in [("2023-25", "o", 24), ("2026", "D", 22)]:
        sub_r = ev_q[ev_q["release"] == rel]
        in_m = sub_r["band"] < 8
        ax_sc.scatter(sub_r.loc[in_m, "block1"], sub_r.loc[in_m, "block2"], s=sz, marker=mk,
                      fc=BLUE if rel == "2023-25" else "white", ec=BLUE, lw=0.85, zorder=4)
        ax_sc.scatter(sub_r.loc[~in_m, "block1"], sub_r.loc[~in_m, "block2"], s=sz + 4, marker=mk,
                      fc=RUST if rel == "2023-25" else "white", ec=RUST, lw=0.9, zorder=4)
    ax_sc.set(xlim=(-0.28, 0.28), ylim=(-0.31, 0.30), xticks=[-0.2, 0, 0.2], yticks=[-0.2, 0, 0.2],
              xlabel=r"Window 1 tremor contrast ($D_1$)", ylabel=r"Window 2 contrast ($D_2$)")
    # Integrated crisp central +-0.05 zoom inset in bottom-right empty quadrant!
    ins = ax_sc.inset_axes([0.58, 0.06, 0.37, 0.37])
    ins.set_facecolor("white")
    ins.add_patch(Rectangle((0.02, 0.02), 0.04, 0.04, fc=BLUE_BG, ec="none"))
    ins.add_patch(Rectangle((-0.06, -0.06), 0.04, 0.04, fc=RUST_BG, ec="none"))
    for v_t in (-0.02, 0.02):
        ins.axvline(v_t, color=MUTE, ls="--", lw=0.55)
        ins.axhline(v_t, color=MUTE, ls="--", lw=0.55)
    sub_z = ev_q[(ev_q["block1"].abs() <= 0.05) & (ev_q["block2"].abs() <= 0.05)]
    ins.scatter(sub_z["block1"], sub_z["block2"], s=12,
                c=np.where(sub_z["band"] < 8, BLUE, RUST), ec="white", lw=0.3, zorder=4)
    ins.set(xlim=(-0.05, 0.05), ylim=(-0.05, 0.05), xticks=[-0.04, 0, 0.04], yticks=[-0.04, 0, 0.04])
    ins.yaxis.tick_right()
    ins.tick_params(labelsize=5.6, length=1.8, pad=1.2)
    for sp in ins.spines.values():
        sp.set_visible(True); sp.set_color(RULE); sp.set_lw(0.55)
    ins.text(0.06, 0.92, "±0.05 zoom", transform=ins.transAxes, ha="left", va="top",
             fontsize=5.8, color=SLATE, fontweight="bold")
    ax_sc.legend(handles=[
        Line2D([], [], marker="o", ls="none", mfc=BLUE, mec=BLUE, ms=4.2, label="2023–25 B0–B7"),
        Line2D([], [], marker="o", ls="none", mfc=RUST, mec=RUST, ms=4.2, label="2023–25 B8–B9"),
        Line2D([], [], marker="D", ls="none", mfc="white", mec=INK, ms=4.0, label="2026 (all indet.)"),
    ], frameon=False, loc="upper left", fontsize=6.3, handletextpad=0.2)

    save_fig(fig, 2)


def draw_fig3():
    """Fig. 3: ML-Top-Conference Training & Branching Plate:
    (a) Offline RL Training-History Learning Curve across the Jan 2017 PNSN catalogue boundary,
    (b) 2-hue Sankey state-conditioned query branching flow + counterfactual flip-rate bars,
    (c) Epoch-by-epoch counterfactual first-reading route audit (2023-2026).
    """
    hist = pd.read_csv(DIAG_DIR / "history_ablation_2017.csv")
    comp = pd.read_csv(DIAG_DIR / "training_composition.csv").set_index("window")
    h_bell = hist[(hist["release"] == "2023-25") & (hist["method"] == "bellman3")].set_index("window")
    h_fix = hist[(hist["release"] == "2023-25") & (hist["method"] == "fixed")].set_index("window")

    # Sankey data
    raw_tr = pd.read_csv(P / "phase/budgeted_traces.csv").query("method == 'bellman3' and group == 'primary' and budget == 3 and step < 3")
    tq = raw_tr.pivot(index="task", columns="step", values="action")
    n_seq = tq[tq[0] == "spatial"]
    sec_order = ["tremor", "local", "alternate"]
    sec_counts = {s: int((n_seq[1] == s).sum()) for s in sec_order}
    leaf_list = []
    for s in sec_order:
        sub = n_seq[n_seq[1] == s]
        for t_act, cnt in sub[2].value_counts().items():
            leaf_list.append((s, t_act, int(cnt)))

    # Counterfactual route swap audit
    cases = pd.read_csv(D07 / "paired_results/branch_cases.csv").query("scenario == 'train_query_three' and expr == 'phase_matched'").copy()

    fig = plt.figure(figsize=(W, 152.0 / 25.4))

    # --- Panel (a): Top Full-Width — ML Training-History Learning Curve across 2017 Boundary! ---
    badge(fig, 0.02, 0.968, "a", "Offline RL training-history learning curve & Jan 2017 PNSN catalogue shift (2023–25 test)")
    ax_l1 = fig.add_axes([0.095, 0.725, 0.425, 0.195])
    ax_l2 = fig.add_axes([0.605, 0.725, 0.315, 0.195])

    win_order = ["2010-2016", "2010-2018", "2010-2020", "2010-2022", "2017-2022", "2019-2022"]
    win_lbls = ["10–16\n(168)", "10–18\n(216)", "10–20\n(264)", "10–22\n(312)", "17–22*\n(144)", "19–22\n(96)"]
    xs = np.arange(len(win_order))

    # Left subpanel: Overall 3-class Brier loss (Bellman vs Fixed) + shaded post-2017 homogeneous zone
    ax_l1.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_l1.axvspan(3.5, 5.45, fc=BLUE_BG, zorder=0)
    ax_l1.axvline(3.5, color=BLUE, ls="--", lw=0.95, zorder=2)
    ax_l1.text(4.48, 0.0894, "Post-2017\nhomogeneous", ha="center", va="center", fontsize=6.6, fontweight="bold", color=BLUE)
    y_b3 = [h_bell.loc[w, "brier_all"] for w in win_order]
    y_f3 = [h_fix.loc[w, "brier_all"] for w in win_order]
    ax_l1.plot(xs[:4], y_f3[:4], color=MUTE, ls="--", marker="s", mfc="white", ms=4.2, lw=1.2, label="Fixed order", zorder=3)
    ax_l1.plot(xs[4:], y_f3[4:], color=MUTE, ls="--", marker="s", mfc="white", ms=4.2, lw=1.2, zorder=3)
    ax_l1.plot(xs[:4], y_b3[:4], color=BLUE, ls="-", marker="o", ms=4.6, lw=1.7, label="Learned Bellman RL", zorder=4)
    ax_l1.plot(xs[4:], y_b3[4:], color=BLUE, ls="-", marker="o", ms=4.6, lw=1.7, zorder=4)
    ax_l1.annotate("0.08737", xy=(4, y_b3[4]), xytext=(4.0, 0.0861), ha="center", fontsize=6.8, fontweight="bold", color=BLUE)
    ax_l1.set(xlim=(-0.4, 5.45), ylim=(0.0856, 0.0926), xticks=xs, xticklabels=win_lbls,
              yticks=[0.086, 0.088, 0.090, 0.092], ylabel="3-class Brier loss")
    ax_l1.legend(frameon=False, loc="lower left", fontsize=6.8)

    # Right subpanel: Binary Evaluability Brier Loss + Training Directional Rate bars!
    ax_l2.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_l2.axvspan(3.5, 5.45, fc=BLUE_BG, zorder=0)
    ax_l2.axvline(3.5, color=BLUE, ls="--", lw=0.95, zorder=2)
    y_ev_b = [h_bell.loc[w, "brier_evaluability"] for w in win_order]
    y_ev_f = [h_fix.loc[w, "brier_evaluability"] for w in win_order]
    ax_l2.plot(xs[:4], y_ev_f[:4], color=MUTE, ls="--", marker="s", mfc="white", ms=4.0, lw=1.15, zorder=3)
    ax_l2.plot(xs[4:], y_ev_f[4:], color=MUTE, ls="--", marker="s", mfc="white", ms=4.0, lw=1.15, zorder=3)
    ax_l2.plot(xs[:4], y_ev_b[:4], color=RUST, ls="-", marker="D", ms=4.4, lw=1.7, label="Evaluability loss (RL)", zorder=4)
    ax_l2.plot(xs[4:], y_ev_b[4:], color=RUST, ls="-", marker="D", ms=4.4, lw=1.7, zorder=4)
    ax_l2.annotate("Sharp drop\n0.1586", xy=(4, y_ev_b[4]), xytext=(2.6, 0.156), ha="center", va="center",
                   fontsize=6.9, fontweight="bold", color=RUST,
                   arrowprops=dict(arrowstyle="-|>", color=RUST, lw=0.8, shrinkB=3))
    # Subtle secondary bars showing directional base rate % inside training window
    ax_r = ax_l2.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_color(RULE)
    rates = [100.0 * comp.loc[w, "dir_rate_all"] for w in win_order]
    ax_r.bar(xs, rates, width=0.42, fc="#E7EDF0", ec="none", zorder=0)
    ax_r.set(ylim=(0, 7.5), yticks=[0, 2, 4], ylabel="Train dir. (%)")
    ax_r.tick_params(labelsize=6.8, colors=SLATE)
    ax_r.yaxis.label.set_color(SLATE)
    ax_l2.set_zorder(ax_r.get_zorder() + 1)
    ax_l2.patch.set_visible(False)
    ax_l2.set(xlim=(-0.4, 5.45), ylim=(0.142, 0.242), xticks=xs, xticklabels=win_lbls,
              yticks=[0.15, 0.18, 0.21, 0.24], ylabel="Evaluability Brier")

    # --- Panel (b): Mid — 2-Hue Sankey Branching Flow + Counterfactual Action Flip Bars ---
    badge(fig, 0.02, 0.625, "b", "Query paths (n = 27) & sensitivity to first reading")
    ax_sk = fig.add_axes([0.045, 0.355, 0.635, 0.235])
    ax_sk.set(xlim=(0.0, 10.6), ylim=(-0.5, 34.0))
    ax_sk.axis("off")
    for xp, hdr in [(1.4, "Step 1"), (5.0, "Step 2"), (8.2, "Step 3")]:
        ax_sk.text(xp, 33.0, hdr, ha="center", va="center", fontsize=7.5, fontweight="bold", color=SLATE)
    ax_sk.add_patch(Rectangle((1.25, 3.0), 0.30, 27.0, fc=BLUE, ec="none", zorder=3))
    ax_sk.text(1.08, 16.5, "Neighbour\nGNSS (27)", ha="right", va="center", fontsize=7.4, fontweight="bold", color=INK)
    sec_cols = {"tremor": BLUE, "local": SLATE, "alternate": RUST}
    sec_ribs = {"tremor": BLUE_LT, "local": "#D3DCE0", "alternate": RUST_LT}
    sec_lbls = {"tremor": "Tremor", "local": "Local GNSS", "alternate": "Alt. GNSS"}
    leaf_lbls = {"tremor": "Tremor", "local": "Local GNSS", "alternate": "Alt. GNSS", "report": "Exhausted"}
    y_mid_top, y_left_top, y_right_top = 30.5, 30.0, 31.0
    for s in sec_order:
        cnt = sec_counts[s]
        y2_hi, y2_lo = y_mid_top, y_mid_top - cnt
        y1_hi, y1_lo = y_left_top, y_left_top - cnt
        ax_sk.add_patch(Rectangle((4.85, y2_lo), 0.30, cnt, fc=sec_cols[s], ec="none", zorder=3))
        draw_sankey_ribbon(ax_sk, 1.55, y1_lo, y1_hi, 4.85, y2_lo, y2_hi, sec_ribs[s])
        ax_sk.text(4.70, 0.5 * (y2_lo + y2_hi), f"{sec_lbls[s]} ({cnt})", ha="right", va="center", fontsize=7.2,
                   color=INK, bbox=dict(fc="white", ec="none", pad=0.25))
        y2_sh = y2_hi
        for t_act, lc in [(ta, c) for ss, ta, c in leaf_list if ss == s]:
            y3_hi, y3_lo = y_right_top, y_right_top - lc
            y2_sl = y2_sh - lc
            ax_sk.add_patch(Rectangle((8.05, y3_lo), 0.30, lc, fc=sec_cols[s], ec="none", zorder=3))
            draw_sankey_ribbon(ax_sk, 5.15, y2_sl, y2_sh, 8.05, y3_lo, y3_hi, sec_ribs[s])
            ax_sk.text(8.50, 0.5 * (y3_lo + y3_hi), f"{leaf_lbls[t_act]} ({lc})", ha="left", va="center", fontsize=7.0, color=INK)
            y2_sh = y2_sl
            y_right_top = y3_lo - 1.15
        y_left_top = y1_lo
        y_mid_top = y2_lo - 1.8
        y_right_top -= 0.4

    # Compact counterfactual action-flip sidebar right beside Sankey
    ax_cf = fig.add_axes([0.765, 0.380, 0.210, 0.195])
    ax_cf.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    flips_23 = [30 / 90 * 100, 26 / 90 * 100, 22 / 90 * 100]
    flips_26 = [5 / 30 * 100, 6 / 29 * 100, 2 / 30 * 100]
    yf = np.arange(3)
    ax_cf.barh(yf - 0.17, flips_23, height=0.30, fc=BLUE, label="2023–25")
    ax_cf.barh(yf + 0.17, flips_26, height=0.30, fc=RUST_LT, ec=RUST, lw=0.8, label="2026")
    for i, (v1, v2) in enumerate(zip(flips_23, flips_26)):
        ax_cf.text(v1 + 1.2, i - 0.17, f"{v1:.0f}%", va="center", fontsize=6.5, color=BLUE, fontweight="bold")
        ax_cf.text(v2 + 1.2, i + 0.17, f"{v2:.0f}%", va="center", fontsize=6.5, color=RUST)
    ax_cf.set(xlim=(0, 44), ylim=(2.55, -0.55), xticks=[0, 20, 40], yticks=yf,
              yticklabels=["Phase", "Speed", "Spatial"], xlabel="Step-2 flip (%)")
    ax_cf.tick_params(axis="y", length=0, labelsize=7.1)
    ax_cf.spines["left"].set_visible(False)
    ax_cf.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.03), ncol=2,
                 fontsize=6.5, handlelength=1.1, columnspacing=0.8)

    # --- Panel (c): Bottom Full-Width — Counterfactual First-Reading Substitution Audit (2023-2026) ---
    badge(fig, 0.02, 0.302, "c", "Effect of swapping the first reading across 2023–2026 (3 shared sources, budget 2)")
    ax_au = fig.add_axes([0.095, 0.055, 0.875, 0.155])
    CATS = [
        ("Same request", "#DCE2E6", "#6D7B82", ""),
        ("Changed; tied", "#FFFFFF", "#687780", "...."),
        ("Changed; lower loss", BLUE, BLUE, ""),
        ("Changed; higher loss", RUST, "#8E341D", "//"),
        ("1 source avail.", "white", "#8B9599", "\\\\"),
    ]
    recs = []
    for _, grp in cases.groupby("epoch", sort=True):
        recs.append([
            sum(grp.eligible & (grp.changed == 0)),
            sum((grp.changed == 1) & (grp.route_delta.abs() <= 1e-12)),
            sum(grp.route_delta > 1e-12),
            sum(grp.route_delta < -1e-12),
            sum(~grp.eligible),
        ])
    cnts = np.array(recs)
    xx = np.arange(12)
    bot = np.zeros(12)
    for (_, fc, ec, ht), vals in zip(CATS, cnts.T):
        ax_au.bar(xx, vals, bottom=bot, width=0.68, fc=fc, ec=ec, lw=0.45, hatch=ht, zorder=2)
        bot += vals
    ax_au.set(xlim=(-0.65, 11.65), ylim=(0, 10.4), yticks=[0, 5, 10], ylabel="Tasks / epoch",
              xticks=xx, xticklabels=["I", "II", "III"] * 4)
    for j, yr in enumerate([2023, 2024, 2025, 2026]):
        ax_au.text(3 * j + 1, 10.35, str(yr), ha="center", va="bottom", fontweight="bold", fontsize=7.5)
        if j:
            ax_au.axvline(j * 3 - 0.5, ls=":", color=SLATE, lw=0.65)
    ax_au.grid(axis="y", color=GRID, lw=0.45, zorder=0)
    fig.legend(handles=[Patch(fc=f, ec=e, hatch=h, label=l, lw=0.55) for l, f, e, h in CATS],
               frameon=False, loc="upper center", bbox_to_anchor=(0.53, 0.280), ncol=5,
               fontsize=6.6, handlelength=1.1, columnspacing=0.9, handletextpad=0.3)

    save_fig(fig, 3)


def draw_fig4():
    """Fig. 4: LANDMARK 4-Panel Causal Reward-Gaming & Ablation Plate (REPLACES sparse old Figs. 4, 6, 9!):
    (a) Causal Flip of Evaluability Gain (Original 180-day vs Causally Deseasonalized),
    (b) Reward-Decoupled Conditional-Direction RL Retraining vs Fixed & Base Rate,
    (c) k-Nearest-Neighbour Smoothing Bandwidth Sweep (k in {10, 18, 30}),
    (d) 2026 Denominator Rank-Reversal & Equal-Budget Summary.
    """
    deseas_df = pd.read_csv(DIAG_DIR / "deseas_df_deseason_and_decoupled_rl.csv")
    knn_df = pd.read_csv(DIAG_DIR / "knn_df_knn_sensitivity.csv")
    q26 = pd.read_csv(P / "quality_baselines.csv").query("release == '2026' and target == 'phase_matched' and zone == 'all' and budget == 2")
    q26_p = q26.pivot(index="method", columns="support", values="mse_brier")

    fig = plt.figure(figsize=(W, 146.0 / 25.4))

    # --- Panel (a): Top-Left — Causal Evaluability Flip (Reward Gaming Proof!) ---
    badge(fig, 0.02, 0.968, "a", "Sample-availability gain before vs. after detrending")
    ax_a = fig.add_axes([0.195, 0.585, 0.285, 0.330])
    ax_a.axvline(0, color=INK, ls="--", lw=0.9, zorder=1)
    ax_a.axvspan(0, 0.115, fc="#F0F6FA", ec="none", zorder=0)
    ax_a.axvspan(-0.175, 0, fc="#FDF5F2", ec="none", zorder=0)

    specs_a = [
        ("original_180d", "composite", "2023-25", "180-d baseline\n(2023–25)", BLUE, "o", True),
        ("original_180d", "composite", "2026", "180-d baseline\n(2026, 3 ep.)", BLUE, "s", False),
        ("causal_harmonic_deseason", "composite", "2023-25", "Deseasonalized\n(2023–25)", RUST, "o", True),
        ("causal_harmonic_deseason", "composite", "2026", "Deseasonalized\n(2026, 3 ep.)", RUST, "s", False),
    ]
    for i, (arch, obj, rel, _, col, mk, fl) in enumerate(specs_a):
        row = deseas_df[(deseas_df["archive"] == arch) & (deseas_df["objective"] == obj) & (deseas_df["release"] == rel)].iloc[0]
        dv = float(row["delta_eval"])
        if rel == "2023-25":
            ax_a.hlines(i, row["eval_ci_lo"], row["eval_ci_hi"], color=col, lw=1.4, zorder=3)
            ax_a.plot([row["eval_ci_lo"], row["eval_ci_hi"]], [i, i], "|", color=col, ms=5.5, mew=1.0)
        else:
            ep_v = [float(x) for x in str(row["eval_2026_ep"]).strip("[]").split(",")]
            ax_a.hlines(i, min(ep_v), max(ep_v), color=col, lw=0.95, zorder=2)
            ax_a.scatter(ep_v, [i] * len(ep_v), s=14, fc="white", ec=col, lw=0.75, zorder=3)
        ax_a.plot(dv, i, mk, mfc=col if fl else "white", mec=col, mew=1.15, ms=5.4, zorder=5)
        ax_a.text(dv + (0.008 if dv >= 0 else -0.008), i - 0.30, f"{dv:+.3f}".replace("-", "−"),
                  ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=col)
    ax_a.axhline(1.5, color=RULE, ls=":", lw=0.8)
    ax_a.text(0.058, 3.35, "Favours RL\n(seasonal gate)", ha="center", va="center", fontsize=6.5, color=BLUE, fontweight="bold")
    ax_a.text(-0.088, 0.35, "Gain vanishes\n& reverses", ha="center", va="center", fontsize=6.5, color=RUST, fontweight="bold")
    ax_a.set(xlim=(-0.175, 0.115), ylim=(3.6, -0.6), xticks=[-0.15, -0.10, -0.05, 0.0, 0.05, 0.10],
             xticklabels=["−0.15", "−0.10", "−0.05", "0.00", "+0.05", "+0.10"],
             yticks=range(4), yticklabels=[s[3] for s in specs_a],
             xlabel="Fixed − learned evaluability Brier")
    ax_a.spines["left"].set_visible(False)
    ax_a.tick_params(axis="y", length=0, labelsize=7.0)

    # --- Panel (b): Top-Right — Reward-Decoupled Conditional-Direction RL Retraining ---
    badge(fig, 0.525, 0.968, "b", "Tremor-direction loss on matched tasks (2023–25)")
    ax_b = fig.add_axes([0.595, 0.585, 0.375, 0.330])
    ax_b.grid(axis="y", color=GRID, lw=0.5, zorder=0)

    r_o_c = deseas_df[(deseas_df["archive"] == "original_180d") & (deseas_df["objective"] == "composite") & (deseas_df["release"] == "2023-25")].iloc[0]
    r_o_d = deseas_df[(deseas_df["archive"] == "original_180d") & (deseas_df["objective"] == "decoupled_direction") & (deseas_df["release"] == "2023-25")].iloc[0]
    r_h_c = deseas_df[(deseas_df["archive"] == "causal_harmonic_deseason") & (deseas_df["objective"] == "composite") & (deseas_df["release"] == "2023-25")].iloc[0]
    r_h_d = deseas_df[(deseas_df["archive"] == "causal_harmonic_deseason") & (deseas_df["objective"] == "decoupled_direction") & (deseas_df["release"] == "2023-25")].iloc[0]

    xg = np.array([0.0, 1.0])
    bw = 0.19
    series_b = [
        ("Composite RL", [r_o_c.bellman_cond_dir, r_h_c.bellman_cond_dir], BLUE, ""),
        ("Decoupled-reward RL", [r_o_d.bellman_cond_dir, r_h_d.bellman_cond_dir], RUST, ""),
        ("Fixed order", [r_o_c.fixed_cond_dir, r_h_c.fixed_cond_dir], "#B9C7CE", ""),
        ("Training base rate", [r_o_c.train_cond_dir, r_h_c.train_cond_dir], INK, "///"),
    ]
    for k, (lbl, vals, fc, ht) in enumerate(series_b):
        pos = xg + (k - 1.5) * bw
        bars = ax_b.bar(pos, vals, width=bw * 0.88, fc=fc if ht == "" else "white",
                        ec=fc, lw=0.9, hatch=ht, label=lbl, zorder=3)
        for p_x, v_y in zip(pos, vals):
            ax_b.text(p_x, v_y + 0.008, f"{v_y:.3f}", ha="center", va="bottom", fontsize=6.1,
                      fontweight="bold" if k == 3 else "normal", color=INK)
    ax_b.set(xlim=(-0.52, 1.52), ylim=(0.0, 0.60), xticks=[0, 1],
             xticklabels=["Original 180-d\n(n = 30 eval.)", "Causal harmonic\n(n = 32 eval.)"],
             yticks=[0, 0.15, 0.30, 0.45], ylabel="Conditional direction Brier\n(lower is better)")
    ax_b.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.4, handlelength=1.2, columnspacing=0.8)

    # --- Panel (c): Bottom-Left — k-NN Bandwidth Sensitivity Sweep (ML Hyperparameter Curve!) ---
    badge(fig, 0.02, 0.455, "c", "Nearest-neighbour smoothing sweep (k = 10, 18, 30)")
    ax_c = fig.add_axes([0.105, 0.088, 0.385, 0.312])
    ax_c.grid(True, color=GRID, lw=0.5, zorder=0)
    ax_c.axhline(0, color=INK, ls="--", lw=0.9, zorder=1)

    s23 = knn_df[knn_df["release"] == "2023-25"].sort_values("k_nn")
    ks = s23["k_nn"].to_numpy()
    # Evaluability gain (Blue)
    ax_c.fill_between(ks, s23["eval_ci_lo"], s23["eval_ci_hi"], color=BLUE_BG, zorder=2)
    ax_c.plot(ks, s23["delta_eval"], color=BLUE, marker="o", ms=5.0, lw=1.7, label="Evaluability gain (Δ > 0)", zorder=4)
    # Conditional direction gain (Terracotta — CIs span 0 at every k!)
    ax_c.fill_between(ks, s23["cond_ci_lo"], s23["cond_ci_hi"], color=RUST_BG, zorder=2)
    ax_c.plot(ks, s23["delta_cond_dir"], color=RUST, marker="s", mfc="white", ms=5.0, mew=1.2, lw=1.7, ls="--",
              label="Cond. direction gain (all CIs span 0)", zorder=5)
    for k_v, de, dc in zip(ks, s23["delta_eval"], s23["delta_cond_dir"]):
        ax_c.text(k_v, de + 0.006, f"+{de:.3f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=BLUE)
    ax_c.set(xlim=(7.5, 32.5), ylim=(-0.028, 0.112), xticks=[10, 18, 30], yticks=[-0.02, 0.0, 0.04, 0.08],
             xlabel="Kernel neighbour count, k", ylabel="Fixed − learned Brier\n(2023–25, 95% CI)")
    ax_c.legend(frameon=False, loc="upper right", fontsize=6.6)

    # --- Panel (d): Bottom-Right — 2026 Denominator Rank Reversal ---
    badge(fig, 0.525, 0.455, "d", "2026 transfer: all 30 tasks vs. 8 matched tasks")
    ax_d = fig.add_axes([0.605, 0.088, 0.365, 0.312])
    ax_d.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    for method, lbl, col, mk, ls in [
        ("bellman3", "Learned Bellman RL", BLUE, "o", "-"),
        ("fixed", "Fixed order", RUST, "s", "--"),
        ("always_undetermined", "Always indeterminate", INK, "x", ":"),
    ]:
        vals = q26_p.loc[method, ["unconditional", "evaluable"]].to_numpy() * 1000.0
        ax_d.plot([0, 1], vals, color=col, ls=ls, lw=1.6, marker=mk,
                  mfc="white" if method == "fixed" else col, ms=5.2, label=lbl, zorder=4)
        for xi, v in enumerate(vals):
            dy = -11 if (method == "bellman3" and xi == 0) else 5
            ax_d.annotate(f"{v:.3f}" if v else "0.000", xy=(xi, v), xytext=(6 if xi else -6, dy),
                          textcoords="offset points", ha="left" if xi else "right", fontsize=7.0,
                          fontweight="bold" if method == "bellman3" else "normal", color=col)
    ax_d.annotate("Rank flips\non evaluable\nsubset", xy=(0.48, 1.62), xytext=(0.45, 2.30),
                  ha="center", fontsize=6.8, fontweight="bold", color=INK,
                  bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=RULE, lw=0.5),
                  arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.75))
    ax_d.set(xlim=(-0.38, 1.42), ylim=(-0.22, 2.85), xticks=[0, 1],
             xticklabels=["All 30 tasks\n(2026)", "Evaluable 8\n(Epoch I only)"],
             yticks=[0, 1, 2], ylabel=r"3-class Brier ($\times 10^{-3}$)")
    ax_d.legend(frameon=False, loc="center right", bbox_to_anchor=(0.99, 0.34), fontsize=6.5)

    save_fig(fig, 4)


def raw_strain_days(site):
    comp = {"B003": "2Ene", "B004": "Eee-Enn"}[site]
    path = RAW / "raw/strain" / f"{site}.2023.bsm.level2.tar"
    with tarfile.open(path) as archive:
        member, = [m for m in archive if m.name.endswith(".xml." + comp + ".txt.gz")]
        with gzip.GzipFile(fileobj=archive.extractfile(member)) as stream:
            raw = pd.read_csv(stream, sep=r"\s+", usecols=[1, 4, 5, 6, 7, 8, 9, 10, 11, 13])
    raw.columns = ["date", "strain", "offset", "sq", "tide", "trend", "baro", "pq", "level", "pressure"]
    raw.index = pd.DatetimeIndex(pd.to_datetime(raw.date, format="%Y-%m-%dT%H:%M:%S"))
    raw = raw.loc["2023-03-06":"2023-05-21"]
    numeric = raw[["strain", "offset", "tide", "trend", "baro", "pressure"]]
    ok = (np.isfinite(numeric).all(axis=1) & numeric.abs().ne(999999).all(axis=1) &
          raw.sq.eq("g") & raw.pq.eq("g") & raw.level.eq("2a") & raw.index.minute.isin([0, 30]) & (raw.index.second == 0))
    a = 1000.0 * (raw.strain + raw.offset - raw.tide - raw.trend - raw.baro)
    grp = a[ok].resample("D")
    return grp.median().where(grp.count() >= 36)


def draw_fig5():
    """Fig. 5: Multi-sensor April 2023 ETS episode vs early-May 10-band GNSS common-mode artifact
    (upgraded with LIVE all-band B0-B9 min-max / median envelope right inside Panel a!).
    """
    obs = pd.read_pickle(OLD / "data/features_UNR.pkl")
    obs["date"] = pd.to_datetime(obs["date"])
    x0, x1 = pd.Timestamp("2023-03-06"), pd.Timestamp("2023-05-21")
    win = obs[(obs["date"] >= x0) & (obs["date"] <= x1)].copy()
    daily = win[win["band"] == 7].set_index("date").sort_index()
    # All other 9 bands (B0-B6, B8-B9) envelope -> visually proves May pulse is margin-wide common-mode!
    others = win[win["band"] != 7].groupby("date")["v"].agg(["median", lambda s: s.quantile(0.1), lambda s: s.quantile(0.9)])
    others.columns = ["med", "q10", "q90"]

    exp = pd.read_csv(RAW / "results/rapid_weeks.csv", parse_dates=["week_start"]).set_index("week_start").loc[x0:x1]
    event = pd.read_csv(ARCH / "公开专家判断/Cascadia/events.csv").query("id == 'E2'").iloc[0]
    beg, end = pd.Timestamp(event["first"]), pd.Timestamp(event["last"]) + pd.Timedelta(days=1)

    fig, axes = plt.subplots(4, 1, figsize=(W, 140.0 / 25.4), sharex=True,
                             gridspec_kw={"height_ratios": [1.30, 0.85, 1.0, 1.0]})
    fig.subplots_adjust(left=0.135, right=0.975, top=0.925, bottom=0.130, hspace=0.45)
    fig.text(0.555, 0.972, "PNSN April 2023 ETS episode (Band 7) vs. margin-wide GNSS common-mode pulse",
             ha="center", fontsize=8.6, fontweight="bold", color=INK)

    for ax in axes:
        ax.axvspan(beg, end, fc=BLUE_BG, ec="none", zorder=0)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", length=0)
    a, b, c, d = axes

    # Panel (a): Band 7 + All-Other-9-Bands envelope!
    a.fill_between(others.index, others["q10"], others["q90"], color=RUST_BG,
                   label="Other 9 bands (B0–B6, B8–B9; 10–90%)", zorder=1)
    a.plot(others.index, others["med"], color=RUST_MID, lw=1.05, ls="--", label="Other 9 bands median", zorder=2)
    a.plot(daily.index, daily["v"], lw=1.6, color=BLUE, label="Band 7 westward velocity", zorder=4)
    a.axhline(0, color=RULE, lw=0.6)
    may_dt = daily.loc["2023-05-01":"2023-05-12", "v"].idxmax()
    may_v = float(daily.loc[may_dt, "v"])
    a.annotate("Margin-wide pulse (+0.30–0.40 mm/day\nin ALL 10 bands; no tremor/strain)",
               xy=(may_dt, may_v + 0.02), xytext=(pd.Timestamp("2023-05-09"), 0.56),
               fontsize=6.7, color=RUST, fontweight="bold", ha="center", va="bottom",
               arrowprops=dict(arrowstyle="-|>", lw=0.8, color=RUST, shrinkB=2))
    a.set(ylabel="mm/day", ylim=(-0.32, 0.84))
    a.legend(frameon=False, loc="upper left", fontsize=6.5, handlelength=1.4)

    # Panel (b): Tremor occupancy
    b.bar(daily.index, daily["y"], width=0.86, color=SLATE, align="edge", lw=0, zorder=3)
    b.set(ylim=(0, 1.05), yticks=[0, 0.5, 1.0], ylabel="Tremor occ.")

    # Panels (c, d): B003 & B004 borehole strain
    largest = 0.0
    for ax, site, col, mk, ls in [(c, "B003", BLUE, "o", "-"), (d, "B004", RUST, "s", "--")]:
        days = raw_strain_days(site)
        ax.axhline(0, color=RULE, lw=0.65, ls=":")
        for t_s, _ in exp.iterrows():
            ix = pd.date_range(t_s, periods=7)
            wk = days.reindex(ix)
            early, late = wk.iloc[:3], wk.iloc[4:7]
            if early.count() < 2 or late.count() < 2:
                continue
            cent = wk - early.median()
            diff = late.median() - early.median()
            largest = max(largest, float(cent.abs().max()))
            ax.plot(ix, cent, color=MUTE, marker=".", ms=2.6, lw=0.65, zorder=2)
            ax.plot([ix[4], ix[6]], [diff, diff], color=col, lw=1.7, ls=ls, zorder=4)
            ax.plot(ix[5], diff, marker=mk, color=col, ms=4.0, mfc=col if site == "B003" else "white", zorder=5)
        ax.set_ylabel("Nanostrain")
    ext = max(10, 10 * np.ceil(largest / 10))
    c.set(ylim=(-ext, ext))
    d.set(ylim=(-ext, ext))

    for ax, ltr, ttl in zip(axes, "abcd", [
        "Westward GNSS velocity anomaly (Band 7 vs. all other 9 bands)",
        "Band 7 detected tremor occupancy (fraction of 48 half-hour bins)",
        "B003 engineering shear strain (daily relative to Mon–Wed median)",
        "B004 differential strain (daily relative to Mon–Wed median)",
    ]):
        ax.set_title(f"({ltr})  {ttl}", loc="left", fontsize=8.0, fontweight="bold", pad=3.5)

    d.spines["bottom"].set_visible(True)
    d.tick_params(axis="x", length=3)
    d.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 15]))
    d.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    d.set(xlim=(x0, x1 + pd.Timedelta(days=1)), xlabel="March–May 2023 (UTC)")
    fig.legend(handles=[
        Line2D([], [], color=MUTE, marker=".", ms=4, lw=0.75, label="Daily strain median (rel. Mon–Wed)"),
        Line2D([], [], color=BLUE, marker="o", ms=4.2, lw=1.6, label="B003 Fri–Sun median"),
        Line2D([], [], color=RUST, marker="s", mfc="white", ms=4.2, lw=1.6, ls="--", label="B004 Fri–Sun median"),
    ], loc="lower center", bbox_to_anchor=(0.55, 0.008), ncol=3, frameon=False, fontsize=7.2, columnspacing=1.1)
    save_fig(fig, 5)


if __name__ == "__main__":
    draw_fig2()
    draw_fig3()
    draw_fig4()
    draw_fig5()
    print("ALL 4 HIGH-DENSITY P2 SECONDARY FIGURES (FIGS 2-5) GENERATED SUCCESSFULLY!")
