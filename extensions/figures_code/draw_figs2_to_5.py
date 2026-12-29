"""Generate Figures 2-5 for the Cascadia slow-slip and tremor study."""
from __future__ import annotations

import gzip
import tarfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(parents=True, exist_ok=True)
STUDIES = HERE.parents[2]
ARCH = STUDIES / "互补与取证03"
P = ARCH / "P2"
OLD = STUDIES / "实测重构02" / "P2"
RAW = ARCH / "独立形变"
D07 = STUDIES / "双稿大修07" / "P2"
DIAG = HERE.parents[1] / "diagnostics"

W = 170.0 / 25.4  # Exact 1:1 embedding width (170 mm)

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

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.labelsize": 8.2,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.1,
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
        x, y, f" {letter} ", ha="left", va="center", fontsize=8.3, fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.16,rounding_size=0.18", facecolor=INK, edgecolor="none"),
    )
    fig.text(x + 0.030, y, title, ha="left", va="center", fontsize=8.4, fontweight="bold", color=INK)


def save_fig(fig, num):
    for ext in ("png", "pdf", "eps"):
        kw = {"dpi": 600} if ext == "png" else {}
        fig.savefig(OUT / f"Fig{num}.{ext}", facecolor="white", **kw)
    plt.close(fig)
    print(f"Saved P2 updated Fig{num}.{{png,pdf,eps}}")


def dual(name, suffix=""):
    return pd.concat([pd.read_csv(p / (name + suffix + ".csv")) for p in [P, P / "phase"]], ignore_index=True)


def all_adjudications():
    old = dual("adjudications").query("2023 <= year <= 2025").assign(release="2023-25")
    new = dual("adjudications", "_2026").query("year == 2026").assign(release="2026")
    return pd.concat([old, new], ignore_index=True)


def draw_fig2():
    """Fig. 2: (a) Match-eligibility matrix & target outcome shares,
    (b) Velocity anomalies by season (neutral title, exact test-window DOYs),
    (c) Two-window tremor contrasts with SEPARATE non-overlapping ±0.05 zoom panel.
    """
    y = all_adjudications()
    y["status"] = np.select([y.valid.eq(0), y.label.eq(1), y.label.eq(-1)], [3, 0, 1], default=2)
    q = y[y.expr.eq("phase_matched")].copy()
    epochs = sorted(q.epoch.unique())

    obs = pd.read_pickle(OLD / "data/features_UNR.pkl")
    obs["date"] = pd.to_datetime(obs["date"])
    obs["doy"] = obs["date"].dt.dayofyear
    obs["year"] = obs["date"].dt.year
    # Fit band-specific annual + semiannual harmonics on 2010-2022 historical records (all 10 bands; B8-B9 excluded from policy training only)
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

    # Exact Days 35-55 & 63-83 test windows (excluding the 7-day gap Days 56-62!)
    def season_test_window(d):
        if (51 <= d <= 71) or (79 <= d <= 99):
            return "Epoch I\n(DOY 51–99)"
        if (165 <= d <= 185) or (193 <= d <= 213):
            return "Epoch II\n(DOY 165–213)"
        if (279 <= d <= 299) or (307 <= d <= 327):
            return "Epoch III\n(DOY 279–327)"
        return None
    t_o["seas"] = t_o["doy"].map(season_test_window)
    t_s = t_o.dropna(subset=["seas"]).copy()

    fig = plt.figure(figsize=(W, 152.0 / 25.4))

    # Panel (a): Matrix + Outcome shares
    badge(fig, 0.02, 0.968, "a", "Match eligibility by band & epoch (2023–2026) and outcome shares")
    ax_m = fig.add_axes([0.075, 0.595, 0.555, 0.308])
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
                  fontsize=9.3 if r.status < 2 else (7.9 if r.status == 2 else 6.7),
                  fontweight="bold" if r.status < 2 else "normal")
    for xx in (2.5, 5.5, 8.5):
        ax_m.axvline(xx, color=SLATE, lw=0.85)
    ax_m.axhline(7.5, color=INK, ls="--", lw=0.85)
    ax_m.set(yticks=[0, 2, 4, 6, 8, 9], ylabel="Latitude band", xticks=range(12), xticklabels=["I", "II", "III"] * 4)
    ax_m.tick_params(length=0, labelsize=7.1)
    for sp in ax_m.spines.values():
        sp.set_visible(False)
    for j, yr in enumerate(range(2023, 2027)):
        ax_m.text(3 * j + 1, 9.85, str(yr), ha="center", clip_on=False, fontweight="bold", fontsize=7.6)
    for j, ep_id in enumerate(epochs):
        cnt = int(q[q.epoch.eq(ep_id)].valid.sum())
        ax_m.text(j, -1.65, str(cnt), ha="center", va="center", clip_on=False, fontsize=7.1,
                  color=RUST if (j % 3 == 1 and cnt == 0) else INK, fontweight="bold" if (j % 3 == 1 and cnt == 0) else "normal")
    ax_m.text(-0.6, -1.65, "Elig./10", ha="right", va="center", clip_on=False, fontsize=6.9, color=SLATE)
    fig.text(0.075, 0.515, "+ Positive   − Contrary   • Indeterminate (eligible)   × Ineligible  |  Epoch II: 0/40 eligible",
             fontsize=6.8, color=SLATE)

    ax_st = fig.add_axes([0.748, 0.595, 0.228, 0.308])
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
            if cv > 0 and pv >= 17:
                ax_st.text(lf + pv / 2, y_rows[ri], f"{int(cv)}", ha="center", va="center", fontsize=6.4,
                           color="white" if k < 2 else INK)
        left += pct[:, k]
    ax_st.set(xlim=(0, 100), ylim=(cur - 0.8, -0.6), xticks=[0, 50, 100], yticks=y_rows, yticklabels=y_lbls,
              xlabel="Tasks (%) [counts inside]")
    ax_st.tick_params(axis="y", length=0, labelsize=6.8)
    ax_st.spines["left"].set_visible(False)

    # Panel (b): Neutral title + exact Days 35-55 & 63-83 velocity distributions!
    badge(fig, 0.02, 0.455, "b", "Velocity anomalies by season (2023–25)")
    ax_v = fig.add_axes([0.100, 0.088, 0.355, 0.312])
    ax_v.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_v.axhline(0, color=INK, ls="--", lw=0.95, zorder=2)
    ax_v.axhspan(-0.42, 0.0, fc="#FDF6F3", ec="none", zorder=0)
    ax_v.text(2.42, -0.35, "v ≤ 0 excluded", ha="right", va="bottom", fontsize=6.6, color=RUST, fontweight="bold")

    seas_list = ["Epoch I\n(DOY 51–99)", "Epoch II\n(DOY 165–213)", "Epoch III\n(DOY 279–327)"]
    for si, sname in enumerate(seas_list):
        sub_s = t_s[t_s["seas"] == sname]
        for off, col_name, col in [(-0.18, "v", RUST), (+0.18, "v_deseas", BLUE)]:
            arr = sub_s[col_name].to_numpy()
            q10, q25, q50, q75, q90 = np.quantile(arr, [0.10, 0.25, 0.50, 0.75, 0.90])
            ax_v.vlines(si + off, q10, q90, color=col, lw=0.95, zorder=3)
            ax_v.add_patch(Rectangle((si + off - 0.11, q25), 0.22, q75 - q25,
                                     fc=RUST_LT if col == RUST else BLUE_LT, ec=col, lw=0.95, zorder=4))
            ax_v.hlines(q50, si + off - 0.11, si + off + 0.11, color=col, lw=1.8, zorder=5)
            fpos = 100.0 * (arr > 0).mean()
            ax_v.text(si + off, q90 + 0.022, f"{fpos:.0f}%", ha="center", va="bottom", fontsize=6.3,
                      fontweight="bold", color=col)
    ax_v.text(0.02, 0.96, "% days with v > 0 above whiskers", transform=ax_v.transAxes,
              fontsize=6.3, color=SLATE, va="top")
    ax_v.set(xlim=(-0.55, 2.55), ylim=(-0.38, 0.44), xticks=[0, 1, 2], xticklabels=seas_list,
             yticks=[-0.3, -0.15, 0.0, 0.15, 0.3], ylabel="Westward velocity (mm/day)")
    ax_v.tick_params(axis="x", labelsize=6.7)
    ax_v.legend(handles=[
        Patch(fc=RUST_LT, ec=RUST, lw=0.9, label="180-d baseline"),
        Patch(fc=BLUE_LT, ec=BLUE, lw=0.9, label="Harmonic detrended"),
    ], frameon=False, loc="lower left", fontsize=6.5)

    # Panel (c): Two SEPARATE clean scatter panels (Full range left + ±0.05 zoom right — ZERO overlap!)
    badge(fig, 0.495, 0.455, "c", "Two-window tremor contrasts (38 eligible tasks)")
    ax_sc = fig.add_axes([0.555, 0.088, 0.200, 0.312])
    ax_zm = fig.add_axes([0.785, 0.088, 0.190, 0.312])
    ev_q = q[q["valid"].eq(1)].copy()

    for ax_p, lim, tks, ttl_p in [
        (ax_sc, 0.31, [-0.2, 0, 0.2], "Full range"),
        (ax_zm, 0.052, [-0.04, 0, 0.04], "±0.05 zoom"),
    ]:
        ax_p.add_patch(Rectangle((0.02, 0.02), lim, lim, fc=BLUE_BG, ec="none", zorder=0))
        ax_p.add_patch(Rectangle((-lim - 0.02, -lim - 0.02), lim, lim, fc=RUST_BG, ec="none", zorder=0))
        for v_t in (-0.02, 0.02):
            ax_p.axvline(v_t, color=MUTE, ls="--", lw=0.6, zorder=1)
            ax_p.axhline(v_t, color=MUTE, ls="--", lw=0.6, zorder=1)
        sub_p = ev_q if lim > 0.1 else ev_q[(ev_q["block1"].abs() <= 0.052) & (ev_q["block2"].abs() <= 0.052)]
        for rel, mk, sz in [("2023-25", "o", 22), ("2026", "D", 20)]:
            sr = sub_p[sub_p["release"] == rel]
            in_m = sr["band"] < 8
            ax_p.scatter(sr.loc[in_m, "block1"], sr.loc[in_m, "block2"], s=sz, marker=mk,
                         fc=BLUE if rel == "2023-25" else "white", ec=BLUE, lw=0.85, zorder=4)
            ax_p.scatter(sr.loc[~in_m, "block1"], sr.loc[~in_m, "block2"], s=sz + 2, marker=mk,
                         fc=RUST if rel == "2023-25" else "white", ec=RUST, lw=0.9, zorder=4)
        ax_p.set(xlim=(-lim, lim), ylim=(-lim, lim), xticks=tks, yticks=tks, xlabel=r"$D_1$")
        ax_p.set_title(ttl_p, fontsize=7.0, fontweight="bold", color=SLATE, pad=3)
        ax_p.tick_params(labelsize=6.6)
    ax_sc.set_ylabel(r"Window 2 contrast ($D_2$)")
    ax_sc.add_patch(Rectangle((-0.052, -0.052), 0.104, 0.104, fc="none", ec=INK, ls=":", lw=0.75, zorder=5))
    # Count exact origin (0,0) multiplicity in zoom panel!
    n_zero = int(((ev_q["block1"].abs() < 1e-9) & (ev_q["block2"].abs() < 1e-9)).sum())
    if n_zero > 1:
        ax_zm.annotate(f"×{n_zero} at (0, 0)", xy=(-0.002, 0.002), xytext=(-0.046, 0.036), fontsize=6.1,
                       color=INK, fontweight="bold",
                       arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.65, shrinkB=2))
    ax_sc.legend(handles=[
        Line2D([], [], marker="o", ls="none", mfc=BLUE, mec=BLUE, ms=3.5, label="23–25 B0–7"),
        Line2D([], [], marker="o", ls="none", mfc=RUST, mec=RUST, ms=3.5, label="23–25 B8–9"),
        Line2D([], [], marker="D", ls="none", mfc="white", mec=INK, ms=3.5, label="2026"),
    ], frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.01), fontsize=5.6, handletextpad=0.12, labelspacing=0.18)

    save_fig(fig, 2)


def draw_fig3():
    """Fig. 3: (a) Training-history comparison (4 expanding connected; 2017-22 & 2019-22 disconnected; NO 'Sharp drop'),
    (b) Query flip sensitivity & 90-task matched-route impact (82 comparable -> 26 switched -> 6/3/73),
    (c) NEW: Epoch I/II/III direct eligibility decomposition (Epoch II = 0.000!) & Zero-Query Calendar Prior!
    """
    hist = pd.read_csv(DIAG / "history_ablation_2017.csv")
    comp = pd.read_csv(DIAG / "training_composition.csv").set_index("window")
    h_bell = hist[(hist["release"] == "2023-25") & (hist["method"] == "bellman3")].set_index("window")
    h_fix = hist[(hist["release"] == "2023-25") & (hist["method"] == "fixed")].set_index("window")
    ep_dec = pd.read_csv(DIAG / "epoch_eligibility_decomposition.csv")
    cal_df = pd.read_csv(DIAG / "zero_query_calendar_prior.csv").set_index("release")
    cases_br = pd.read_csv(D07 / "paired_results/branch_cases.csv").query("scenario == 'train_query_three' and expr == 'phase_matched'").copy()

    fig = plt.figure(figsize=(W, 154.0 / 25.4))

    # --- Panel (a): Top — Training-history comparison (expanding connected; shifted starts disconnected!) ---
    badge(fig, 0.02, 0.970, "a", "Training-history windows across the Jan 2017 catalogue boundary (2023–25 test)")
    ax_l1 = fig.add_axes([0.095, 0.725, 0.415, 0.195])
    ax_l2 = fig.add_axes([0.605, 0.725, 0.315, 0.195])

    win_order = ["2010-2016", "2010-2018", "2010-2020", "2010-2022", "2017-2022", "2019-2022"]
    win_lbls = ["10–16\n(168)", "10–18\n(216)", "10–20\n(264)", "10–22\n(312)", "17–22*\n(144)", "19–22*\n(96)"]
    xs = np.arange(len(win_order))

    ax_l1.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_l1.axvspan(3.5, 5.45, fc=BLUE_BG, zorder=0)
    ax_l1.axvline(3.5, color=BLUE, ls="--", lw=0.9, zorder=2)
    ax_l1.text(4.48, 0.0890, "Post-2017 start\n(separate points)", ha="center", va="center", fontsize=6.1, fontweight="bold", color=BLUE)
    y_b3 = [h_bell.loc[w, "brier_all"] for w in win_order]
    y_f3 = [h_fix.loc[w, "brier_all"] for w in win_order]
    # Connect ONLY the 4 expanding histories; plot 2017-22 and 2019-22 as DISCONNECTED points!
    ax_l1.plot(xs[:4], y_f3[:4], color=MUTE, ls="--", marker="s", mfc="white", ms=4.2, lw=1.2, label="Fixed order", zorder=3)
    ax_l1.scatter(xs[4:], y_f3[4:], color=MUTE, marker="s", fc="white", s=24, lw=1.1, zorder=3)
    ax_l1.plot(xs[:4], y_b3[:4], color=BLUE, ls="-", marker="o", ms=4.6, lw=1.7, label="Learned policy", zorder=4)
    ax_l1.scatter(xs[4:], y_b3[4:], color=BLUE, marker="o", s=28, zorder=4)
    ax_l1.text(4.0, y_b3[4] - 0.00055, "0.0874", ha="center", va="top", fontsize=6.4, fontweight="bold", color=BLUE)
    ax_l1.text(5.0, y_b3[5] - 0.00055, "0.0870", ha="center", va="top", fontsize=6.4, fontweight="bold", color=BLUE)
    ax_l1.set(xlim=(-0.4, 5.45), ylim=(0.0854, 0.0924), xticks=xs, xticklabels=win_lbls,
              yticks=[0.086, 0.088, 0.090, 0.092], ylabel="3-class Brier loss")
    ax_l1.legend(frameon=False, loc="lower left", fontsize=6.6)

    ax_l2.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_l2.axvspan(3.5, 5.45, fc=BLUE_BG, zorder=0)
    ax_l2.axvline(3.5, color=BLUE, ls="--", lw=0.9, zorder=2)
    y_ev_b = [h_bell.loc[w, "brier_evaluability"] for w in win_order]
    y_ev_f = [h_fix.loc[w, "brier_evaluability"] for w in win_order]
    ax_l2.plot(xs[:4], y_ev_f[:4], color=MUTE, ls="--", marker="s", mfc="white", ms=4.0, lw=1.15, zorder=3)
    ax_l2.scatter(xs[4:], y_ev_f[4:], color=MUTE, marker="s", fc="white", s=22, lw=1.0, zorder=3)
    ax_l2.plot(xs[:4], y_ev_b[:4], color=RUST, ls="-", marker="D", ms=4.4, lw=1.7, label="Eligibility Brier", zorder=4)
    ax_l2.scatter(xs[4:], y_ev_b[4:], color=RUST, marker="D", s=26, zorder=4)
    ax_l2.text(4.0, y_ev_b[4] - 0.007, "0.1586", ha="center", va="top", fontsize=6.6, fontweight="bold", color=RUST)
    ax_r = ax_l2.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_color(RULE)
    rates = [100.0 * comp.loc[w, "dir_rate_all"] for w in win_order]
    ax_r.bar(xs, rates, width=0.42, fc="#E7EDF0", ec="none", zorder=0)
    ax_r.set(ylim=(0, 7.5), yticks=[0, 2, 4], ylabel="Train dir. (%)")
    ax_r.tick_params(labelsize=6.6, colors=SLATE)
    ax_r.yaxis.label.set_color(SLATE)
    ax_l2.set_zorder(ax_r.get_zorder() + 1)
    ax_l2.patch.set_visible(False)
    ax_l2.set(xlim=(-0.4, 5.45), ylim=(0.140, 0.242), xticks=xs, xticklabels=win_lbls,
              yticks=[0.15, 0.18, 0.21, 0.24], ylabel="Match-eligibility Brier")

    # --- Panel (b): Mid — Swapping the First Reading: Query-Flip Rate + 90-Task Matched-Route Outcome Breakdown ---
    badge(fig, 0.02, 0.625, "b", "Effect of swapping the first reading (budget 2, 3 shared sources, 2023–25)")
    ax_b1 = fig.add_axes([0.115, 0.390, 0.265, 0.185])
    ax_b1.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    flips_23 = [30 / 90 * 100, 26 / 90 * 100, 22 / 90 * 100]
    flips_26 = [5 / 30 * 100, 6 / 29 * 100, 2 / 30 * 100]
    yf = np.arange(3)
    ax_b1.barh(yf - 0.17, flips_23, height=0.30, fc=BLUE, label="2023–25 (B=3)")
    ax_b1.barh(yf + 0.17, flips_26, height=0.30, fc=RUST_LT, ec=RUST, lw=0.8, label="2026 (B=3)")
    for i, (v1, v2) in enumerate(zip(flips_23, flips_26)):
        ax_b1.text(v1 + 1.0, i - 0.17, f"{v1:.0f}%", va="center", fontsize=6.4, color=BLUE, fontweight="bold")
        ax_b1.text(v2 + 1.0, i + 0.17, f"{v2:.0f}%", va="center", fontsize=6.4, color=RUST)
    ax_b1.set(xlim=(0, 44), ylim=(2.55, -0.55), xticks=[0, 20, 40], yticks=yf,
              yticklabels=["Phase", "Speed", "Spatial"], xlabel="Step-2 query switch (%)")
    ax_b1.tick_params(axis="y", length=0, labelsize=7.0)
    ax_b1.spines["left"].set_visible(False)
    ax_b1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2,
                 fontsize=6.3, handlelength=1.0, columnspacing=0.6)

    # Right subpanel of (b): Exact 90-task matched-route breakdown (82 comparable, 26 changed, 6 improved, 3 worsened, 73 tied!)
    ax_b2 = fig.add_axes([0.520, 0.390, 0.455, 0.185])
    ax_b2.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    route_items = [
        ("Only 1 source avail.", 8, "#E5EAED", SLATE),
        ("Same 2nd request", 56, "#CBD5DC", INK),
        ("Switched; tied loss", 17, BLUE_LT, BLUE),
        ("Switched; lower loss", 6, BLUE, BLUE),
        ("Switched; higher loss", 3, RUST, RUST),
    ]
    yr = np.arange(len(route_items))
    for i, (rlbl, cnt, fc, ec) in enumerate(route_items):
        ax_b2.barh(i, cnt, height=0.62, fc=fc, ec=ec, lw=0.8, zorder=3)
        ax_b2.text(cnt + 1.1, i, f"{cnt} / 90", va="center", ha="left", fontsize=6.6,
                   fontweight="bold" if cnt in (6, 3) else "normal", color=ec)
    ax_b2.set(xlim=(0, 68), ylim=(4.55, -0.55), xticks=[0, 20, 40, 60], yticks=yr,
              yticklabels=[x[0] for x in route_items], xlabel="Tasks (2023–25 matched-route replay)")
    ax_b2.tick_params(axis="y", length=0, labelsize=6.8)
    ax_b2.spines["left"].set_visible(False)
    ax_b2.text(66, 3.55, "82 comparable · 26 switched\n" + r"73 tied · mean $\Delta = +0.27\times 10^{-3}$" + "\n(95% CI −0.19 to +0.86)",
               ha="right", va="center", fontsize=6.1, color=INK,
               bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=RULE, lw=0.5))

    # --- Panel (c): Bottom — Epoch I/II/III Direct Eligibility Decomposition & Zero-Query Calendar Prior! ---
    badge(fig, 0.02, 0.305, "c", "Epoch I–III eligibility breakdown & zero-query seasonal prior (3 shared sources)")
    ax_c1 = fig.add_axes([0.105, 0.068, 0.375, 0.190])
    ax_c1.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_c1.axhline(0, color=INK, lw=0.85, zorder=2)
    ep23 = ep_dec[(ep_dec["release"] == "2023-25") & (ep_dec["epoch_slot"] != "All")].reset_index(drop=True)
    ep26 = ep_dec[(ep_dec["release"] == "2026") & (ep_dec["epoch_slot"] != "All")].reset_index(drop=True)
    xe = np.arange(3)
    b1 = ax_c1.bar(xe - 0.17, ep23["fixed_minus_learned"], width=0.32, fc=BLUE, ec=BLUE, lw=0.8, label="2023–25 (30/slot)", zorder=3)
    b2 = ax_c1.bar(xe + 0.17, ep26["fixed_minus_learned"], width=0.32, fc=RUST_LT, ec=RUST, lw=0.9, label="2026 (10/slot)", zorder=3)
    for i in range(3):
        v23 = float(ep23.loc[i, "fixed_minus_learned"])
        v26 = float(ep26.loc[i, "fixed_minus_learned"])
        ax_c1.text(i - 0.17, v23 + 0.003, f"+{v23:.3f}" if v23 > 0 else "0.000", ha="center", va="bottom",
                   fontsize=6.3, fontweight="bold", color=BLUE)
        ax_c1.text(i + 0.17, v26 + 0.003, f"+{v26:.3f}" if v26 > 0 else "0.000", ha="center", va="bottom",
                   fontsize=6.3, color=RUST)
    ax_c1.set(xlim=(-0.55, 2.55), ylim=(-0.005, 0.118), xticks=xe,
              xticklabels=["Epoch I\n(21/30; 8/10)", "Epoch II\n(0/30; 0/10)", "Epoch III\n(9/30; 0/10)"],
              yticks=[0, 0.04, 0.08], ylabel="Fixed − learned\neligibility Brier")
    ax_c1.tick_params(axis="x", labelsize=6.8)
    ax_c1.legend(frameon=False, loc="upper center", fontsize=6.4)

    # Right subpanel of (c): Zero-query seasonal prior (0.14901 / 0.10030) vs Learned vs Fixed!
    ax_c2 = fig.add_axes([0.585, 0.068, 0.390, 0.190])
    ax_c2.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    xg = np.array([0.0, 1.0])
    bw = 0.24
    for k, (lbl, col, ht, vals) in enumerate([
        ("Zero-query seasonal prior*", INK, "///", [cal_df.loc["2023-25", "calendar_prior_brier"], cal_df.loc["2026", "calendar_prior_brier"]]),
        ("Learned policy (2 queries)", BLUE, "", [cal_df.loc["2023-25", "learned_brier"], cal_df.loc["2026", "learned_brier"]]),
        ("Fixed order (2 queries)", RUST_LT, "", [cal_df.loc["2023-25", "fixed_brier"], cal_df.loc["2026", "fixed_brier"]]),
    ]):
        pos = xg + (k - 1) * bw
        ax_c2.bar(pos, vals, width=bw * 0.88, fc=col if ht == "" else "white",
                  ec=RUST if col == RUST_LT else col, lw=0.9, hatch=ht, label=lbl, zorder=3)
        for px, vy in zip(pos, vals):
            ax_c2.text(px, vy + 0.006, f"{vy:.3f}", ha="center", va="bottom", fontsize=6.4,
                       fontweight="bold" if k == 0 else "normal", color=INK)
    ax_c2.set(xlim=(-0.48, 1.48), ylim=(0, 0.345), xticks=[0, 1],
              xticklabels=["2023–25 (n = 90)\n[RL−prior +0.034; CI > 0]", "2026 (n = 30)\n[RL−prior +0.077]"],
              yticks=[0, 0.10, 0.20, 0.30], ylabel="Eligibility Brier\n(lower is better)")
    ax_c2.tick_params(axis="x", labelsize=6.6)
    ax_c2.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.00, 1.03), fontsize=5.9, handlelength=1.1, labelspacing=0.20)

    save_fig(fig, 3)


def draw_fig4():
    """Fig. 4: (a) Match-eligibility Brier diff before vs after harmonic detrending (neutral labels),
    (b) Conditional contrast-direction loss INCLUDING the previously missing 0.32266 direction-only fixed comparator!,
    (c) Discrete k-NN sweep (k = 10, 18, 30; points + 95% CIs, NO connecting line),
    (d) Exact stratified 3-class Brier decomposition (Ineligible vs Eligible; Interior B0-B7 vs Northern B8-B9) on shared 3-source!
    """
    deseason_df = pd.read_csv(DIAG / "deseasonalized_and_direction_rl.csv")
    knn_df = pd.read_csv(DIAG / "knn_neighbour_sensitivity.csv")
    strat = pd.read_csv(DIAG / "stratified_3class_and_regions.csv")

    fig = plt.figure(figsize=(W, 150.0 / 25.4))

    # Panel (a): Neutral labels (no editorializing!)
    badge(fig, 0.02, 0.970, "a", "Match-eligibility Brier diff. before vs. after detrending")
    ax_a = fig.add_axes([0.195, 0.585, 0.285, 0.328])
    ax_a.axvline(0, color=INK, ls="--", lw=0.9, zorder=1)
    ax_a.axvspan(0, 0.115, fc="#F0F6FA", ec="none", zorder=0)
    ax_a.axvspan(-0.175, 0, fc="#FDF5F2", ec="none", zorder=0)

    specs_a = [
        ("original_180d", "composite", "2023-25", "180-d baseline\n(2023–25)", BLUE, "o", True),
        ("original_180d", "composite", "2026", "180-d baseline\n(2026, 3 ep.)", BLUE, "s", False),
        ("causal_harmonic_deseason", "composite", "2023-25", "Detrended\n(2023–25)", RUST, "o", True),
        ("causal_harmonic_deseason", "composite", "2026", "Detrended\n(2026, 3 ep.)", RUST, "s", False),
    ]
    for i, (arch, obj, rel, _, col, mk, fl) in enumerate(specs_a):
        row = deseason_df[(deseason_df["archive"] == arch) & (deseason_df["objective"] == obj) & (deseason_df["release"] == rel)].iloc[0]
        dv = float(row["delta_eval"])
        if rel == "2023-25":
            ax_a.hlines(i, row["eval_ci_lo"], row["eval_ci_hi"], color=col, lw=1.4, zorder=3)
            ax_a.plot([row["eval_ci_lo"], row["eval_ci_hi"]], [i, i], "|", color=col, ms=5.5, mew=1.0)
        else:
            ep_v = [float(x) for x in str(row["eval_2026_ep"]).strip("[]").split(",")]
            ax_a.hlines(i, min(ep_v), max(ep_v), color=col, lw=0.95, zorder=2)
            ax_a.scatter(ep_v, [i] * len(ep_v), s=14, fc="white", ec=col, lw=0.75, zorder=3)
        ax_a.plot(dv, i, mk, mfc=col if fl else "white", mec=col, mew=1.15, ms=5.2, zorder=5)
        ax_a.text(dv + (0.008 if dv >= 0 else -0.008), i - 0.30, f"{dv:+.3f}".replace("-", "−"),
                  ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=col)
    ax_a.axhline(1.5, color=RULE, ls=":", lw=0.8)
    ax_a.text(0.056, 3.38, "Favours\nlearned", ha="center", va="center", fontsize=6.4, color=BLUE)
    ax_a.text(-0.088, 0.38, "Favours\nfixed", ha="center", va="center", fontsize=6.4, color=RUST)
    ax_a.set(xlim=(-0.175, 0.115), ylim=(3.6, -0.6), xticks=[-0.15, -0.10, -0.05, 0.0, 0.05, 0.10],
             xticklabels=["−0.15", "−0.10", "−0.05", "0.00", "+0.05", "+0.10"],
             yticks=range(4), yticklabels=[s[3] for s in specs_a],
             xlabel="Fixed − learned eligibility Brier")
    ax_a.spines["left"].set_visible(False)
    ax_a.tick_params(axis="y", length=0, labelsize=6.9)

    # Panel (b): FIXED! Plots BOTH composite (0.273 vs 0.272) AND direction-only (0.272 vs 0.323!) with training rate reference!
    badge(fig, 0.525, 0.970, "b", "Cond. direction loss on eligible tasks (2023–25)")
    ax_b = fig.add_axes([0.595, 0.585, 0.380, 0.328])
    ax_b.grid(axis="y", color=GRID, lw=0.5, zorder=0)

    r_oc = deseason_df[(deseason_df["archive"] == "original_180d") & (deseason_df["objective"] == "composite") & (deseason_df["release"] == "2023-25")].iloc[0]
    r_od = deseason_df[(deseason_df["archive"] == "original_180d") & (deseason_df["objective"] == "decoupled_direction") & (deseason_df["release"] == "2023-25")].iloc[0]
    r_hc = deseason_df[(deseason_df["archive"] == "causal_harmonic_deseason") & (deseason_df["objective"] == "composite") & (deseason_df["release"] == "2023-25")].iloc[0]
    r_hd = deseason_df[(deseason_df["archive"] == "causal_harmonic_deseason") & (deseason_df["objective"] == "decoupled_direction") & (deseason_df["release"] == "2023-25")].iloc[0]

    xg = np.array([0.0, 1.05, 2.35, 3.40])
    bw = 0.36
    lrn_vals = [r_oc.bellman_cond_dir, r_od.bellman_cond_dir, r_hc.bellman_cond_dir, r_hd.bellman_cond_dir]
    fix_vals = [r_oc.fixed_cond_dir, r_od.fixed_cond_dir, r_hc.fixed_cond_dir, r_hd.fixed_cond_dir]
    ax_b.bar(xg - bw / 2, lrn_vals, width=bw * 0.88, fc=BLUE, ec=BLUE, lw=0.8, label="Learned policy", zorder=3)
    ax_b.bar(xg + bw / 2, fix_vals, width=bw * 0.88, fc=RUST_LT, ec=RUST, lw=0.9, label="Matched fixed order", zorder=3)
    for px, vl, vf in zip(xg, lrn_vals, fix_vals):
        ax_b.text(px - bw * 0.56, vl + 0.009, f"{vl:.3f}", ha="center", va="bottom", fontsize=5.5, color=BLUE, fontweight="bold")
        ax_b.text(px + bw * 0.56, vf + 0.009, f"{vf:.3f}", ha="center", va="bottom", fontsize=5.5, color=RUST)

    # Training class-frequency reference lines per archive!
    ax_b.hlines(r_oc.train_cond_dir, -0.45, 1.50, color=INK, ls="--", lw=1.2, zorder=4, label="Training class freq.")
    ax_b.text(0.525, r_oc.train_cond_dir - 0.018, f"freq {r_oc.train_cond_dir:.3f}", ha="center", va="top", fontsize=5.9, fontweight="bold", color=INK)
    ax_b.hlines(r_hc.train_cond_dir, 1.90, 3.85, color=INK, ls="--", lw=1.2, zorder=4)
    ax_b.text(2.875, r_hc.train_cond_dir - 0.022, f"freq {r_hc.train_cond_dir:.3f}", ha="center", va="top", fontsize=5.9, fontweight="bold", color=INK)
    ax_b.axvline(1.70, color=RULE, ls=":", lw=0.85)
    ax_b.text(0.525, 0.575, "Original 180-d (n = 30)", ha="center", va="top", fontsize=6.5, fontweight="bold", color=SLATE)
    ax_b.text(2.875, 0.575, "Detrended (n = 32)", ha="center", va="top", fontsize=6.5, fontweight="bold", color=SLATE)

    ax_b.set(xlim=(-0.55, 3.95), ylim=(0.0, 0.60), xticks=xg,
             xticklabels=["Comp.", "Dir-RL", "Comp.", "Dir-RL"],
             yticks=[0, 0.15, 0.30, 0.45], ylabel="Cond. direction Brier\n(lower is better)")
    ax_b.tick_params(axis="x", labelsize=6.7)
    ax_b.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.89), ncol=1, fontsize=5.9, handlelength=1.2)

    # Panel (c): DISCRETE points + 95% CI error bars across k = 10, 18, 30 (NO connecting curve!)
    badge(fig, 0.02, 0.455, "c", "Nearest-neighbour count sensitivity (k = 10, 18, 30)")
    ax_c = fig.add_axes([0.110, 0.090, 0.375, 0.310])
    ax_c.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_c.axhline(0, color=INK, ls="--", lw=0.9, zorder=1)
    s23 = knn_df[knn_df["release"] == "2023-25"].sort_values("k_nn").reset_index(drop=True)
    xk = np.arange(3)
    for off, dcol, lcol, hcol, col, mk, fl, lbl in [
        (-0.14, "delta_eval", "eval_ci_lo", "eval_ci_hi", BLUE, "o", True, "Match eligibility (95% CI)"),
        (+0.14, "delta_cond_dir", "cond_ci_lo", "cond_ci_hi", RUST, "s", False, "Cond. direction (95% CI)"),
    ]:
        ys = s23[dcol].to_numpy()
        yerr = np.vstack([ys - s23[lcol].to_numpy(), s23[hcol].to_numpy() - ys])
        ax_c.errorbar(xk + off, ys, yerr=yerr, fmt=mk, color=col, mfc=col if fl else "white",
                      ecolor=col, elinewidth=1.2, capsize=3.2, ms=5.0, label=lbl, zorder=4)
    for i, de in enumerate(s23["delta_eval"]):
        ax_c.text(i - 0.14, s23.loc[i, "eval_ci_hi"] + 0.004, f"+{de:.3f}", ha="center", va="bottom",
                  fontsize=6.4, fontweight="bold", color=BLUE)
    ax_c.set(xlim=(-0.55, 2.55), ylim=(-0.032, 0.128), xticks=xk, xticklabels=["k = 10", "k = 18", "k = 30"],
             yticks=[-0.02, 0.0, 0.04, 0.08, 0.12], xlabel="Kernel neighbour count (discrete)",
             ylabel="Fixed − learned Brier\n(2023–25, 95% CI)")
    ax_c.legend(frameon=False, loc="upper right", fontsize=6.3)

    # Panel (d): Exact Stratified 3-Class Brier Decomposition (Shared 3-source, budget 2 — ZERO scope mixing!)
    badge(fig, 0.525, 0.455, "d", "Stratified 3-class Brier diff. (shared 3-source, B = 2)")
    ax_d = fig.add_axes([0.675, 0.090, 0.300, 0.310])
    ax_d.axvline(0, color=INK, ls="--", lw=0.9, zorder=1)
    ax_d.axvspan(0, 0.90, fc="#F0F6FA", ec="none", zorder=0)
    ax_d.axvspan(-1.45, 0, fc="#FDF5F2", ec="none", zorder=0)

    s23_st = strat[strat["release"] == "2023-25"].set_index("stratum")
    s26_st = strat[strat["release"] == "2026"].set_index("stratum")
    rows_d = [
        ("2023–25 All (90)", s23_st.loc["all_tasks", "diff_3class_e3"], INK),
        ("  Ineligible (60)", s23_st.loc["ineligible_tasks", "diff_3class_e3"], BLUE),
        ("  Eligible (30)", s23_st.loc["eligible_tasks", "diff_3class_e3"], RUST),
        ("  Interior B0–7 (72)*", s23_st.loc["interior_B0_B7", "diff_3class_e3"], BLUE_MID),
        ("  North B8–9 (18)*", s23_st.loc["northern_B8_B9", "diff_3class_e3"], RUST_MID),
        ("2026 All (30)", s26_st.loc["all_tasks", "diff_3class_e3"], INK),
        ("  Ineligible (22)", s26_st.loc["ineligible_tasks", "diff_3class_e3"], BLUE),
        ("  Eligible (8)", s26_st.loc["eligible_tasks", "diff_3class_e3"], RUST),
    ]
    yd = np.arange(len(rows_d))
    for i, (lbl, val, col) in enumerate(rows_d):
        ax_d.barh(i, val, height=0.62, fc=col, ec=col, lw=0.6, zorder=3)
        ax_d.text(val + (0.04 if val >= 0 else -0.04), i,
                  f"{val:+.3f}".replace("-", "−"),
                  ha="left" if val >= 0 else "right", va="center", fontsize=6.3,
                  fontweight="bold" if i in (1, 2, 7) else "normal", color=col)
    ax_d.axhline(4.5, color=RULE, ls=":", lw=0.8)
    ax_d.set(xlim=(-1.55, 1.05), ylim=(len(rows_d) - 0.45, -0.55), xticks=[-1.2, -0.6, 0.0, 0.6],
             xticklabels=["−1.2", "−0.6", "0.0", "+0.6"], yticks=yd, yticklabels=[r[0] for r in rows_d],
             xlabel=r"Fixed − learned 3-class Brier ($\times 10^{-3}$)")
    ax_d.tick_params(axis="y", length=0, labelsize=6.5)
    ax_d.spines["left"].set_visible(False)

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
    """Fig. 5: April 2023 ETS episode vs 7 May 2023 regional GNSS pulse (CORRECTED tremor/strain annotation!)."""
    obs = pd.read_pickle(OLD / "data/features_UNR.pkl")
    obs["date"] = pd.to_datetime(obs["date"])
    x0, x1 = pd.Timestamp("2023-03-06"), pd.Timestamp("2023-05-21")
    win = obs[(obs["date"] >= x0) & (obs["date"] <= x1)].copy()
    daily = win[win["band"] == 7].set_index("date").sort_index()
    others = win[win["band"] != 7].groupby("date")["v"].agg(["median", lambda s: s.quantile(0.1), lambda s: s.quantile(0.9)])
    others.columns = ["med", "q10", "q90"]

    exp = pd.read_csv(RAW / "results/rapid_weeks.csv", parse_dates=["week_start"]).set_index("week_start").loc[x0:x1]
    event = pd.read_csv(ARCH / "公开专家判断/Cascadia/events.csv").query("id == 'E2'").iloc[0]
    beg, end = pd.Timestamp(event["first"]), pd.Timestamp(event["last"]) + pd.Timedelta(days=1)

    fig, axes = plt.subplots(4, 1, figsize=(W, 140.0 / 25.4), sharex=True,
                             gridspec_kw={"height_ratios": [1.32, 0.85, 1.0, 1.0]})
    fig.subplots_adjust(left=0.135, right=0.975, top=0.925, bottom=0.130, hspace=0.45)
    fig.text(0.555, 0.972, "April 2023 ETS episode (Band 7) and 7 May margin-wide GNSS velocity pulse",
             ha="center", fontsize=8.5, fontweight="bold", color=INK)

    for ax in axes:
        ax.axvspan(beg, end, fc=BLUE_BG, ec="none", zorder=0)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", length=0)
    a, b, c, d = axes

    a.fill_between(others.index, others["q10"], others["q90"], color=RUST_BG,
                   label="Other 9 bands (B0–B6, B8–B9; 10–90%)", zorder=1)
    a.plot(others.index, others["med"], color=RUST_MID, lw=1.05, ls="--", label="Other 9 bands median", zorder=2)
    a.plot(daily.index, daily["v"], lw=1.6, color=BLUE, label="Band 7 westward velocity", zorder=4)
    a.axhline(0, color=RULE, lw=0.6)
    may_dt = pd.Timestamp("2023-05-07")
    may_v = float(daily.loc[may_dt, "v"])
    # FACTUALLY CORRECTED ANNOTATION (B3=6/48, B4=2/48, B9=6/48; 0 in B7 & 6 other bands; strain observed only in B7!)
    a.annotate("7 May pulse (+0.30–0.40 mm/day across B0–B9;\n0 tremor in B7 & 6 bands; 2–6/48 in B3, B4, B9)",
               xy=(may_dt, may_v + 0.02), xytext=(pd.Timestamp("2023-05-07"), 0.64),
               fontsize=6.2, color=RUST, fontweight="bold", ha="center", va="bottom",
               bbox=dict(fc="white", ec="none", pad=0.2),
               arrowprops=dict(arrowstyle="-|>", lw=0.8, color=RUST, shrinkB=2))
    a.set(ylabel="mm/day", ylim=(-0.32, 0.96))
    a.legend(frameon=False, loc="upper left", fontsize=6.4, handlelength=1.4)

    b.bar(daily.index, daily["y"], width=0.86, color=SLATE, align="edge", lw=0, zorder=3)
    b.set(ylim=(0, 1.05), yticks=[0, 0.5, 1.0], ylabel="Tremor occ.")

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
        "B003 engineering shear strain (Band 7; daily rel. to Mon–Wed median)",
        "B004 differential strain (Band 7; daily rel. to Mon–Wed median)",
    ]):
        ax.set_title(f"({ltr})  {ttl}", loc="left", fontsize=7.9, fontweight="bold", pad=3.5)

    d.spines["bottom"].set_visible(True)
    d.tick_params(axis="x", length=3)
    d.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 15]))
    d.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    d.set(xlim=(x0, x1 + pd.Timedelta(days=1)), xlabel="March–May 2023 (UTC)")
    fig.legend(handles=[
        Line2D([], [], color=MUTE, marker=".", ms=4, lw=0.75, label="Daily strain median (rel. Mon–Wed)"),
        Line2D([], [], color=BLUE, marker="o", ms=4.2, lw=1.6, label="B003 Fri–Sun median"),
        Line2D([], [], color=RUST, marker="s", mfc="white", ms=4.2, lw=1.6, ls="--", label="B004 Fri–Sun median"),
    ], loc="lower center", bbox_to_anchor=(0.55, 0.008), ncol=3, frameon=False, fontsize=7.1, columnspacing=1.1)
    save_fig(fig, 5)


if __name__ == "__main__":
    draw_fig2()
    draw_fig3()
    draw_fig4()
    draw_fig5()
    print("ALL 4 P2 updated SECONDARY FIGURES GENERATED!")
