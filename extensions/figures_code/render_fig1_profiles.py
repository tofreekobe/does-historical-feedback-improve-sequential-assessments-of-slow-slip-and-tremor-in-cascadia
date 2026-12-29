"""Render Figure 1 84-day episode traces and Eq. (4) for the Cascadia study."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pptx_helpers import render_math

OUT_DIR = Path(__file__).resolve().parent / "output"
P2_ASSETS = OUT_DIR / "assets_p2"
P2_ASSETS.mkdir(parents=True, exist_ok=True)
REPO_ROOT = Path(__file__).resolve().parents[2]
OLD = REPO_ROOT / "实测重构02"
ARCH = REPO_ROOT / "互补与取证03"

BLUE = "#1F5B78"
BLUE_LT = "#D6E8F2"
BLUE_BG = "#E8F2F7"
RUST = "#C04A2B"
RUST_LT = "#F6DFD7"
INK = "#1C252C"
SLATE = "#4D5E6B"
RULE = "#B8C4CC"
GRID = "#E6ECEF"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": SLATE,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.unicode_minus": True,
    "lines.solid_capstyle": "round",
})


def render_p2_pomdp_c():
    """Render 84-day Cascadia tremor and GNSS episode traces with first-reading swap example."""
    swap = pd.read_csv(ARCH / "P2/phase/counterfactual_action_check.csv").query("changed == 1 and prior_mask == 2").iloc[0]
    ev = pd.read_csv(ARCH / "P2/phase/evidence.csv").set_index("task")
    obs = pd.read_pickle(OLD / "P2/data/features_UNR.pkl")
    obs["date"] = pd.to_datetime(obs["date"])

    r_obs = ev.loc[swap.task]
    r_sub = ev.loc[swap.donor_task]
    t0_obs = pd.Timestamp(r_obs.evidence_end) - pd.Timedelta(days=20)
    t0_sub = pd.Timestamp(r_sub.evidence_end) - pd.Timedelta(days=20)

    def extract_84(band_id, t0):
        sub = obs[obs["band"] == int(band_id)].set_index("date").sort_index()
        dates = pd.date_range(t0, periods=84, freq="D")
        df = sub.reindex(dates)
        return np.arange(84), df["y"].to_numpy(float), df["v"].to_numpy(float)

    days, y_obs, v_obs = extract_84(r_obs.band, t0_obs)
    _, y_sub, v_sub = extract_84(r_sub.band, t0_sub)

    fig = plt.figure(figsize=(7.2, 3.05), dpi=600)
    fig.patch.set_facecolor("white")
    ax1 = fig.add_axes([0.095, 0.445, 0.885, 0.420])
    ax2 = fig.add_axes([0.095, 0.155, 0.885, 0.235], sharex=ax1)

    for ax in (ax1, ax2):
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        # Shaded POMDP windows matching blueprint!
        ax.axvspan(0, 20, fc=BLUE_BG, ec="none", zorder=0)
        ax.axvspan(35, 55, fc="#EBF1F4", ec="none", zorder=0)
        ax.axvspan(63, 83, fc="#EBF1F4", ec="none", zorder=0)
        ax.axvline(23, color=INK, ls="--", lw=1.25, zorder=2)

    # Window headers cleanly above top track
    ax1.text(10.0, 1.09, "Days 0–20\nQuery", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=BLUE)
    ax1.text(23.0, 1.09, "Day 23\nLock", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=INK)
    ax1.text(45.0, 1.09, "Days 35–55\nTest 1", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=SLATE)
    ax1.text(73.0, 1.09, "Days 63–83\nTest 2", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=SLATE)

    # Top track: Real daily tremor occupancy (solid opaque pre-blended fills -> zero PNG/EPS legend glitches!)
    ax1.grid(axis="y", color=GRID, lw=0.5, zorder=0.5)
    ax1.fill_between(days, 0, np.nan_to_num(y_sub), fc=RUST_LT, ec="none", zorder=1.8)
    ax1.plot(days, y_sub, color=RUST, lw=1.65,
             label=f"Substituted Band {int(r_sub.band)} (0–20 mean {r_sub.tremor_mean:.3f} → Local GNSS)", zorder=3.5)
    ax1.fill_between(days, 0, np.nan_to_num(y_obs), fc=BLUE_LT, ec="none", zorder=2.2)
    ax1.plot(days, y_obs, color=BLUE, lw=1.75,
             label=f"Observed Band {int(r_obs.band)} (0–20 mean {r_obs.tremor_mean:.3f} → Neighbour GNSS)", zorder=4.0)

    # Crisp Counterfactual Policy Switch callout arrow right at Days 20-23!
    ax1.annotate("Counterfactual\nPolicy Switch\n(Day 20–23)", xy=(20.2, 0.36), xytext=(28.5, 0.66),
                 ha="center", va="center", fontsize=8.0, fontweight="bold", color=INK,
                 bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=INK, lw=0.7),
                 arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.15, shrinkB=2), zorder=6)

    ax1.set(xlim=(-0.5, 83.5), ylim=(-0.03, 1.06), yticks=[0.0, 0.5, 1.0], ylabel="Tremor occ.")
    ax1.tick_params(labelbottom=False, labelsize=8.2)
    ax1.yaxis.label.set_fontsize(8.6)
    leg = ax1.legend(frameon=True, facecolor="white", edgecolor=RULE, framealpha=1.0, fancybox=False,
                     loc="upper right", bbox_to_anchor=(0.995, 0.98), fontsize=7.6, handlelength=1.5)
    leg.set_zorder(10)

    # Bottom track: Real 84-day GNSS velocity (mm/day) for BOTH Band 1 and Band 0!
    ax2.axhline(0, color=RULE, lw=0.75, zorder=1)
    ax2.plot(days, v_sub, color=RUST, lw=1.35, ls="--", zorder=3)
    ax2.plot(days, v_obs, color=BLUE, lw=1.55, zorder=3.5)
    vmax = max(0.32, float(np.nanmax(np.abs(np.concatenate([v_obs, v_sub])))) * 1.18)
    ax2.set(xlim=(-0.5, 83.5), ylim=(-vmax, vmax), xticks=[0, 10, 20, 23, 35, 45, 55, 63, 73, 83],
            yticks=[-0.2, 0.0, 0.2], ylabel="GNSS vel.\n(mm/d)", xlabel="Elapsed episode day (0–83)")
    ax2.tick_params(labelsize=8.0)
    ax2.xaxis.label.set_fontsize(8.8)
    ax2.yaxis.label.set_fontsize(8.2)

    fig.savefig(P2_ASSETS / "p2_pomdp_c.png", dpi=600, facecolor="white")
    plt.close(fig)
    print("Rendered p2_pomdp_c.png")


def render_equation():
    render_math(
        r"$Q_h(s) = \max_{a \in A(s)}\;\widehat{\mathbb{E}}\{Q_{h-1}(s') \mid s, a\}$",
        P2_ASSETS / "eq_p2_q.png",
        fontsize=13.5,
        color=INK,
        dpi=600,
    )


if __name__ == "__main__":
    render_p2_pomdp_c()
    render_equation()
