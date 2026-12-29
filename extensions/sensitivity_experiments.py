"""Sensitivity and perturbation experiments for Paper 2 (Cascadia).

Strictly read-only with respect to frozen source archives; saves all diagnostic
CSV/JSON outputs under extensions/diagnostics/:
  - deseas_df_deseason_and_decoupled_rl.csv :
      (A) Original shared 3-source baseline (reproduces Table 5 exactly)
      (B) Reward-decoupled conditional-direction RL policy on original archive
      (C) Causally harmonically deseasonalized archive (2010-2022 harmonic fit applied
          causally to 2010-2026): composite Bellman vs Fixed vs Training-rate
      (D) Causally harmonically deseasonalized + Reward-decoupled conditional-direction RL!
  - deseas_df_deseason_evaluability_counts.csv : Season-by-season evaluability counts (2010-2026).
  - knn_df_knn_sensitivity.csv : Exact two-stage decomposition across k in {10, 18, 30}
      on shared 3-source 2023-2025 and 2026 archives.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
P2_02 = ROOT / "实测重构02" / "P2"
P2_03 = ROOT / "互补与取证03" / "P2"
ARCH26 = ROOT / "互补与取证03" / "新年份" / "archive_2026.csv"
OUT = Path(__file__).resolve().parent / "output" / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(P2_03))
import phase as ph_mod  # noqa: E402

SOURCES = ["local", "tremor", "spatial", "alternate"]
CLASSES = np.array([-1, 0, 1])


def masks_shared3(frame: pd.DataFrame) -> np.ndarray:
    """Restrict available masks strictly to the 3 sources shared across 2010-2026 (bits 0,1,2)."""
    return sum((1 << j) * frame["ok_" + s].to_numpy(dtype=int) for j, s in enumerate(SOURCES[:3]))


def revealed(frame: pd.DataFrame, mask: int) -> np.ndarray:
    band = frame.band.to_numpy() / 4.0
    phi = 2.0 * np.pi * frame.season.to_numpy() / 3.0
    cols = [band, np.sin(phi), np.cos(phi)]
    # Shared 3 sources only (ok_alternate = 0 uniformly)
    for j, src in enumerate(SOURCES):
        if j < 3:
            cols.append(frame["ok_" + src].to_numpy(dtype=float))
        else:
            cols.append(np.zeros(len(frame), dtype=float))
    for j, src in enumerate(SOURCES[:3]):
        if mask & (1 << j):
            cols.extend(frame[src + "_" + v].to_numpy(dtype=float) for v in ("mean", "sd", "change"))
    if (mask & 3) == 3:
        cols.append(frame.early_contrast.to_numpy(dtype=float))
    return np.column_stack(cols)


class FlexibleRLModel:
    """Exact nonparametric Bellman RL model with configurable K and reward objective:
      - objective='composite': maximize E[||p_3class||_2^2] (original Eq. 4)
      - objective='decoupled_direction': maximize E[||p_cond_3class||_2^2] estimated strictly
        from evaluable neighbours (decoupling archive evaluability from physical direction!).
    """
    def __init__(self, train: pd.DataFrame, truth: pd.DataFrame, k_nn: int = 18, objective: str = "composite"):
        self.k_nn = k_nn
        self.objective = objective
        self.train = train.reset_index(drop=True)
        self.av = masks_shared3(self.train)
        t_al = truth.set_index("task").reindex(self.train.task)
        self.y = t_al.label.to_numpy()
        self.valid = t_al.valid.to_numpy().astype(int)
        assert np.isfinite(self.y).all()

        # 4-outcome one-hot: 0=insuff, 1=contrary (-1), 2=eval-indet (0), 3=positive (+1)
        out4 = np.select([self.valid == 0, self.y == -1, self.y == 1], [0, 1, 3], default=2)
        self.oh4 = (out4[:, None] == np.arange(4)[None, :]).astype(float)
        self.base4 = self.oh4.mean(axis=0)
        self.valid_base3 = self.oh4[self.valid == 1, 1:].mean(axis=0) if (self.valid == 1).any() else np.array([0.0, 1.0, 0.0])

        self.oh3 = (self.y[:, None] == CLASSES[None, :]).astype(float)
        self.base3 = self.oh3.mean(axis=0)

        # Masks over 3 shared sources (0..7)
        self.masks_list = [m for m in range(8) if m.bit_count() <= 3]
        self.train_ks = self.kernels(self.train, exclude_epoch=True)

        self.v = {}
        for m in sorted(self.masks_list, key=int.bit_count, reverse=True):
            k = self.train_ks[m]
            if self.objective == "composite":
                p3 = k @ self.oh3
                p3[k.sum(axis=1) < 1e-12] = self.base3
                terminal = (p3 * p3).sum(axis=1)
            elif self.objective == "decoupled_direction":
                # Pure conditional physical-direction squared-norm utility (Brier-optimal for p_cond!)
                p4 = self.probs4(k)
                p_eval = 1.0 - p4[:, 0]
                p_cond = np.where(p_eval[:, None] > 1e-12, p4[:, 1:] / np.maximum(p_eval[:, None], 1e-12), self.valid_base3[None, :])
                terminal = (p_cond * p_cond).sum(axis=1)
            else:
                raise ValueError(self.objective)
            self.v[(m, 0)] = terminal
            for h in range(1, 3 - m.bit_count() + 1):
                q = self.action_values(m, h, k, self.av)
                val = q.max(axis=1)
                self.v[(m, h)] = np.where(np.isfinite(val), val, terminal)

    def kernels(self, obs: pd.DataFrame, exclude_epoch: bool = False):
        res = {}
        for m in self.masks_list:
            x = revealed(self.train, m)
            z = revealed(obs, m)
            valid = np.isfinite(x)
            counts = valid.sum(axis=0)
            mu = np.divide(np.nansum(x, axis=0), counts, out=np.zeros(len(counts)), where=counts > 0)
            sd = np.sqrt(np.nansum(np.where(valid, (x - mu) ** 2, 0.0), axis=0) / np.maximum(counts, 1))
            sd[sd < 1e-6] = 1.0

            def scale(a):
                return np.column_stack([np.clip(np.nan_to_num((a - mu) / sd, nan=0.0), -5.0, 5.0), ~np.isfinite(a)])

            dist = cdist(scale(z), scale(x), "sqeuclidean")
            dist[:, (self.av & m) != m] = np.inf
            if exclude_epoch:
                dist[obs.epoch.to_numpy()[:, None] == self.train.epoch.to_numpy()[None, :]] = np.inf
            # If objective == 'decoupled_direction', restrict action-selection conditioning or keep identical kernel?
            # Keep the EXACT same feature-kernel neighbourhood (so p4 decomposition is apples-to-apples!),
            # only decoupling the Bellman reward target Q_0(s) = ||p_cond(s)||_2^2!
            k_idx = min(self.k_nn - 1, len(self.train) - 1)
            cutoff = np.partition(dist, k_idx, axis=1)[:, k_idx]
            use = (dist <= cutoff[:, None]) & np.isfinite(dist)
            w = np.where(use, 1.0 / (1.0 + dist), 0.0)
            res[m] = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        return res

    def probs4(self, k: np.ndarray) -> np.ndarray:
        p = k @ self.oh4
        no = k.sum(axis=1) < 1e-12
        p[no] = self.base4
        return p

    def action_values(self, m: int, h: int, k: np.ndarray, av: np.ndarray) -> np.ndarray:
        vals = np.full((len(k), 3), -np.inf)
        for j in range(3):
            bit = 1 << j
            if m & bit:
                continue
            ok = (self.av & bit) != 0
            if self.objective == "decoupled_direction":
                # Weight transitions strictly over evaluable training episodes that have source j
                ok_w = ok & (self.valid == 1)
                norm = k @ ok_w.astype(float)
                live = ((av & bit) != 0) & (norm > 1e-12)
                vals[live, j] = (k[live] @ (ok_w * self.v[(m | bit, h - 1)])) / norm[live]
            else:
                norm = k @ ok.astype(float)
                live = ((av & bit) != 0) & (norm > 1e-12)
                vals[live, j] = (k[live] @ (ok * self.v[(m | bit, h - 1)])) / norm[live]
        return vals

    def best_order(self, b: int = 2):
        best = (np.inf, None)
        for perm in itertools.permutations(range(3)):
            acq = np.zeros(len(self.av), int)
            n_req = np.zeros_like(acq)
            for j in perm:
                use = ((self.av & (1 << j)) != 0) & (n_req < b)
                acq[use] |= 1 << j
                n_req += use
            losses = []
            for m in np.unique(acq):
                ii = acq == m
                p4 = self.probs4(self.train_ks[m][ii])
                if self.objective == "decoupled_direction":
                    ev_ii = self.valid[ii] == 1
                    if not ev_ii.any():
                        continue
                    p_eval = 1.0 - p4[ev_ii, 0]
                    p_cond = np.where(p_eval[:, None] > 1e-12, p4[ev_ii, 1:] / np.maximum(p_eval[:, None], 1e-12), self.valid_base3[None, :])
                    losses.extend(((p_cond - self.oh3[ii][ev_ii]) ** 2).sum(axis=1))
                else:
                    p3 = np.column_stack([p4[:, 1], p4[:, 0] + p4[:, 2], p4[:, 3]])
                    losses.extend(((p3 - self.oh3[ii]) ** 2).sum(axis=1))
            avg = float(np.mean(losses)) if losses else np.inf
            if avg < best[0]:
                best = (avg, perm)
        return best[1]

    def evaluate_b2(self, obs: pd.DataFrame, truth_te: pd.DataFrame):
        obs = obs.reset_index(drop=True)
        ks = self.kernels(obs, exclude_epoch=False)
        av = masks_shared3(obs)
        order = self.best_order(2)
        t_al = truth_te.set_index("task").reindex(obs.task)
        y_te = t_al.label.to_numpy()
        v_te = t_al.valid.to_numpy().astype(int)
        oh3_te = (y_te[:, None] == CLASSES[None, :]).astype(float)

        out = {}
        for meth in ("bellman", "fixed"):
            p4_rows = []
            for i in range(len(obs)):
                m = 0
                for step in range(2):
                    avail = [j for j in range(3) if not (m & (1 << j)) and (av[i] & (1 << j))]
                    if not avail:
                        break
                    if meth == "fixed":
                        act = next(j for j in order if j in avail)
                    else:
                        k = ks[m][i:i + 1]
                        q = self.action_values(m, 2 - step, k, av[i:i + 1])[0]
                        if np.isfinite(q).any():
                            act = int(np.argmax(q))
                        else:
                            act = next(j for j in order if j in avail)
                    m |= (1 << act)
                p4 = self.probs4(ks[m][i:i + 1])[0]
                p4_rows.append(p4)
            p4_arr = np.vstack(p4_rows)
            p3_arr = np.column_stack([p4_arr[:, 1], p4_arr[:, 0] + p4_arr[:, 2], p4_arr[:, 3]])
            p_eval = 1.0 - p4_arr[:, 0]
            p_cond = np.where(p_eval[:, None] > 1e-12, p4_arr[:, 1:] / np.maximum(p_eval[:, None], 1e-12), self.valid_base3[None, :])
            out[meth] = dict(
                brier3=((p3_arr - oh3_te) ** 2).sum(axis=1),
                brier_eval=(p_eval - v_te.astype(float)) ** 2,
                brier_cond=((p_cond - oh3_te) ** 2).sum(axis=1),
                valid=v_te,
                epoch=obs.epoch.to_numpy(),
            )
        # Training-rate baseline
        p_eval_tr = np.full(len(obs), 1.0 - self.base4[0])
        p_cond_tr = np.tile(self.valid_base3, (len(obs), 1))
        out["train_rate"] = dict(
            brier_eval=(p_eval_tr - v_te.astype(float)) ** 2,
            brier_cond=((p_cond_tr - oh3_te) ** 2).sum(axis=1),
            valid=v_te,
            epoch=obs.epoch.to_numpy(),
        )
        return out


def paired_epoch_ci(diff: np.ndarray, epochs: np.ndarray, seed: int = 72411):
    eps = np.unique(epochs)
    if len(eps) <= 3:
        per_ep = [float(diff[epochs == e].mean()) for e in eps]
        return float(diff.mean()), np.nan, np.nan, per_ep
    rng = np.random.default_rng(seed)
    boots = rng.integers(len(eps), size=(4000, len(eps)))
    sums = np.array([diff[epochs == e].sum() for e in eps])
    cnts = np.array([(epochs == e).sum() for e in eps])
    den = cnts[boots].sum(axis=1)
    reps = sums[boots].sum(axis=1)[den > 0] / den[den > 0]
    return float(diff.mean()), float(np.quantile(reps, 0.025)), float(np.quantile(reps, 0.975)), None


def build_deseasonalized_archive():
    """Rebuild complete 2010-2026 phase-matched evidence & adjudications after strictly causal
    2010-2022 annual+semiannual harmonic deseasonalization per latitude band."""
    unr = pd.read_pickle(P2_02 / "data" / "features_UNR.pkl")[["band", "date", "v", "y", "stations"]].copy()
    unr["date"] = pd.to_datetime(unr["date"])
    g26 = pd.read_csv(ARCH26, parse_dates=["date"])[["band", "date", "v", "y", "stations"]].copy()
    g26 = g26[g26["date"].dt.year == 2026]
    full = pd.concat([unr, g26], ignore_index=True).sort_values(["band", "date"]).reset_index(drop=True)
    # Reindex to continuous calendar per band
    frames = []
    for band, m in full.groupby("band"):
        m = m.set_index("date").sort_index().reindex(pd.date_range(full.date.min(), full.date.max()))
        m["band"] = band
        frames.append(m.rename_axis("date").reset_index())
    g = pd.concat(frames, ignore_index=True)
    g["doy"] = g["date"].dt.dayofyear
    g["year"] = g["date"].dt.year

    # Fit annual+semiannual harmonic STRICTLY on 2010-2022 per band, subtract causally on 2010-2026!
    det_parts = []
    for band, grp in g.groupby("band", sort=False):
        grp = grp.copy()
        tr_m = grp["year"].between(2010, 2022) & grp["v"].notna()
        th_tr = 2.0 * np.pi * grp.loc[tr_m, "doy"].to_numpy() / 365.25
        X_tr = np.column_stack([np.ones(len(th_tr)), np.cos(th_tr), np.sin(th_tr), np.cos(2 * th_tr), np.sin(2 * th_tr)])
        beta, _, _, _ = np.linalg.lstsq(X_tr, grp.loc[tr_m, "v"].to_numpy(), rcond=None)
        th_all = 2.0 * np.pi * grp["doy"].to_numpy() / 365.25
        X_all = np.column_stack([np.ones(len(th_all)), np.cos(th_all), np.sin(th_all), np.cos(2 * th_all), np.sin(2 * th_all)])
        grp["v"] = grp["v"] - (X_all @ beta)
        det_parts.append(grp)
    gd = pd.concat(det_parts, ignore_index=True).sort_values(["band", "date"]).reset_index(drop=True)

    # Recompute neighbour gradient (same band-group convention as prepare.py)
    mat = gd.pivot(index="date", columns="band", values="v")
    gg = []
    for band in mat:
        neigh = [k for k in (band - 1, band + 1) if k in mat and (k >= 8) == (band >= 8)]
        diff = mat[band] - mat[neigh].mean(axis=1) if neigh else mat[band] * np.nan
        gg.append(diff.rename("grad").rename_axis("date").reset_index().assign(band=band))
    gd = gd.merge(pd.concat(gg), on=["date", "band"], validate="one_to_one")
    gd["a3"] = gd["v"] - gd.groupby("band")["v"].shift(3)
    gd["prior"] = gd.groupby("band", sort=False)["y"].transform(lambda s: s.shift(1).rolling(14, min_periods=7).mean())

    # Build exact 84-day tasks matching phase/evidence.csv and phase/evidence_2026.csv
    ph = P2_03 / "phase"
    ev_orig = pd.concat([pd.read_csv(ph / "evidence.csv"), pd.read_csv(ph / "evidence_2026.csv")], ignore_index=True)
    obs_rows, jud_rows = [], []
    for band, q in ev_orig.groupby("band", sort=False):
        bm = gd[gd.band == band].set_index("date")
        for row in q.to_dict("records"):
            start = pd.Timestamp(row["evidence_end"]) - pd.Timedelta(days=20)
            dates = pd.date_range(start, periods=84)
            cell = bm.reindex(dates)
            early = cell.iloc[:21]
            entry = {
                "task": row["task"], "year": int(row["year"]), "epoch": row["epoch"],
                "season": int(row["season"]), "band": int(band), "expr": "phase_matched",
                "evidence_end": row["evidence_end"], "release": row["release"], "needs_spatial": 0,
            }
            for src, col in zip(["local", "tremor", "spatial"], ["v", "y", "grad"]):
                vec = early[col].to_numpy(float)
                ok = np.isfinite(vec)
                entry["ok_" + src] = int(ok.sum() >= 14)
                entry[src + "_mean"] = float(np.nanmean(vec)) if ok.any() else np.nan
                entry[src + "_sd"] = float(np.nanstd(vec)) if ok.any() else np.nan
                entry[src + "_change"] = (
                    float(np.nanmean(vec[-7:]) - np.nanmean(vec[:7]))
                    if np.isfinite(vec[-7:]).any() and np.isfinite(vec[:7]).any() else np.nan
                )
            entry["ok_alternate"] = 0
            for suf in ("mean", "sd", "change"):
                entry["alternate_" + suf] = np.nan
            wins = [ph_mod.match(bm.reindex(pd.date_range(start + pd.Timedelta(days=k), periods=21))) for k in (0, 35, 63)]
            entry["early_contrast"] = wins[0]["delta"]
            obs_rows.append(entry)
            z = np.array([wins[1]["delta"], wins[2]["delta"]])
            ok_j = bool(np.isfinite(z).all())
            lbl = 1 if (ok_j and min(z) >= 0.02) else (-1 if (ok_j and max(z) <= -0.02) else 0)
            jud_rows.append(dict(task=row["task"], year=int(row["year"]), epoch=row["epoch"],
                                 season=int(row["season"]), band=int(band), valid=int(ok_j), label=int(lbl)))
    return pd.DataFrame(obs_rows), pd.DataFrame(jud_rows)


def run_all():
    ph = P2_03 / "phase"
    ev_orig = pd.concat([pd.read_csv(ph / "evidence.csv"), pd.read_csv(ph / "evidence_2026.csv")], ignore_index=True)
    jud_orig = pd.concat([pd.read_csv(ph / "adjudications.csv"), pd.read_csv(ph / "adjudications_2026.csv")], ignore_index=True)
    jud_orig = jud_orig.merge(ev_orig[["task", "season"]], on="task", validate="one_to_one")

    print("Building causally harmonically deseasonalized 2010-2026 archive...")
    ev_det, jud_det = build_deseasonalized_archive()

    # Save season-by-season evaluability & directional counts (original vs deseasonalized)
    cnt_rows = []
    for arch_name, jdf in [("original_180d", jud_orig), ("causal_harmonic_deseason", jud_det)]:
        for era_name, mask in [
            ("2010-2022_train_B0_B7", jdf.year.between(2010, 2022) & (jdf.band < 8)),
            ("2023-2025_test_all", jdf.year.between(2023, 2025)),
            ("2026_test_all", jdf.year == 2026),
        ]:
            sub = jdf[mask]
            for s_idx in (0, 1, 2):
                ss = sub[sub.season == s_idx]
                cnt_rows.append(dict(
                    archive=arch_name, era=era_name, season=s_idx + 1,
                    tasks=len(ss), evaluable=int(ss.valid.sum()),
                    positive=int((ss.label == 1).sum()), contrary=int((ss.label == -1).sum()),
                    dir_rate_pct=100.0 * float((ss.label != 0).mean()) if len(ss) else 0.0,
                ))
    cnt_df = pd.DataFrame(cnt_rows)
    cnt_df.to_csv(OUT / "deseas_df_deseason_evaluability_counts.csv", index=False)
    print("\n=== Deseasonalization check: EVALUABILITY & DIRECTIONAL COUNTS (ORIGINAL vs CAUSAL HARMONIC DESEASON) ===")
    print(cnt_df.to_string(index=False))

    # --- Experiment B4: 2x2 factorial (Original vs Causal Deseason) x (Composite vs Decoupled RL) ---
    deseas_df_rows = []
    for arch_name, ev_df, j_df in [("original_180d", ev_orig, jud_orig), ("causal_harmonic_deseason", ev_det, jud_det)]:
        tr_ev = ev_df[ev_df.year.between(2010, 2022) & (ev_df.band < 8)].copy()
        tr_j = j_df[j_df.year.between(2010, 2022) & (j_df.band < 8)].copy()
        for obj in ("composite", "decoupled_direction"):
            mod = FlexibleRLModel(tr_ev, tr_j, k_nn=18, objective=obj)
            for rel, yr_mask in [("2023-25", ev_df.year.between(2023, 2025)), ("2026", ev_df.year == 2026)]:
                te_ev = ev_df[yr_mask].copy()
                te_j = j_df[yr_mask].copy()
                res = mod.evaluate_b2(te_ev, te_j)
                v_mask = res["bellman"]["valid"] == 1
                ep_all = res["bellman"]["epoch"]

                # All-task 3-class Brier
                d3, d3_lo, d3_hi, d3_ep = paired_epoch_ci(res["fixed"]["brier3"] - res["bellman"]["brier3"], ep_all)
                # Binary evaluability Brier
                de, de_lo, de_hi, de_ep = paired_epoch_ci(res["fixed"]["brier_eval"] - res["bellman"]["brier_eval"], ep_all)
                # Conditional physical direction Brier on evaluable tasks
                if v_mask.any():
                    dc, dc_lo, dc_hi, dc_ep = paired_epoch_ci(
                        res["fixed"]["brier_cond"][v_mask] - res["bellman"]["brier_cond"][v_mask], ep_all[v_mask]
                    )
                    b_cond_bell = float(res["bellman"]["brier_cond"][v_mask].mean())
                    b_cond_fix = float(res["fixed"]["brier_cond"][v_mask].mean())
                    b_cond_tr = float(res["train_rate"]["brier_cond"][v_mask].mean())
                else:
                    dc = dc_lo = dc_hi = b_cond_bell = b_cond_fix = b_cond_tr = np.nan
                    dc_ep = None

                deseas_df_rows.append(dict(
                    archive=arch_name, objective=obj, release=rel,
                    n_all=len(te_ev), n_eval=int(v_mask.sum()),
                    bellman_3class=float(res["bellman"]["brier3"].mean()),
                    fixed_3class=float(res["fixed"]["brier3"].mean()),
                    delta_3class_e3=1000.0 * d3,
                    bellman_eval=float(res["bellman"]["brier_eval"].mean()),
                    fixed_eval=float(res["fixed"]["brier_eval"].mean()),
                    train_eval=float(res["train_rate"]["brier_eval"].mean()),
                    delta_eval=de, eval_ci_lo=de_lo, eval_ci_hi=de_hi, eval_2026_ep=str(de_ep),
                    bellman_cond_dir=b_cond_bell,
                    fixed_cond_dir=b_cond_fix,
                    train_cond_dir=b_cond_tr,
                    delta_cond_dir=dc, cond_ci_lo=dc_lo, cond_ci_hi=dc_hi,
                ))

    deseas_df_df = pd.DataFrame(deseas_df_rows)
    # Sanity check against Table 5 exact baseline!
    base23 = deseas_df_df[(deseas_df_df.archive == "original_180d") & (deseas_df_df.objective == "composite") & (deseas_df_df.release == "2023-25")].iloc[0]
    assert abs(round(base23.delta_eval, 5) - 0.04264) < 1e-4, base23.delta_eval
    assert abs(round(base23.delta_cond_dir, 5) - (-0.00112)) < 1e-4, base23.delta_cond_dir

    deseas_df_df.to_csv(OUT / "deseas_df_deseason_and_decoupled_rl.csv", index=False)
    print("\n=== Deseasonalization check: CAUSAL DESEASONALIZATION & REWARD-DECOUPLED RL RETRAINING (BUDGET 2, SHARED 3 SOURCES) ===")
    print(deseas_df_df[[
        "archive", "objective", "release", "n_eval",
        "bellman_eval", "fixed_eval", "delta_eval", "eval_ci_lo", "eval_ci_hi",
        "bellman_cond_dir", "fixed_cond_dir", "train_cond_dir", "delta_cond_dir", "cond_ci_lo", "cond_ci_hi"
    ]].to_string(index=False))

    # --- Experiment B5: k-NN sensitivity (k in {10, 18, 30}) on original shared 3-source archive ---
    knn_df_rows = []
    tr_ev = ev_orig[ev_orig.year.between(2010, 2022) & (ev_orig.band < 8)].copy()
    tr_j = jud_orig[jud_orig.year.between(2010, 2022) & (jud_orig.band < 8)].copy()
    for k_val in (10, 18, 30):
        mod = FlexibleRLModel(tr_ev, tr_j, k_nn=k_val, objective="composite")
        for rel, yr_mask in [("2023-25", ev_orig.year.between(2023, 2025)), ("2026", ev_orig.year == 2026)]:
            te_ev = ev_orig[yr_mask].copy()
            te_j = jud_orig[yr_mask].copy()
            res = mod.evaluate_b2(te_ev, te_j)
            v_mask = res["bellman"]["valid"] == 1
            ep_all = res["bellman"]["epoch"]
            de, de_lo, de_hi, de_ep = paired_epoch_ci(res["fixed"]["brier_eval"] - res["bellman"]["brier_eval"], ep_all)
            dc, dc_lo, dc_hi, _ = paired_epoch_ci(res["fixed"]["brier_cond"][v_mask] - res["bellman"]["brier_cond"][v_mask], ep_all[v_mask])
            knn_df_rows.append(dict(
                k_nn=k_val, release=rel, n_eval=int(v_mask.sum()),
                bellman_3class=float(res["bellman"]["brier3"].mean()),
                fixed_3class=float(res["fixed"]["brier3"].mean()),
                bellman_eval=float(res["bellman"]["brier_eval"].mean()),
                fixed_eval=float(res["fixed"]["brier_eval"].mean()),
                delta_eval=de, eval_ci_lo=de_lo, eval_ci_hi=de_hi,
                bellman_cond_dir=float(res["bellman"]["brier_cond"][v_mask].mean()),
                fixed_cond_dir=float(res["fixed"]["brier_cond"][v_mask].mean()),
                train_cond_dir=float(res["train_rate"]["brier_cond"][v_mask].mean()),
                delta_cond_dir=dc, cond_ci_lo=dc_lo, cond_ci_hi=dc_hi,
            ))
    knn_df_df = pd.DataFrame(knn_df_rows)
    knn_df_df.to_csv(OUT / "knn_df_knn_sensitivity.csv", index=False)
    print("\n=== Neighbour-count check: k-NN HYPERPARAMETER SENSITIVITY (k in {10, 18, 30}) ===")
    print(knn_df_df.to_string(index=False))


if __name__ == "__main__":
    run_all()
