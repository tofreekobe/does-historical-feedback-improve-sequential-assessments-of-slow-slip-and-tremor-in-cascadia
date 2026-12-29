"""Supplementary diagnostics for Paper 2 (Cascadia).

All computations are strictly read-only with respect to the frozen archives in
release 02, 03 and 07 and write outputs only under extensions/diagnostics/.
1. B1: 2017 PNSN catalog-break homogeneous training ablation (2017-2022 vs
   2010-2016, 2010-2018, 2010-2020, 2010-2022, 2019-2022) using the exact
   ProbabilityModel from 互补与取证03/P2/budgeted.py, plus 4-outcome
   evaluability vs conditional-direction decomposition.
2. B2: Epoch II zero-evaluability (0/40) root-cause & seasonal-baseline
   diagnostic on UNR GNSS east positions / westward velocity anomalies
   (2010-2026), plus audit of the early-May 2023 Band 7 +0.35 mm/day pulse.
3. B3: Exact per-epoch breakdown for 2026 (n=3 synchronized epochs) so that
   invalid 4,000-draw bootstraps on 3 blocks can be replaced by exact
   epoch-level reporting.
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P2_02 = ROOT / "实测重构02" / "P2"
P2_03 = ROOT / "互补与取证03" / "P2"
P2_07 = ROOT / "双稿大修07" / "P2"
OUT = Path(__file__).resolve().parent / "output" / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(P2_03))
from policy import SOURCES, masks
from budgeted import ProbabilityModel

P_COLS = ["p_minus", "p_undetermined", "p_plus"]
CLASSES = np.array([-1, 0, 1])


def brier_3(df):
    p = df[P_COLS].to_numpy(float)
    t = (df["label"].to_numpy()[:, None] == CLASSES[None, :]).astype(float)
    return ((p - t) ** 2).sum(axis=1)


def run_b1_catalog_break():
    ph = P2_03 / "phase"
    ev = pd.read_csv(ph / "evidence.csv")
    ev26 = pd.read_csv(ph / "evidence_2026.csv")
    y_train = pd.read_csv(ph / "adjudications_train_to_2022.csv")
    y_all = pd.concat([
        pd.read_csv(ph / "adjudications.csv"),
        pd.read_csv(ph / "adjudications_2026.csv"),
    ], ignore_index=True)

    test_2325 = ev[ev.year.between(2023, 2025)].copy().reset_index(drop=True)
    test_2026 = ev26[ev26.year == 2026].copy().reset_index(drop=True)

    # Verify exact reproduction of Table 1 + add 2017-2022 homogeneous post-revision window
    windows = [
        ("2010-2016", 2010, 2016),
        ("2010-2018", 2010, 2018),
        ("2010-2020", 2010, 2020),
        ("2010-2022", 2010, 2022),
        ("2017-2022", 2017, 2022),
        ("2019-2022", 2019, 2022),
    ]

    summary_rows = []
    train_comp_rows = []
    all_preds = []

    for label, lo, hi in windows:
        tr = ev[(ev.year.between(lo, hi)) & (ev.band < 8)].copy().reset_index(drop=True)
        allowed = y_train[y_train.year.between(lo, hi)].copy()
        tr_y = tr[["task", "year", "epoch", "band"]].merge(allowed[["task", "label", "valid"]], on="task", validate="one_to_one")
        train_comp_rows.append(dict(
            window=label,
            n_train=len(tr_y),
            n_valid=int(tr_y["valid"].sum()),
            n_insufficient=int((tr_y["valid"] == 0).sum()),
            n_indeterminate=int(((tr_y["valid"] == 1) & (tr_y["label"] == 0)).sum()),
            n_positive=int((tr_y["label"] == 1).sum()),
            n_contrary=int((tr_y["label"] == -1).sum()),
            valid_rate=float(tr_y["valid"].mean()),
            dir_rate_all=float((tr_y["label"] != 0).mean()),
            dir_rate_valid=float((tr_y.loc[tr_y["valid"] == 1, "label"] != 0).mean()) if tr_y["valid"].sum() else np.nan,
        ))

        model = ProbabilityModel(tr, allowed)
        for release_name, te in [("2023-25", test_2325), ("2026", test_2026)]:
            dec, _ = model.evaluate_p(te, ["bellman3", "fixed"])
            dec = dec[dec.budget == 2].copy()
            dec = dec.merge(y_all[["task", "label", "valid"]], on="task", validate="many_to_one")
            dec["brier"] = brier_3(dec)
            dec["window"] = label
            dec["release"] = release_name
            all_preds.append(dec)

            # Also compute 4-class evaluability & conditional direction decomposition
            # using the exact model kernels on the terminal masks!
            ks = model.kernels(te)
            tr_outcomes = np.select(
                [tr_y["valid"].to_numpy() == 0, tr_y["label"].to_numpy() == -1, tr_y["label"].to_numpy() == 1],
                [0, 1, 3],
                default=2,  # 0=insuff, 1=contrary, 2=evaluable-indet, 3=positive
            )
            oh4 = (tr_outcomes[:, None] == np.arange(4)[None, :]).astype(float)
            base4 = oh4.mean(axis=0)
            valid_base3 = oh4[tr_y["valid"].to_numpy() == 1, 1:].mean(axis=0)

            for meth in ["bellman3", "fixed"]:
                sub = dec[dec.method == meth].reset_index(drop=True)
                p4_list = []
                for idx, r in sub.iterrows():
                    m = int(r["mask"])
                    k = ks[m][idx:idx + 1]
                    if k.sum() < 1e-12:
                        p4 = base4
                    else:
                        p4 = (k @ oh4)[0]
                    p4_list.append(p4)
                p4_arr = np.vstack(p4_list)
                # Check exact 3-class consistency
                p_unres_rebuilt = p4_arr[:, 0] + p4_arr[:, 2]
                max_err = float(np.max(np.abs(p_unres_rebuilt - sub["p_undetermined"].to_numpy())))
                assert max_err < 1e-10, f"4-class mismatch {max_err}"

                p_eval = 1.0 - p4_arr[:, 0]
                brier_eval = float(np.mean((p_eval - sub["valid"].to_numpy(float)) ** 2))

                ev_mask = sub["valid"].to_numpy() == 1
                cond_p3 = np.where(p_eval[:, None] > 1e-12, p4_arr[:, 1:] / np.maximum(p_eval[:, None], 1e-12), valid_base3[None, :])
                t3 = (sub["label"].to_numpy()[:, None] == CLASSES[None, :]).astype(float)
                cond_brier = float(np.mean(((cond_p3[ev_mask] - t3[ev_mask]) ** 2).sum(axis=1))) if ev_mask.any() else np.nan

                summary_rows.append(dict(
                    window=label,
                    release=release_name,
                    method=meth,
                    n_all=len(sub),
                    n_matched=int(ev_mask.sum()),
                    brier_all=float(sub["brier"].mean()),
                    brier_matched=float(sub.loc[ev_mask, "brier"].mean()) if ev_mask.any() else np.nan,
                    brier_evaluability=brier_eval,
                    brier_cond_direction=cond_brier,
                    mean_p_dir=float((sub["p_minus"] + sub["p_plus"]).mean()),
                    mean_p_eval=float(p_eval.mean()),
                ))

    # Also compute paired 2023-25 bootstrap intervals (9 epochs) for 2017-2022 vs 2010-2022 and 2019-2022
    pred_df = pd.concat(all_preds, ignore_index=True)
    bell_2325 = pred_df[(pred_df.release == "2023-25") & (pred_df.method == "bellman3")]
    piv = bell_2325.pivot(index=["task", "epoch"], columns="window", values="brier")
    eps = np.sort(bell_2325.epoch.unique())
    rng = np.random.default_rng(72411)
    boots = rng.integers(len(eps), size=(4000, len(eps)))

    paired_rows = []
    for a, b in [("2010-2022", "2017-2022"), ("2010-2022", "2019-2022"), ("2017-2022", "2019-2022"), ("2010-2016", "2017-2022"), ("2010-2016", "2010-2022")]:
        diff = piv[a] - piv[b]
        by = diff.groupby(level="epoch").agg(["sum", "count"]).reindex(eps)
        reps = by["sum"].to_numpy()[boots].sum(axis=1) / by["count"].to_numpy()[boots].sum(axis=1)
        lo_ci, hi_ci = np.quantile(reps, [0.025, 0.975])
        paired_rows.append(dict(
            comparison=f"{a} minus {b}",
            delta=float(diff.mean()),
            ci_lo=float(lo_ci),
            ci_hi=float(hi_ci),
        ))

    sum_df = pd.DataFrame(summary_rows)
    comp_df = pd.DataFrame(train_comp_rows)
    pair_df = pd.DataFrame(paired_rows)

    # Sanity check against published Table 1
    expected = {
        "2010-2016": (0.09024, 0.26733, 0.001244, 0.000000),
        "2010-2018": (0.08967, 0.26700, 0.001116, 0.001299),
        "2010-2020": (0.08992, 0.26769, 0.001461, 0.003564),
        "2010-2022": (0.08802, 0.26188, 0.001123, 0.002358),
        "2019-2022": (0.08699, 0.25714, 0.000973, 0.002763),
    }
    for w, vals in expected.items():
        r23 = sum_df[(sum_df.window == w) & (sum_df.release == "2023-25") & (sum_df.method == "bellman3")].iloc[0]
        r26 = sum_df[(sum_df.window == w) & (sum_df.release == "2026") & (sum_df.method == "bellman3")].iloc[0]
        assert abs(round(r23.brier_all, 5) - vals[0]) < 1e-5, (w, r23.brier_all, vals[0])
        assert abs(round(r23.brier_matched, 5) - vals[1]) < 1e-5, (w, r23.brier_matched, vals[1])
        assert abs(round(r26.brier_all, 6) - vals[2]) < 1e-6, (w, r26.brier_all, vals[2])
        assert abs(round(r26.brier_matched, 6) - vals[3]) < 1e-6, (w, r26.brier_matched, vals[3])

    sum_df.to_csv(OUT / "history_ablation_2017.csv", index=False)
    comp_df.to_csv(OUT / "training_composition.csv", index=False)
    pair_df.to_csv(OUT / "b1_paired_contrasts.csv", index=False)
    print("=== B1: EXACT REPRODUCTION PASSED! ===")
    print(comp_df.to_string(index=False))
    print("\n=== B1: Bellman3 Budget=2 History Sweep (incl. 2017-2022) ===")
    print(sum_df[sum_df.method == "bellman3"].to_string(index=False))
    print("\n=== B1: Paired Contrasts (2023-25, Bellman3, 9 epochs) ===")
    print(pair_df.to_string(index=False))
    return sum_df, comp_df, pair_df


def run_b2_seasonal_and_may2023():
    # 1. Inspect balance files across ALL years 2010-2026 by epoch season (I, II, III)
    ph = P2_03 / "phase"
    bal = pd.concat([pd.read_csv(ph / "balance.csv"), pd.read_csv(ph / "balance_2026.csv")], ignore_index=True)
    adj = pd.concat([pd.read_csv(ph / "adjudications.csv"), pd.read_csv(ph / "adjudications_2026.csv")], ignore_index=True)
    ev_all = pd.concat([pd.read_csv(ph / "evidence.csv"), pd.read_csv(ph / "evidence_2026.csv")], ignore_index=True)
    adj = adj.merge(ev_all[["task", "season"]], on="task", validate="one_to_one")
    bal = bal.merge(adj[["task", "year", "season", "band", "valid", "label"]], on="task", validate="many_to_one")

    # Summary by period (2010-2022 vs 2023-2026) and season (0=I, 1=II, 2=III)
    adj["era"] = np.where(adj["year"] <= 2022, "2010-2022", "2023-2026")
    season_eval = adj.groupby(["era", "season"]).agg(
        tasks=("valid", "size"),
        evaluable=("valid", "sum"),
        eval_rate=("valid", "mean"),
        positive=("label", lambda s: int((s == 1).sum())),
        contrary=("label", lambda s: int((s == -1).sum())),
    ).reset_index()

    # Check failure reasons in future1 & future2 windows
    fut = bal[bal["period"].isin(["future1", "future2"])].copy()
    fut["era"] = np.where(fut["year"] <= 2022, "2010-2022", "2023-2026")
    fut["has_3pairs"] = fut["pairs"] >= 3
    fut["fail_complete"] = fut["complete"] < 14
    fut["fail_pos_days"] = (fut["accelerating"] + fut["decelerating"]) < 6
    fut_summary = fut.groupby(["era", "season", "period"]).agg(
        n=("pairs", "size"),
        mean_complete=("complete", "mean"),
        mean_acc=("accelerating", "mean"),
        mean_dec=("decelerating", "mean"),
        mean_pairs=("pairs", "mean"),
        frac_zero_acc=("accelerating", lambda s: float((s == 0).mean())),
        frac_zero_dec=("decelerating", lambda s: float((s == 0).mean())),
        frac_3pairs=("has_3pairs", "mean"),
    ).reset_index()

    # 2. Direct GNSS daily velocity seasonality check on features_UNR.pkl (2010-2025) + gnss_2026
    unr = pd.read_pickle(P2_02 / "data" / "features_UNR.pkl")
    unr["date"] = pd.to_datetime(unr["date"])
    unr["doy"] = unr["date"].dt.dayofyear
    unr["year"] = unr["date"].dt.year
    unr["a3"] = unr["v"] - unr.groupby("band")["v"].shift(3)

    # Map calendar DOY into the three test windows of Epochs I, II, III:
    # Epoch starts: I=DOY 16 (W1: 51-71, W2: 79-99), II=DOY 130 (W1: 165-185, W2: 193-213), III=DOY 244 (W1: 279-299, W2: 307-327)
    def assign_win(doy):
        if (51 <= doy <= 71) or (79 <= doy <= 99):
            return "Epoch_I_test"
        if (165 <= doy <= 185) or (193 <= doy <= 213):
            return "Epoch_II_test"
        if (279 <= doy <= 299) or (307 <= doy <= 327):
            return "Epoch_III_test"
        return "other"

    unr["win_group"] = unr["doy"].map(assign_win)
    unr["era"] = np.where(unr["year"] <= 2022, "2010-2022", "2023-2025")
    vel_season = unr[unr["win_group"] != "other"].groupby(["era", "win_group"]).agg(
        days=("v", lambda s: int(s.notna().sum())),
        mean_v=("v", "mean"),
        median_v=("v", "median"),
        frac_v_pos=("v", lambda s: float((s > 0).mean())),
        mean_abs_a3=("a3", lambda s: float(s.abs().mean())),
        median_abs_a3=("a3", lambda s: float(s.abs().median())),
        frac_a3_ge_005=("a3", lambda s: float((s.abs() >= 0.005).mean())),
        mean_y=("y", "mean"),
    ).reset_index()

    # 3. Seasonal harmonic detrending diagnostic (strictly causal: fit annual+semiannual harmonic on 2010-2022 per band, subtract in 2023-2025)
    train_u = unr[unr["year"].between(2010, 2022) & unr["v"].notna()].copy()
    test_u = unr[unr["year"].between(2023, 2025)].copy()
    harm_rows = []
    detrended_parts = []
    for band, gtr in train_u.groupby("band"):
        theta = 2 * np.pi * gtr["doy"].to_numpy() / 365.25
        X_tr = np.column_stack([np.ones(len(theta)), np.cos(theta), np.sin(theta), np.cos(2 * theta), np.sin(2 * theta)])
        beta, _, _, _ = np.linalg.lstsq(X_tr, gtr["v"].to_numpy(), rcond=None)
        amp1 = float(np.hypot(beta[1], beta[2]))
        amp2 = float(np.hypot(beta[3], beta[4]))
        peak_doy = float((np.degrees(np.arctan2(beta[2], beta[1])) % 360) / 360 * 365.25)
        harm_rows.append(dict(band=int(band), mean=float(beta[0]), annual_amp=amp1, semiannual_amp=amp2, annual_peak_doy=peak_doy))

        gte = test_u[test_u["band"] == band].copy()
        th_te = 2 * np.pi * gte["doy"].to_numpy() / 365.25
        X_te = np.column_stack([np.ones(len(th_te)), np.cos(th_te), np.sin(th_te), np.cos(2 * th_te), np.sin(2 * th_te)])
        gte["v_seas"] = X_te @ beta
        gte["v_detrend"] = gte["v"] - gte["v_seas"]
        gte["a3_detrend"] = gte["v_detrend"] - gte["v_detrend"].shift(3)
        detrended_parts.append(gte)

    det_df = pd.concat(detrended_parts, ignore_index=True)
    det_df["prior"] = det_df.groupby("band", sort=False)["y"].transform(lambda s: s.shift(1).rolling(14, min_periods=7).mean())

    # Compare matching yield in 2023-2025 BEFORE vs AFTER removing the 2010-2022 seasonal harmonic!
    from phase import match as phase_match
    orig_eval_by_season = {0: 0, 1: 0, 2: 0}
    det_eval_by_season = {0: 0, 1: 0, 2: 0}
    ev_2325 = pd.read_csv(ph / "evidence.csv")
    ev_2325 = ev_2325[ev_2325.year.between(2023, 2025)].copy()
    for band, q in ev_2325.groupby("band", sort=False):
        gg = det_df[det_df["band"] == band].set_index("date")
        for row in q.to_dict("records"):
            start = pd.Timestamp(row["evidence_end"]) - pd.Timedelta(days=20)
            s_idx = int(row["season"])
            # Original
            w1_o = phase_match(gg.reindex(pd.date_range(start + pd.Timedelta(days=35), periods=21)))
            w2_o = phase_match(gg.reindex(pd.date_range(start + pd.Timedelta(days=63), periods=21)))
            if np.isfinite(w1_o["delta"]) and np.isfinite(w2_o["delta"]):
                orig_eval_by_season[s_idx] += 1
            # Detrended
            gg_d = gg.copy()
            gg_d["v"] = gg_d["v_detrend"]
            gg_d["a3"] = gg_d["a3_detrend"]
            w1_d = phase_match(gg_d.reindex(pd.date_range(start + pd.Timedelta(days=35), periods=21)))
            w2_d = phase_match(gg_d.reindex(pd.date_range(start + pd.Timedelta(days=63), periods=21)))
            if np.isfinite(w1_d["delta"]) and np.isfinite(w2_d["delta"]):
                det_eval_by_season[s_idx] += 1

    # 4. Audit early-May 2023 Band 7 +0.35 mm/day velocity pulse (Fig. 7a)
    b7_spring23 = unr[(unr["band"] == 7) & (unr["date"].between("2023-03-01", "2023-05-25"))][["date", "v", "stations", "y", "grad"]].copy()
    # Also check band 6, 7, 8 around May 1-10, 2023 to see if it's regional GNSS common-mode/seasonal or localized!
    may23_bands = unr[unr["date"].between("2023-04-28", "2023-05-10")].groupby("band").agg(
        max_v=("v", "max"), mean_v=("v", "mean"), max_y=("y", "max"), min_sta=("stations", "min"), max_sta=("stations", "max")
    ).reset_index()

    season_eval.to_csv(OUT / "b2_season_evaluability.csv", index=False)
    fut_summary.to_csv(OUT / "b2_window_failure_modes.csv", index=False)
    vel_season.to_csv(OUT / "seasonal_velocity_bias.csv", index=False)
    pd.DataFrame(harm_rows).to_csv(OUT / "b2_seasonal_harmonics.csv", index=False)
    b7_spring23.to_csv(OUT / "b2_band7_spring2023.csv", index=False)
    may23_bands.to_csv(OUT / "may2023_all_bands.csv", index=False)

    diag_json = dict(
        orig_eval_2023_25_by_season=orig_eval_by_season,
        detrended_eval_2023_25_by_season=det_eval_by_season,
        mean_annual_amp_mm_day=float(np.mean([r["annual_amp"] for r in harm_rows])),
        mean_peak_doy=float(np.mean([r["annual_peak_doy"] for r in harm_rows])),
    )
    (OUT / "b2_diagnostics_summary.json").write_text(json.dumps(diag_json, indent=2), encoding="utf-8")

    print("\n=== B2: Evaluability by Era & Season (0=Epoch I, 1=Epoch II, 2=Epoch III) ===")
    print(season_eval.to_string(index=False))
    print("\n=== B2: Velocity Seasonality in Test Windows ===")
    print(vel_season.to_string(index=False))
    print("\n=== B2: 2023-25 Evaluability BEFORE vs AFTER Causal Seasonal Harmonic Detrending ===")
    print("Original (out of 30/season):", orig_eval_by_season)
    print("Detrended (out of 30/season):", det_eval_by_season)
    print("\n=== B2: Early May 2023 Pulse Across All Bands (2023-04-28 to 2023-05-10) ===")
    print(may23_bands.to_string(index=False))


def run_b3_exact_2026_epochs():
    # Exact per-epoch values for 2026 (n=3 epochs) across Tables 2, 4, 5
    b_ep = pd.read_csv(P2_07 / "paired_results" / "budget_epochs.csv")
    ep26 = b_ep[(b_ep["release"] == "2026") & (b_ep["budget"] == 2)].copy()
    ep26.to_csv(OUT / "b3_2026_budget_epochs.csv", index=False)

    ev_cases = pd.read_csv(P2_07 / "evaluability" / "cases.csv")
    ev26 = ev_cases[ev_cases["release"] == "2026"].copy()
    piv = ev26.pivot(index=["task", "epoch", "valid"], columns="method", values="brier_valid").reset_index()
    piv["diff_eval"] = piv["fixed"] - piv["bellman3"]
    ev26_ep = piv.groupby("epoch").agg(
        n=("diff_eval", "size"),
        n_valid=("valid", "sum"),
        learned_eval=("bellman3", "mean"),
        fixed_eval=("fixed", "mean"),
        diff_eval=("diff_eval", "mean"),
    ).reset_index()
    ev26_ep.to_csv(OUT / "exact_2026_epochs.csv", index=False)

    print("\n=== B3: Exact 2026 Per-Epoch Budget=2 Differences (fixed - learned) ===")
    sub_ep = ep26[(ep26["method"] == "fixed") & (ep26["subset"] == "all")]
    print(sub_ep[["expr", "scenario", "epoch", "n", "comparator_minus_learned"]].to_string(index=False))
    print("\n=== B3: Exact 2026 Per-Epoch Evaluability Brier Loss ===")
    print(ev26_ep.to_string(index=False))


if __name__ == "__main__":
    run_b1_catalog_break()
    run_b2_seasonal_and_may2023()
    run_b3_exact_2026_epochs()
