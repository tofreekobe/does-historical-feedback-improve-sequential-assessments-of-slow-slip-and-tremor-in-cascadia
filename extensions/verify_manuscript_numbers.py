"""Verify headline manuscript tables, abstract metrics and diagnostic checks for the Cascadia study."""
from pathlib import Path
import pandas as pd

DIAG = Path(__file__).resolve().parent / "diagnostics"


def check():
    # 1. Six training histories including the post-2017 reprocessed window (Table 1 & Fig. 3a)
    h = pd.read_csv(DIAG / "history_ablation_2017.csv")
    hb = h[(h["release"] == "2023-25") & (h["method"] == "bellman3")].set_index("window")
    assert abs(hb.loc["2010-2016", "brier_all"] - 0.09024) < 1e-4
    assert abs(hb.loc["2010-2022", "brier_all"] - 0.08802) < 1e-4
    assert abs(hb.loc["2017-2022", "brier_all"] - 0.08737) < 1e-4
    assert abs(hb.loc["2017-2022", "brier_evaluability"] - 0.15857) < 1e-4
    assert abs(hb.loc["2019-2022", "brier_all"] - 0.08699) < 1e-4

    # 2. Multinomial logistic-regression estimator reversal (Section 3.1)
    lg = pd.read_csv(DIAG / "logistic_estimator_check.csv")
    lg_u = lg[(lg["support"] == "unconditional") & (lg["method"] == "logit")].set_index(["release", "history"])
    assert abs(lg_u.loc[("2023-25", "full"), "brier"] - 0.0968) < 1e-3
    assert abs(lg_u.loc[("2023-25", "recent4"), "brier"] - 0.1107) < 1e-3
    assert abs(lg_u.loc[("2026", "full"), "brier"] - 0.0223) < 1e-3
    assert abs(lg_u.loc[("2026", "recent4"), "brier"] - 0.0040) < 1e-3

    # 3. Direct Epoch I/II/III eligibility decomposition (Table 4 & Fig. 3c)
    ep = pd.read_csv(DIAG / "epoch_eligibility_decomposition.csv").set_index(["release", "epoch_slot"])
    assert abs(ep.loc[("2023-25", "Epoch_I"), "fixed_minus_learned"] - 0.06924) < 1e-4
    assert abs(ep.loc[("2023-25", "Epoch_II"), "fixed_minus_learned"] - 0.0) < 1e-6
    assert abs(ep.loc[("2023-25", "Epoch_III"), "fixed_minus_learned"] - 0.05869) < 1e-4
    assert abs(ep.loc[("2023-25", "All"), "fixed_minus_learned"] - 0.04264) < 1e-4
    assert abs(ep.loc[("2026", "Epoch_II"), "fixed_minus_learned"] - 0.0) < 1e-6
    assert abs(ep.loc[("2026", "All"), "fixed_minus_learned"] - 0.03318) < 1e-4

    # 4. Exact additive 3-class stratification & regional split (Table 4 & Fig. 4d)
    st = pd.read_csv(DIAG / "stratified_3class_and_regions.csv").set_index(["release", "stratum"])
    assert abs(st.loc[("2023-25", "all_tasks"), "diff_3class_e3"] - 0.165) < 0.002
    assert abs(st.loc[("2023-25", "ineligible_tasks"), "diff_3class_e3"] - 0.476) < 0.002
    assert abs(st.loc[("2023-25", "eligible_tasks"), "diff_3class_e3"] - (-0.459)) < 0.002
    assert abs(st.loc[("2026", "ineligible_tasks"), "diff_3class_e3"] - 0.612) < 0.002
    assert abs(st.loc[("2026", "eligible_tasks"), "diff_3class_e3"] - (-1.146)) < 0.002

    # 5. Zero-query seasonal-epoch prior baseline (Table 4 & Fig. 3c)
    cal = pd.read_csv(DIAG / "zero_query_calendar_prior.csv").set_index("release")
    assert abs(cal.loc["2023-25", "calendar_prior_brier"] - 0.14901) < 1e-4
    assert abs(cal.loc["2023-25", "learned_brier"] - 0.18271) < 1e-4
    assert abs(cal.loc["2023-25", "fixed_brier"] - 0.22535) < 1e-4
    assert abs(cal.loc["2026", "calendar_prior_brier"] - 0.10030) < 1e-4

    # 6. Eligibility failure breakdown across 2023-2025 (90) and 2026 (30) (Section 3.2)
    ef = pd.read_csv(DIAG / "eligibility_failure_breakdown_2023_26.csv")
    c23 = ef[ef["release"] == "2023-25"]["reason"].value_counts().to_dict()
    assert c23["eligible_both_windows"] == 30
    assert c23["incomplete_days_lt14"] == 6
    assert c23["no_positive_v_acc_or_dec_days"] + c23["fewer_than_3_pos_v_days_one_side"] == 49
    assert c23["caliper_overlap_lt3_pairs"] == 5
    c26 = ef[ef["release"] == "2026"]["reason"].value_counts().to_dict()
    assert c26["eligible_both_windows"] == 8
    assert c26["incomplete_days_lt14"] == 10
    assert c26["no_positive_v_acc_or_dec_days"] + c26["fewer_than_3_pos_v_days_one_side"] == 12

    # 7. Harmonic detrending & direction-only RL retraining (Section 3.4 & Fig. 4a-b)
    ds = pd.read_csv(DIAG / "deseasonalized_and_direction_rl.csv").set_index(["archive", "objective", "release"])
    assert abs(ds.loc[("original_180d", "composite", "2023-25"), "delta_eval"] - 0.04264) < 1e-4
    assert abs(ds.loc[("causal_harmonic_deseason", "composite", "2023-25"), "delta_eval"] - (-0.08968)) < 1e-4
    assert abs(ds.loc[("original_180d", "decoupled_direction", "2023-25"), "bellman_cond_dir"] - 0.27190) < 1e-4
    assert abs(ds.loc[("original_180d", "decoupled_direction", "2023-25"), "fixed_cond_dir"] - 0.32266) < 1e-4

    # 8. Neighbour-count sensitivity sweep k in {10, 18, 30} (Section 3.4 & Fig. 4c)
    kn = pd.read_csv(DIAG / "knn_neighbour_sensitivity.csv").set_index(["k_nn", "release"])
    assert abs(kn.loc[(10, "2023-25"), "delta_eval"] - 0.02105) < 1e-4
    assert abs(kn.loc[(18, "2023-25"), "delta_eval"] - 0.04264) < 1e-4
    assert abs(kn.loc[(30, "2023-25"), "delta_eval"] - 0.01992) < 1e-4
    for k in (10, 18, 30):
        assert kn.loc[(k, "2023-25"), "cond_ci_lo"] < 0 < kn.loc[(k, "2023-25"), "cond_ci_hi"]

    # 9. Exact 7 May 2023 ten-band pulse & tremor counts (Section 3.5 & Fig. 5a)
    m7 = pd.read_csv(DIAG / "may7_2023_exact_bands.csv").set_index("band")
    assert len(m7) == 10 and int((m7["half_hours_of_48"] == 0).sum()) == 7
    assert int(m7.loc[7, "half_hours_of_48"]) == 0
    assert int(m7.loc[3, "half_hours_of_48"]) == 6
    assert int(m7.loc[4, "half_hours_of_48"]) == 2
    assert int(m7.loc[9, "half_hours_of_48"]) == 6

    print("Cascadia supplementary checks passed.")


if __name__ == "__main__":
    check()
