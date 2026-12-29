"""Verify headline manuscript tables, abstract metrics and sensitivity checks for the Cascadia study."""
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

    # 2. Causal harmonic deseasonalization & direction-only RL retraining (Section 3.4 & Fig. 4a-b)
    ds = pd.read_csv(DIAG / "deseasonalized_and_direction_rl.csv").set_index(["archive", "objective", "release"])
    assert abs(ds.loc[("original_180d", "composite", "2023-25"), "delta_eval"] - 0.04264) < 1e-4
    assert abs(ds.loc[("original_180d", "composite", "2026"), "delta_eval"] - 0.03318) < 1e-4
    assert abs(ds.loc[("causal_harmonic_deseason", "composite", "2023-25"), "delta_eval"] - (-0.08968)) < 1e-4
    assert abs(ds.loc[("causal_harmonic_deseason", "composite", "2026"), "delta_eval"] - (-0.01202)) < 1e-4
    assert abs(ds.loc[("original_180d", "decoupled_direction", "2023-25"), "bellman_cond_dir"] - 0.27190) < 1e-4
    assert abs(ds.loc[("causal_harmonic_deseason", "decoupled_direction", "2023-25"), "bellman_cond_dir"] - 0.43458) < 1e-4

    # 3. Neighbour-count sensitivity sweep k in {10, 18, 30} (Section 3.4 & Fig. 4c)
    kn = pd.read_csv(DIAG / "knn_neighbour_sensitivity.csv").set_index(["k_nn", "release"])
    assert abs(kn.loc[(10, "2023-25"), "delta_eval"] - 0.02105) < 1e-4
    assert abs(kn.loc[(18, "2023-25"), "delta_eval"] - 0.04264) < 1e-4
    assert abs(kn.loc[(30, "2023-25"), "delta_eval"] - 0.01992) < 1e-4
    for k in (10, 18, 30):
        assert kn.loc[(k, "2023-25"), "cond_ci_lo"] < 0 < kn.loc[(k, "2023-25"), "cond_ci_hi"]

    # 4. May 2023 10-band common-mode velocity pulse (Section 3.5 & Fig. 5a)
    m23 = pd.read_csv(DIAG / "may2023_all_bands.csv")
    assert len(m23) == 10 and m23["max_v"].min() > 0.30 and m23["max_v"].max() < 0.41

    print("Cascadia supplementary checks passed.")


if __name__ == "__main__":
    check()
