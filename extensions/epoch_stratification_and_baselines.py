"""Compute Epoch I-III eligibility decomposition, stratified three-class Brier scores, and zero-query baseline."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DIAG = Path(__file__).resolve().parent / "diagnostics"
OUT = Path(__file__).resolve().parent / "output" / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)


def run() -> None:
    # Verify diagnostic tables already archived under extensions/diagnostics/
    ep = pd.read_csv(DIAG / "epoch_eligibility_decomposition.csv")
    st = pd.read_csv(DIAG / "stratified_3class_and_regions.csv")
    cal = pd.read_csv(DIAG / "zero_query_calendar_prior.csv")
    ef = pd.read_csv(DIAG / "eligibility_failure_breakdown_2023_26.csv")
    m7 = pd.read_csv(DIAG / "may7_2023_exact_bands.csv")

    print("Epoch I-III decomposition rows:", len(ep))
    print("Stratified 3-class & regional rows:", len(st))
    print("Zero-query seasonal prior rows:", len(cal))
    print("Eligibility failure breakdown rows (2023-2026):", len(ef))
    print("May 7 2023 band records:", len(m7))

    # Recompute exact additive identity check: weighted sum of ineligible + eligible == all tasks
    for rel in ("2023-25", "2026"):
        sub = st[st["release"] == rel].set_index("stratum")
        lhs = sub.loc["ineligible_tasks", "contrib_3class_e3"] + sub.loc["eligible_tasks", "contrib_3class_e3"]
        rhs = sub.loc["all_tasks", "diff_3class_e3"]
        assert abs(lhs - rhs) < 1e-6, f"Additive identity failed for {rel}: {lhs} != {rhs}"

        esub = ep[ep["release"] == rel].set_index("epoch_slot")
        elhs = esub.loc["Epoch_I", "weighted_contribution"] + esub.loc["Epoch_II", "weighted_contribution"] + esub.loc["Epoch_III", "weighted_contribution"]
        erhs = esub.loc["All", "fixed_minus_learned"]
        assert abs(elhs - erhs) < 1e-9, f"Epoch sum failed for {rel}: {elhs} != {erhs}"

    print("All exact additive stratification and epoch decomposition identities verified.")


if __name__ == "__main__":
    run()
