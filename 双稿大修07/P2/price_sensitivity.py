"""Post hoc terminal-loss and request-price sensitivity; all six settings reported.

Only the primary matched-phase target is used. Fixed subsets and learned values
are refit on the earlier interior archive for each assumed utility. No winning
price setting is selected. A supported call requires the same frozen later
adjudication as the original experiment.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from paired_replay import OUTPUT, read_target, take_three, label_and_score, optional_summaries, compare_native, save
import policy


def main():
    OUTPUT.mkdir(exist_ok=True)
    train, truth_train, test, _, truth_test, refs = read_target("phase_matched")
    original_price, original_penalty = policy.COST, policy.WRONG
    cases = []
    try:
        for scenario in ["native", "train_query_three"]:
            training = train if scenario == "native" else take_three(train)
            held = test if scenario == "native" else take_three(test)
            for penalty in [.60, .20]:
                for price in [.025, .005, 0.]:
                    policy.WRONG, policy.COST = penalty, price
                    mod = policy.Model(training, truth_train)
                    choices, _ = mod.evaluate(held, ["bellman3","fixed"])
                    if scenario == "native" and penalty == .6 and price == .025:
                        locked = refs["optional"].query("method in ['bellman3','fixed']")
                        compare_native("optional", choices, locked)
                    choices["scenario"] = scenario
                    chosen = label_and_score(choices,truth_test,optional=True)
                    chosen["assumed_wrong_penalty"] = penalty
                    chosen["assumed_request_price"] = price
                    chosen["realized_utility"] = (chosen.supported.astype(float)
                        - penalty * (chosen.submitted & ~chosen.supported).astype(float)
                        - price * chosen.cost)
                    cases.append(chosen)
    finally:
        policy.COST, policy.WRONG = original_price, original_penalty
    cases = pd.concat(cases,ignore_index=True)
    save(cases,"price_cases")
    out = []
    for (penalty, price),g in cases.groupby(["assumed_wrong_penalty","assumed_request_price"]):
        values = optional_summaries(g)
        cols=["expr","scenario","release","method"]
        measured = g.groupby(cols,as_index=False).realized_utility.mean()
        v=values.merge(measured,on=cols,validate="one_to_one")
        v["assumed_wrong_penalty"],v["assumed_request_price"] = penalty,price
        out.append(v)
    answer=pd.concat(out,ignore_index=True)
    assert len(answer)==48
    save(answer,"price_summary")
    print(answer.query("scenario=='native'")[["release","method","assumed_wrong_penalty","assumed_request_price","actual_requests","submissions","confirmed"]].to_string(index=False))


if __name__ == "__main__":
    main()
