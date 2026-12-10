"""Paired, post hoc archive replays for the Cascadia revision.

Inputs are the fixed evidence, 2010–2022 training adjudications, held labels and
reference trajectories in release 03. The outcome is joined after prediction.
The native four-source pass must reproduce the locked decisions in both releases.
"""
from pathlib import Path
import os
import sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True
import hashlib
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "互补与取证03" / "P2"
OUTPUT = HERE / "paired_results"
sys.path.insert(0, str(ARCHIVE))
from policy import Model, RULES, SOURCES, masks
from budgeted import ProbabilityModel

P_METHODS = ["bellman3", "bellman2", "myopic", "fixed", "reset", "no_query"]
TARGETS = ["phase_matched", "anchor", "open"]
P_COLS = ["p_minus", "p_undetermined", "p_plus"]
TRAIN_END = 2022
SEED = 72411


def take_three(evidence):
    copy = evidence.copy()
    copy["ok_alternate"] = 0
    for stat in ["mean", "sd", "change"]:
        copy["alternate_" + stat] = np.nan
    return copy


def save(frame, name):
    frame.to_csv(OUTPUT / (name + ".csv"), index=False, float_format="%.12g")


def read_target(expr):
    folder = ARCHIVE / "phase" if expr == "phase_matched" else ARCHIVE
    def read(stem):
        frame = pd.read_csv(folder / (stem + ".csv"))
        return frame.loc[frame.expr == expr].copy() if "expr" in frame else frame
    evidence = read("evidence")
    following = read("evidence_2026")
    training = evidence.loc[(evidence.band < 8) & (evidence.year <= TRAIN_END)]
    tests = pd.concat([evidence.loc[evidence.year.between(2023, 2025)], following], ignore_index=True)
    tests = tests.reset_index(drop=True)
    assert len(training) == 312 and tests.task.is_unique and len(tests) == 120
    refs = {}
    for kind, stem in [("budget", "budgeted_decisions"), ("optional", "decisions")]:
        a = pd.concat([read(stem), read(stem + "_2026")], ignore_index=True)
        refs[kind] = a.loc[a.group == "primary"].copy()
    truth = pd.concat([read("adjudications"), read("adjudications_2026")], ignore_index=True)
    truth = truth.loc[truth.task.isin(tests.task)]
    assert truth.task.is_unique and len(truth) == len(tests)
    return training, read("adjudications_train_to_2022"), tests, evidence, truth, refs


def compare_native(kind, calculated, reference):
    keys = ["task", "method"] + (["budget"] if kind == "budget" else [])
    joined = calculated.merge(reference, on=keys, validate="one_to_one", suffixes=("", "_03"))
    assert len(joined) == len(calculated) == len(reference)
    for col in ["mask", "cost", "sequence"] + (["decision"] if kind == "optional" else P_COLS):
        a, b = joined[col], joined[col + "_03"]
        if col == "sequence":
            assert np.array_equal(a.fillna(""), b.fillna(""))
        else:
            assert np.allclose(a, b, rtol=1e-10, atol=1e-11), (kind, col)


def conditional_branch(model, tests, pool, traces):
    """Hold the first request fixed and change only the summary fed to the chooser.

    Donors need the same exact latitude band, epoch-of-year and availability
    mask. Choose the most recent earlier year with the required finite channel
    summary without looking at donor or recipient adjudication. The alternate
    route is valued entirely on the recipient's actual archive measurements.
    """
    first = traces.query("method=='bellman3' and budget==2 and step==1")
    first = first.set_index("task").reindex(tests.task)
    assert first.index.is_unique
    real = tests.reset_index(drop=True)
    counter = real.copy()
    pool = pool.copy()
    pool["availability"] = masks(pool)
    availability = masks(real)
    donors = {}
    for i, row in real.iterrows():
        base = first.iloc[i]
        if pd.isna(base["mask"]) or int(base["mask"]).bit_count() != 1 or base.action == "report":
            continue
        initial = int(base["mask"]).bit_length() - 1
        cols = [SOURCES[initial] + "_" + stat for stat in ["mean", "sd", "change"]]
        candidates = pool.loc[(pool.band == row.band) & (pool.season == row.season)
                              & (pool.year < row.year) & (pool.availability == availability[i])]
        candidates = candidates.dropna(subset=cols)
        if candidates.empty:
            continue
        donor = candidates.sort_values(["year", "task"]).iloc[-1]
        delta_days = (pd.Timestamp(row.evidence_end).date() - pd.Timestamp(donor.evidence_end).date()).days
        assert delta_days > 20
        counter.loc[i, cols] = donor[cols].to_numpy(dtype=float)
        donors[i] = donor
    ks = model.kernels(real)
    cf_ks = model.kernels(counter)
    order = model.best_order(2)
    rows = []
    for i, row in real.iterrows():
        base = first.iloc[i]
        out = dict(task=row.task, epoch=row.epoch, band=row.band, year=row.year, expr=row.expr,
                   eligible=False, reason="no matched earlier donor", coverage_mask=int(availability[i]))
        if pd.isna(base["mask"]) or base.action == "report":
            out["reason"] = "fewer than two requests"
        if i not in donors:
            rows.append(out)
            continue
        donor = donors[i]
        m = int(base["mask"])
        av = np.array([availability[i]])
        def next_choice(k):
            q = model.action_values(m, 1, k[m][i:i+1], av)[0]
            if np.isfinite(q).any():
                return int(np.argmax(q))
            return next(j for j in order if not (m & (1 << j)) and av[0] & (1 << j))
        action, other = next_choice(ks), next_choice(cf_ks)
        assert SOURCES[action] == base.action
        assert not (m & (1 << other)) and (availability[i] & (1 << other))
        out.update(eligible=True, reason="paired", donor=donor.task, donor_year=int(donor.year),
                   first_source=SOURCES[m.bit_length()-1], observed_action=SOURCES[action],
                   alternative_action=SOURCES[other], changed=int(action != other))
        for prefix, choice in [("observed", action), ("alternative", other)]:
            final_mask = m | (1 << choice)
            p = model.probs(ks[final_mask][i:i+1])[0]
            out.update(dict(zip([prefix + "_" + s for s in P_COLS], p)))
        rows.append(out)
    return pd.DataFrame(rows)


def paired_interval(frame, col):
    group = frame.groupby("epoch")[col].agg(["sum", "count"])
    if len(group) < 2:
        return (np.nan, np.nan)
    ids = np.random.default_rng(SEED).integers(0, len(group), (4000, len(group)))
    result = group["sum"].to_numpy()[ids].sum(axis=1) / group["count"].to_numpy()[ids].sum(axis=1)
    return tuple(np.quantile(result, [0.025, 0.975]))


def label_and_score(frame, truth, optional=False):
    y = truth[["task", "valid", "label", "block1", "block2"]]
    f = frame.merge(y, on="task", validate="many_to_one")
    assert len(f) == len(frame)
    f["release"] = np.where(f.year == 2026, "2026", "2023-25")
    f["outcome"] = np.select([f.valid == 0, f.label > 0, f.label < 0],
                             ["insufficient", "positive", "reverse"], default="indeterminate")
    if optional:
        f["submitted"] = f.decision != 0
        f["supported"] = f.submitted & (f.valid == 1) & (f.decision == f.label)
        f["contradicted"] = f.submitted & (f.valid == 1) & (f.decision == -f.label)
        f["unresolved_submission"] = f.submitted & (f.outcome == "indeterminate")
        f["insufficient_submission"] = f.submitted & (f.valid == 0)
        f["capped_cost"] = np.where(f.supported, f.cost, 3)
        assert np.all(f.submitted.astype(int) == f[["supported", "contradicted", "unresolved_submission", "insufficient_submission"]].sum(axis=1))
    else:
        prob = f[P_COLS].to_numpy()
        target = f.label.to_numpy()[:, None] == np.array([-1, 0, 1])
        assert np.allclose(prob.sum(axis=1), 1) and np.all(prob >= 0)
        f["brier"] = ((prob-target)**2).sum(axis=1)
    return f


def budget_summaries(data):
    out, epochs = [], []
    for keys, g in data.groupby(["expr", "scenario", "release", "budget"]):
        ref = g.loc[g.method == "bellman3", ["task", "brier", "cost"]].rename(
            columns={"brier":"learned_loss", "cost":"learned_cost"})
        g = g.merge(ref, on="task", validate="many_to_one")
        g["difference"] = g.brier - g.learned_loss
        for method, cases in g.groupby("method"):
            for subset, s in [("all", cases), ("evaluable", cases.loc[cases.valid == 1])]:
                if s.empty:
                    continue
                count_equal = int((s.cost == s.learned_cost).sum())
                base = dict(zip(["expr", "scenario", "release", "budget"],keys),
                            method=method, subset=subset)
                lo, hi = paired_interval(s, "difference")
                out.append(dict(**base, n=len(s), epochs=s.epoch.nunique(),
                                requests=s.cost.sum(), matched_cost_n=count_equal,
                                mean_brier=s.brier.mean(), comparator_minus_learned=s.difference.mean(),
                                paired_lo=lo, paired_hi=hi))
                for epoch, v in s.groupby("epoch"):
                    epochs.append(dict(**base, epoch=epoch, n=len(v), requests=v.cost.sum(),
                                       mean_brier=v.brier.mean(), comparator_minus_learned=v.difference.mean()))
    return pd.DataFrame(out), pd.DataFrame(epochs)


def optional_summaries(data, by_epoch=False):
    out = []
    keys = ["expr", "scenario", "release", "method"] + (["epoch"] if by_epoch else [])
    for key, f in data.groupby(keys):
        out.append(dict(zip(keys, key), n=len(f), epochs=f.epoch.nunique(), actual_requests=f.cost.sum(),
                        submissions=f.submitted.sum(), confirmed=f.supported.sum(),
                        reversed=f.contradicted.sum(), indeterminate_submitted=f.unresolved_submission.sum(),
                        insufficient_submitted=f.insufficient_submission.sum(), capped_mean=f.capped_cost.mean(),
                        conditional_mean_requests=f.loc[f.supported, "cost"].mean()))
    return pd.DataFrame(out)


def donor_summaries(data):
    out = []
    for key, g in data.groupby(["expr", "scenario", "release"]):
        for sub, s in [("all",g), ("evaluable",g.loc[g.valid==1])]:
            e = s.loc[s.eligible].copy()
            lo, hi = paired_interval(e, "route_delta") if len(e) else (np.nan, np.nan)
            changed = e.loc[e.changed == 1]
            out.append(dict(zip(["expr", "scenario", "release"],key), subset=sub,
                            n=len(s), available_pairs=len(e), eligible_epochs=e.epoch.nunique(),
                            changed=len(changed), improved=int((e.route_delta > 1e-12).sum()),
                            worsened=int((e.route_delta < -1e-12).sum()), ties=int((e.route_delta.abs()<=1e-12).sum()),
                            alternate_minus_observed=e.route_delta.mean(), paired_lo=lo, paired_hi=hi,
                            changed_mean_delta=changed.route_delta.mean()))
    return pd.DataFrame(out)


def main():
    OUTPUT.mkdir(exist_ok=True)
    budget_rows, optional_rows, donor_rows = [], [], []
    for expr in TARGETS:
        train, training_labels, test, pool, truth, refs = read_target(expr)
        common_train, common_test, common_pool = map(take_three, [train, test, pool])
        for name, train_frame, test_frame, donor_pool in [
                ("native", train, test, pool), ("query_three", train, common_test, common_pool),
                ("train_query_three", common_train, common_test, common_pool)]:
            print(expr, name, flush=True)
            pm = ProbabilityModel(train_frame, training_labels)
            om = Model(train_frame, training_labels)
            b, traces = pm.evaluate_p(test_frame, P_METHODS)
            o, _ = om.evaluate(test_frame, RULES)
            if name == "native":
                compare_native("budget", b, refs["budget"])
                compare_native("optional", o, refs["optional"])
            else:
                assert not (b["mask"] & 8).any() and not (o["mask"] & 8).any()
            swap = conditional_branch(pm, test_frame, donor_pool, traces)
            # Actual receiver forecasts after the two-step replay must reproduce
            # the unmodified budgeted decisions.
            both = swap.loc[swap.eligible].merge(b.query("method=='bellman3' and budget==2"), on="task")
            for col in P_COLS:
                assert np.allclose(both["observed_"+col], both[col])
            baseline = b.loc[b.method == "no_query"].copy()
            baseline["method"] = "always_indeterminate"
            baseline[P_COLS] = [0., 1., 0.]
            b = pd.concat([b, baseline], ignore_index=True)
            b["scenario"] = name
            o["scenario"] = name
            budget_rows.append(label_and_score(b, truth))
            optional_rows.append(label_and_score(o, truth, optional=True))
            swap = swap.merge(truth[["task","label","valid"]], on="task",validate="one_to_one")
            swap["release"] = np.where(swap.year == 2026, "2026","2023-25")
            for prefix in ["observed", "alternative"]:
                p = swap[[prefix+"_"+c for c in P_COLS]].to_numpy()
                swap[prefix+"_brier"] = ((p - (swap.label.to_numpy()[:,None] == np.array([-1,0,1])))**2).sum(axis=1)
            swap["route_delta"] = swap.alternative_brier - swap.observed_brier
            swap["scenario"] = name
            donor_rows.append(swap)
    b = pd.concat(budget_rows, ignore_index=True)
    o = pd.concat(optional_rows, ignore_index=True)
    s = pd.concat(donor_rows, ignore_index=True)
    assert not b.duplicated(["scenario","task","method","budget"]).any()
    assert not o.duplicated(["scenario","task","method"]).any()
    native = b.query("scenario=='native' and release=='2026'")
    query3 = b.query("scenario=='query_three' and release=='2026'")
    np.testing.assert_allclose(native.brier,query3.brier)
    summaries, epochs = budget_summaries(b)
    save(b, "budget_cases");save(summaries, "budget_summary");save(epochs,"budget_epochs")
    save(o, "optional_cases");save(optional_summaries(o), "optional_summary")
    save(optional_summaries(o, True), "optional_epochs")
    save(s, "branch_cases");save(donor_summaries(s), "branch_summary")
    label_cases = b.query("scenario=='native' and budget==2 and method=='fixed'")
    distribution = label_cases.groupby(["expr","release","epoch","outcome"]).size().unstack(fill_value=0).reset_index()
    save(distribution, "outcome_epochs")
    inputs = {}
    for root in (ARCHIVE, ARCHIVE/"phase"):
        for name in ["evidence","evidence_2026","adjudications_train_to_2022","adjudications","adjudications_2026",
                     "budgeted_decisions","budgeted_decisions_2026","decisions","decisions_2026",
                     "scored_budgeted","scored_budgeted_2026"]:
            f=root/(name+".csv")
            inputs[str(f.relative_to(ARCHIVE)).replace(chr(92),"/")]=hashlib.sha256(f.read_bytes()).hexdigest()
    for name in ["prepare.py","policy.py","budgeted.py"]:
        inputs[name]=hashlib.sha256((ARCHIVE/name).read_bytes()).hexdigest()
    (OUTPUT/"input_sha256.json").write_text(json.dumps(inputs,indent=2),encoding="utf8")
    print("Native predictions matched the primary 03 trajectories for every target, method, budget and evaluation period.")


if __name__ == "__main__":
    main()
