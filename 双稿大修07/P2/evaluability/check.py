"""Score evaluability and the subsequent conditional direction separately on frozen query routes."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCHIVE = ROOT / "互补与取证03/P2/phase"
sys.path.insert(0, str(HERE.parent))
from paired_replay import ProbabilityModel, take_three

CLASSES = np.array([-1, 0, 1])
METHODS = ("bellman3", "fixed", "historical_rate")


def load_inputs():
    history = take_three(pd.read_csv(ARCHIVE/"evidence.csv"))
    train = history.loc[(history.band<8) & (history.year<=2022)].reset_index(drop=True)
    train_labels = pd.read_csv(ARCHIVE/"adjudications_train_to_2022.csv").set_index("task").loc[train.task]
    assert len(train)==312 and train_labels.index.is_unique
    early = pd.concat([history.loc[history.year.between(2023,2025)],
                       take_three(pd.read_csv(ARCHIVE/"evidence_2026.csv"))],ignore_index=True)
    decisions = pd.read_csv(HERE.parent/"paired_results/budget_cases.csv")
    used = decisions.loc[(decisions.scenario=="train_query_three") & (decisions.budget==2) &
                         (decisions.expr=="phase_matched") & decisions.method.isin(METHODS[:2])]
    # At forecast time use each case's terminal mask only. The stored probabilities
    # are used for an equality check after computing the four outcome probabilities.
    return train,train_labels,early,used


def forecast():
    train,truth,early,used=load_inputs()
    model = ProbabilityModel(train,truth.reset_index())
    kernels = model.kernels(early)
    y = truth.label.to_numpy()
    valid = truth.valid.to_numpy(dtype=bool)
    assert (y[~valid]==0).all()
    valid_by_class = ((y[:,None]==CLASSES) & valid[:,None]).astype(float)
    prior = valid_by_class.mean(axis=0)
    conditional_prior = prior / prior.sum()
    rows=[]
    for method in METHODS:
        if method=="historical_rate":
            masks = np.full(len(early),-1)
        else:
            choices = used.loc[used.method==method].set_index("task").loc[early.task]
            masks = choices["mask"].to_numpy()
        for i,mask in enumerate(masks):
            probs = prior.copy()
            if mask>=0:
                w=kernels[mask][i]
                if w.sum()>0:
                    probs=w @ valid_by_class
            p_valid = probs.sum()
            no_valid = p_valid<=1e-12
            conditional = conditional_prior if no_valid else probs/p_valid
            collapsed = probs.copy()
            collapsed[1] += 1-p_valid
            if mask>=0:
                reference = choices.iloc[i][["p_minus","p_undetermined","p_plus"]].to_numpy(float)
                np.testing.assert_allclose(collapsed,reference,rtol=0,atol=1e-11)
            rows.append((early.task[i],method,int(mask),p_valid,*conditional,no_valid))
    return pd.DataFrame(rows,columns=["task","method","mask","p_valid","c_minus","c_zero","c_plus","used_conditional_prior"])


def paired_intervals(frame,score):
    wide=frame.pivot(index=["epoch","task"],columns="method",values=score)
    paired=(wide["fixed"]-wide["bellman3"]).groupby(level=0).agg(["sum","count"])
    if len(paired)<2:
        return np.nan,np.nan
    rng=np.random.default_rng(18037)
    draw=rng.integers(0,len(paired),(4000,len(paired)))
    deltas=paired["sum"].to_numpy()[draw].sum(axis=1)/paired["count"].to_numpy()[draw].sum(axis=1)
    return tuple(np.quantile(deltas,[.025,.975]))


def main():
    pred=forecast()
    labels=pd.concat([pd.read_csv(ARCHIVE/f) for f in ("adjudications.csv","adjudications_2026.csv")])
    cases=pred.merge(labels[["task","year","epoch","valid","label"]],on="task",validate="many_to_one")
    assert len(cases)==360
    cases["release"]=np.where(cases.year==2026,"2026","2023-25")
    cases["brier_valid"]=(cases.valid-cases.p_valid)**2
    onehot=cases.label.to_numpy()[:,None]==CLASSES
    score=((cases[["c_minus","c_zero","c_plus"]].to_numpy()-onehot)**2).sum(axis=1)
    cases["brier_direction_if_valid"]=np.where(cases.valid,score,np.nan)
    cases.to_csv(HERE/"cases.csv",index=False,float_format="%.12g")
    results=[]
    for period,d in cases.groupby("release"):
        for score in ("brier_valid","brier_direction_if_valid"):
            s=d.dropna(subset=[score])
            per=s.groupby("method")[score].mean()
            lo,hi=paired_intervals(s,score)
            results.append(dict(period=period,score=score,tasks=s.task.nunique(),blocks=s.epoch.nunique(),
                                learned=per.bellman3,fixed=per.fixed,historical_rate=per.historical_rate,
                                fixed_minus_learned=per.fixed-per.bellman3,lo=lo,hi=hi,
                                learned_conditional_fallback=int(s.loc[s.method=="bellman3","used_conditional_prior"].sum())))
    out=pd.DataFrame(results)
    out.to_csv(HERE/"summary.csv",index=False,float_format="%.12g")
    print(out.to_string(index=False))

if __name__=="__main__":
    main()
