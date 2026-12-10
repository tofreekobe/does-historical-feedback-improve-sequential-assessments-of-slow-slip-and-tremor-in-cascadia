"""Release future archive evidence only after both policy and trajectory locks exist."""
import argparse,json
import numpy as np
import pandas as pd
from prepare import P,digest
RNG=72411
def ci_by_epoch(frame,metric):
    groups=frame.groupby('epoch')[metric].agg(['sum','count'])
    if len(groups)<2:return (np.nan,np.nan)
    idx=np.random.default_rng(RNG).integers(0,len(groups),(4000,len(groups)))
    bootstrap=groups['sum'].to_numpy()[idx].sum(1)/groups['count'].to_numpy()[idx].sum(1)
    return np.quantile(bootstrap,[.025,.975]).tolist()
def stratify(df):
    for name,f in [('all',df),('interior',df[df.band<8]),('north',df[df.band>=8])]:
        if len(f):yield name,f
def score(extra=False):
    suf='_2026' if extra else ''
    locked=json.loads((P/('decisions'+suf+'.lock.json')).read_text());assert locked['decisions']==digest(P/('decisions'+suf+'.csv')) and locked['traces']==digest(P/('traces'+suf+'.csv'))
    lock=json.loads((P/('budgeted'+suf+'.lock.json')).read_text());assert all(digest(P/k)==v for k,v in lock.items())
    y=pd.read_csv(P/('adjudications'+suf+'.csv'))
    key=['task','label','valid','block1','block2']
    op=pd.read_csv(P/('decisions'+suf+'.csv')).merge(y[key],on='task',validate='many_to_one')
    op['commit']=op.decision.ne(0);op['success']=op.commit & op.decision.eq(op.label)&op.valid.eq(1)
    op['unsupported']=op.commit & ~op.success
    op['undecided']=~op.commit;op['capped_cost']=np.where(op.success,op.cost,3)
    op['utility']=op.success-.6*op.unsupported-.025*op.cost
    op['utility_equal_error_price']=op.success-1.*op.unsupported-.025*op.cost
    op['days_to_first_outcome']=35-20;op['days_to_final_adjudication']=83-20
    op.to_csv(P/('scored_optional'+suf+'.csv'),index=False)
    groups=['expr','group','train_start','train_end','method']
    out=[]
    for keys,g in op.groupby(groups):
        for zone,z in stratify(g):
            summary={c:float(z[c].mean()) for c in ['cost','success','unsupported','undecided','capped_cost','utility','utility_equal_error_price']}
            out.append(dict(zip(groups,keys),zone=zone,tasks=len(z),valid=int(z.valid.sum()),commits=int(z.commit.sum()),successes=int(z.success.sum()),wrong_or_unresolved=int(z.unsupported.sum()),**summary))
    pd.DataFrame(out).to_csv(P/('optional_summary'+suf+'.csv'),index=False)
    budget=pd.read_csv(P/('budgeted_decisions'+suf+'.csv')).merge(y[key],on='task',validate='many_to_one')
    classes=np.array([-1,0,1]);probs=budget[['p_minus','p_undetermined','p_plus']].to_numpy();actual=budget.label.to_numpy()[:,None]==classes
    assert np.allclose(probs.sum(axis=1),1,atol=1e-8) and (probs>=0).all()
    budget['brier']=((probs-actual)**2).sum(axis=1);budget['brier_valid']=budget.brier.where(budget.valid==1)
    budget.to_csv(P/('scored_budgeted'+suf+'.csv'),index=False)
    rows=[];pairs=[]
    for keys,g in budget.groupby(groups+['budget']):
        for zone,z in stratify(g):
            rows.append(dict(zip(groups+['budget'],keys),zone=zone,tasks=len(z),n_valid=int(z.valid.sum()),brier=z.brier.mean(),valid_brier=z.brier_valid.mean(),cost=z.cost.mean(),paths=z.sequence.nunique(),below_budget=int((z.cost<z.budget).sum())))
    for keys,g in budget[budget.group=='primary'].groupby(['expr','budget']):
        for zone,z in stratify(g):
            ref=z[z.method=='bellman3'][['task','brier']].rename(columns={'brier':'rl'})
            for name,f in z.groupby('method'):
                f=f.merge(ref,on='task',validate='one_to_one');f['diff']=f.brier-f.rl
                lo,hi=ci_by_epoch(f,'diff');pairs.append(dict(expr=keys[0],budget=keys[1],zone=zone,comparator=name,n=len(f),epochs=f.epoch.nunique(),gain_vs_comparator=f['diff'].mean(),lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(P/('budgeted_summary'+suf+'.csv'),index=False)
    pd.DataFrame(pairs).to_csv(P/('budgeted_comparisons'+suf+'.csv'),index=False)
    paired=[]
    for keys,g in op[op.group=='primary'].groupby('expr'):
        for zone,z in stratify(g):
            ref=z[z.method=='bellman3'][['task','capped_cost','utility']].set_index('task')
            for name,f in z.groupby('method'):
                f=f.copy();f['cost_saved']=f.capped_cost-ref.loc[f.task].capped_cost.to_numpy()
                f['utility_gain']=ref.loc[f.task].utility.to_numpy()-f.utility
                lo,hi=ci_by_epoch(f,'cost_saved');a,b=ci_by_epoch(f,'utility_gain')
                paired.append(dict(expr=keys,zone=zone,comparator=name,n=len(f),epochs=f.epoch.nunique(),cost_saved=f.cost_saved.mean(),cost_lo=lo,cost_hi=hi,utility_gain=f.utility_gain.mean(),utility_lo=a,utility_hi=b))
    pd.DataFrame(paired).to_csv(P/('optional_comparisons'+suf+'.csv'),index=False)
    for p in ['traces','budgeted_traces']:
        logs=pd.read_csv(P/(p+suf+'.csv'));release='future_release' if p=='traces' else 'release'
        assert (pd.to_datetime(logs.decision_day)<pd.to_datetime(logs[release])).all()
    print('Verified decision locks and joined',op.task.nunique(),'tasks.', 'Distinct synchronized test epochs:',op.epoch.nunique())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--extension',action='store_true');score(p.parse_args().extension)

