"""Blind replay without heldout outcomes and counterfactual access checks for the policy."""
import argparse,os,shutil,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from prepare import P,SOURCES,digest
from budgeted import ProbabilityModel
from policy import revealed,masks
def audit(extra=False):
    su='_2026' if extra else ''
    needed=['prepare.py','policy.py','budgeted.py','protocol.json','budgeted_protocol.json','source.lock.json','open_formula.lock.json','evidence.csv','adjudications_train_to_2022.csv']
    if extra:needed+=['evidence_2026.csv','adjudications_train_to_2025.csv']
    with tempfile.TemporaryDirectory(dir=P,prefix='blind_replay_') as tmp:
        t=Path(tmp)
        for f in needed:shutil.copy2(P/f,t/f)
        assert not list(t.glob('adjudications.csv')) and not list(t.glob('witness*.csv'))
        for sc in ['policy','budgeted']:
            r=subprocess.run([sys.executable,'-B',str(t/(sc+'.py'))]+(['--extension'] if extra else []),cwd=t,check=True,capture_output=True)
        for f in ['decisions','traces','budgeted_decisions','budgeted_traces']:
            assert digest(t/(f+su+'.csv'))==digest(P/(f+su+'.csv')),f
    ev=pd.read_csv(P/'evidence.csv');y=pd.read_csv(P/'adjudications_train_to_2022.csv')
    test_frame=pd.read_csv(P/'evidence_2026.csv') if extra else ev[ev.year>=2023]
    trace=pd.read_csv(P/('budgeted_traces'+su+'.csv'))
    trace=trace.query("group=='primary' and budget==3 and method=='bellman3' and step==1")
    rows=[]
    for expr in ['anchor','open']:
        train=ev[(ev.band<8)&(ev.year<=2022)&(ev.expr==expr)]
        obs=test_frame[test_frame.expr==expr].merge(trace[['task','mask','available_mask','action']],on='task',validate='one_to_one')
        model=ProbabilityModel(train,y[y.year<=2022])
        obs=obs.sort_values('task').reset_index(drop=True)
        cf=obs.copy();donor={}
        for (m,av),seg in obs.groupby(['mask','available_mask']):
            m=int(m)
            if not m or m.bit_count()!=1:continue
            src=SOURCES[m.bit_length()-1]
            cols=[src+'_'+lab for lab in ('mean','sd','change')]
            for ii,jj in zip(seg.index,np.roll(seg.index.to_numpy(),1)):
                cf.loc[ii,cols]=obs.loc[jj,cols].to_numpy();donor[ii]=obs.loc[jj,'task']
        k=model.kernels(cf)
        for i,r in obs.iterrows():
            m=int(r['mask']);av=int(r.available_mask)
            if i not in donor or donor[i]==r.task:continue
            q=model.action_values(m,2,k[m][i:i+1],np.array([av]))[0]
            if not np.isfinite(q).any():continue
            alt=SOURCES[int(np.argmax(q))]
            for j,src in enumerate(SOURCES):
                if not m&(1<<j):
                    test=obs.iloc[[i]].copy()
                    for col in [src+'_'+k for k in ('mean','sd','change')]:test[col]=300.
                    # Objective uses observable features only and no offline view of unbought channels.
                    np.testing.assert_allclose(revealed(test,m),revealed(obs.iloc[[i]],m),equal_nan=True)
            rows.append(dict(task=r.task,expr=expr,first_source=SOURCES[m.bit_length()-1],availability=av,donor_task=donor[i],observed_action=r.action,altered_action=alt,changed=int(r.action!=alt)))
    pd.DataFrame(rows).to_csv(P/('counterfactual_action_check'+su+'.csv'),index=False)
    print('Cold replay: four decision/trace files identical after removing all held-out outcomes and witness files.')
    print(pd.DataFrame(rows).groupby('expr').changed.agg(['size','sum']).to_string())
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--extension',action='store_true');audit(cli.parse_args().extension)

