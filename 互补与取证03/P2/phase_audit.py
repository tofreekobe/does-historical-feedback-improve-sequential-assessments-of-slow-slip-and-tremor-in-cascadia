"""Verify matched-pair construction, hidden outcomes, masks and sealed action logs."""
import argparse,shutil,sys,subprocess,tempfile
from pathlib import Path
import numpy as np,pandas as pd
from prepare import P,digest,SOURCES
from phase import PH,match
from policy import masks
from budgeted import ProbabilityModel
def run(extra=False):
    suf='_2026' if extra else ''
    x=np.repeat([.08,.14,.20,.26],4)
    trend=np.tile([.01,-.01,.01,-.01],4)
    fake=pd.DataFrame(dict(v=x,a3=trend,stations=4,prior=.1,y=np.where(trend>0,.35,.1)))
    assert np.isclose(match(fake)['delta'],.25) and match(fake)['pairs']==8
    bad=fake.copy();bad.loc[bad.a3>0,'stations']=20;assert np.isnan(match(bad)['delta']) and match(bad)['pairs']==0
    rev=fake.copy();rev.y=1-rev.y;assert np.isclose(match(rev)['delta'],-.25)
    with tempfile.TemporaryDirectory(dir=P,prefix='blind_phase_') as td:
        t=Path(td);(t/'phase').mkdir()
        for n in ['prepare.py','policy.py','budgeted.py','phase.py','score.py','phase_protocol.json']:shutil.copy2(P/n,t/n)
        for n in ['evidence.csv','adjudications_train_to_2022.csv']+(['evidence_2026.csv','adjudications_train_to_2025.csv'] if extra else []):shutil.copy2(PH/n,t/'phase'/n)
        subprocess.run([sys.executable,'-B',str(t/'phase.py'),'decide']+(['--extension','dummy'] if extra else []),cwd=t,check=True,capture_output=True)
        for n in ['traces','decisions','budgeted_traces','budgeted_decisions']:
            f=n+suf+'.csv';assert digest(PH/f)==digest(t/'phase'/f),f
    ev=pd.read_csv(PH/'evidence.csv');truth=pd.read_csv(PH/'adjudications_train_to_2022.csv')
    test=pd.read_csv(PH/('evidence'+suf+'.csv'));test=test[test.year.eq(2026) if extra else test.year.between(2023,2025)]
    trace=pd.read_csv(PH/('budgeted_traces'+suf+'.csv')).query("group=='primary' and budget==3 and method=='bellman3' and step==1")
    obs=test.merge(trace[['task','action','mask','available_mask']],on='task',validate='one_to_one').sort_values('task').reset_index(drop=True)
    model=ProbabilityModel(ev[(ev.band<8)&(ev.year<=2022)],truth)
    cf=obs.copy();donor={}
    for (mask,av),seg in obs.groupby(['mask','available_mask']):
        mask=int(mask)
        if mask.bit_count()!=1:continue
        source=SOURCES[mask.bit_length()-1];cols=[source+'_'+s for s in ['mean','sd','change']]
        for i,j in zip(seg.index,np.roll(seg.index.to_numpy(),1)):
            cf.loc[i,cols]=obs.loc[j,cols].to_numpy();donor[i]=obs.loc[j,'task']
    ks=model.kernels(cf);rows=[]
    for i,r in obs.iterrows():
        if i not in donor or donor[i]==r.task:continue
        m=int(r['mask']);q=model.action_values(m,2,ks[m][i:i+1],np.array([r.available_mask]))[0]
        if not np.isfinite(q).any():continue
        new=SOURCES[int(np.argmax(q))];rows.append(dict(task=r.task,prior_mask=m,availability=r.available_mask,donor_task=donor[i],observed_action=r.action,altered_action=new,changed=int(r.action!=new)))
    pd.DataFrame(rows).to_csv(PH/('counterfactual_action_check'+suf+'.csv'),index=False)
    print('Positive, reversed and support-failure fixtures passed. Four matched-policy outputs identical with all test outcomes removed.')
    print('Changed second acquisition',sum(r['changed'] for r in rows),'of',len(rows))
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--extension',action='store_true');run(cli.parse_args().extension)

