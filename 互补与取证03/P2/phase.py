"""Independent phase-matched anchor. The existing optional and fixed-budget estimators are reused."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
from prepare import P,read_data,digest,freeze
from policy import Model,RULES
from budgeted import ProbabilityModel
import score as scores
PH=P/'phase'
def match(block):
    good=block[['v','a3','stations','prior','y']].notna().all(axis=1)
    u=block.loc[good & (block.v>0) & (block.a3>=.005)]
    d=block.loc[good & (block.v>0) & (block.a3<=-.005)]
    res=dict(delta=np.nan,pairs=0,complete=int(good.sum()),accelerating=len(u),decelerating=len(d),speed_gap=np.nan,stations_gap=np.nan,prior_gap=np.nan)
    if good.sum()<14 or not len(u) or not len(d):return res
    def dif(a,b):return np.abs(a.to_numpy()[:,None]-b.to_numpy()[None,:])
    ds=dif(u.v,d.v);dc=dif(u.stations,d.stations);dt=dif(u.prior,d.prior)
    cap=np.maximum(1,np.floor(.15*(u.stations.to_numpy()[:,None]+d.stations.to_numpy()[None,:])/2))
    eligible=(ds<=.08)&(dc<=cap)&(dt<=.10)
    di=ds/.08+dc/cap+dt/.1+np.arange(ds.size).reshape(ds.shape)*1e-10
    # The penalty dominates the total edge cost of all possible matches (at most 10).
    cost=np.column_stack([np.where(eligible,di,1e6),np.full((len(u),len(u)),100.)])
    i,j=linear_sum_assignment(cost)
    sel=j<len(d);i,j=i[sel],j[sel];res['pairs']=len(i)
    if len(i):
        res.update(speed_gap=float(ds[i,j].mean()),stations_gap=float(dc[i,j].mean()),prior_gap=float(dt[i,j].mean()))
    if len(i)>=3:res['delta']=float((u.y.to_numpy()[i]-d.y.to_numpy()[j]).mean())
    return res
def archive(source=None):
    PH.mkdir(exist_ok=True);suf='_2026' if source else ''
    g=read_data(source);g['a3']=g.v-g.groupby('band').v.shift(3)
    g['prior']=g.groupby('band',sort=False).y.transform(lambda s:s.shift(1).rolling(14,min_periods=7).mean())
    ev=pd.read_csv(P/('evidence'+suf+'.csv'));ev=ev[ev.expr=='anchor'].copy()
    ev['task']=ev.task.str.replace('_anchor','_phase',regex=False);ev['expr']='phase_matched';ev['needs_spatial']=0
    obs=[];jud=[];details=[]
    for band,q in ev.groupby('band',sort=False):
        gg=g[g.band==band].set_index('date')
        for row in q.to_dict('records'):
            start=pd.Timestamp(row['evidence_end'])-pd.Timedelta(days=20)
            wins=[match(gg.reindex(pd.date_range(start+pd.Timedelta(days=k),periods=21))) for k in [0,35,63]]
            row['early_contrast']=wins[0]['delta'];obs.append(row)
            for w,n in zip(wins,['query','future1','future2']):details.append(dict(task=row['task'],period=n,**w))
            z=np.array([wins[1]['delta'],wins[2]['delta']]);ok=np.isfinite(z).all();result=1 if ok and min(z)>=.02 else -1 if ok and max(z)<=-.02 else 0
            jud.append(dict(task=row['task'],year=row['year'],epoch=row['epoch'],band=band,expr=row['expr'],label=result,valid=int(ok),block1=z[0],block2=z[1]))
    pd.DataFrame(obs).to_csv(PH/('evidence'+suf+'.csv'),index=False)
    outcome=pd.DataFrame(jud);outcome.to_csv(PH/('adjudications'+suf+'.csv'),index=False)
    pd.DataFrame(details).to_csv(PH/('balance'+suf+'.csv'),index=False)
    if not source:
        for end in [2022,2025]:outcome[(outcome.year<=end)&(outcome.band<8)].to_csv(PH/f'adjudications_train_to_{end}.csv',index=False)
def run(extra=False):
    suf='_2026' if extra else '';ev=pd.read_csv(PH/'evidence.csv');test=pd.read_csv(PH/('evidence'+suf+'.csv'))
    test=test[test.year.eq(2026) if extra else test.year.between(2023,2025)]
    y=pd.read_csv(PH/('adjudications_train_to_2025.csv' if extra else 'adjudications_train_to_2022.csv'))
    for kind in ['optional','budgeted']:
        results=[];traces=[]
        for start,end,grp in [(2010,2022,'primary'),(2019,2022,'recent4')]+[(2010,y,'history') for y in [2016,2018,2020]]+([(2010,2025,'updated2025')] if extra else []):
            train=ev[(ev.year.between(start,end))&(ev.band<8)]
            allowed=y[y.year<=end]
            if kind=='optional':
                m=Model(train,allowed);r,l=m.evaluate(test,RULES if grp=='primary' else ['bellman3','fixed','myopic'])
            else:
                m=ProbabilityModel(train,allowed);r,l=m.evaluate_p(test,['bellman3','bellman2','myopic','fixed','reset','no_query'] if grp=='primary' else ['bellman3','fixed'])
            for df,storage in [(r,results),(l,traces)]:
                df['group']=grp;df['train_start']=start;df['train_end']=end;storage.append(df)
        prefix='' if kind=='optional' else 'budgeted_'; hashes={}
        for name,records in [('decisions',results),('traces',traces)]:
            f=PH/(prefix+name+suf+'.csv');body=pd.concat(records).to_csv(index=False,float_format='%.12g',lineterminator='\n').encode()
            if f.exists() and body!=f.read_bytes():raise ValueError('Previous lock differs '+f.name)
            f.write_bytes(body);hashes[name]=digest(f)
        if kind=='optional':
            obj=dict(**hashes,protocol=digest(P/'phase_protocol.json'),runner=digest(P/'phase.py'),policy=digest(P/'policy.py'))
            n='decisions'
        else:
            obj={'../phase_protocol.json':digest(P/'phase_protocol.json'),'../phase.py':digest(P/'phase.py'),'../budgeted.py':digest(P/'budgeted.py'),'budgeted_decisions'+suf+'.csv':hashes['decisions'],'budgeted_traces'+suf+'.csv':hashes['traces']}
            n='budgeted'
        freeze('phase/'+n+suf+'.lock.json',obj)
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('stage',choices=['prepare','decide','score']);cli.add_argument('--extension',type=Path);a=cli.parse_args()
    if a.stage=='prepare':archive(a.extension)
    elif a.stage=='decide':run(bool(a.extension))
    else:
        scores.P=PH;scores.score(bool(a.extension))

