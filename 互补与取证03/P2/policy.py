"""Finite-horizon fitted Bellman policy for masked acquisition in a passive archive."""
import argparse, hashlib, itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from prepare import P, SOURCES, digest, freeze

BUDGET=3
K=18
COST=.025
WRONG=.6
STOP=['undecided','positive','contrary']
RULES=['bellman3','bellman2','myopic','fixed','all_joint','reset','no_query']
MASKS=[m for m in range(16) if m.bit_count()<=BUDGET]
def revealed(frame,mask):
    band=frame.band.to_numpy()/4
    phi=2*np.pi*frame.season.to_numpy()/3
    columns=[band,np.sin(phi),np.cos(phi)]
    columns.extend(frame['ok_'+src].to_numpy(dtype=float) for src in SOURCES)
    for j,src in enumerate(SOURCES):
        if mask&(1<<j):columns.extend(frame[src+'_'+v].to_numpy() for v in ('mean','sd','change'))
    req=7 if frame.needs_spatial.iloc[0] else 3
    if mask&req==req:columns.append(frame.early_contrast.to_numpy())
    return np.column_stack(columns)
def masks(frame):
    return sum((1<<j)*frame['ok_'+s].to_numpy(dtype=int) for j,s in enumerate(SOURCES))
class Model:
    def __init__(self,train,truth):
        self.train=train.reset_index(drop=True);self.av=masks(self.train)
        self.y=truth.set_index('task').reindex(self.train.task).label.to_numpy();assert np.isfinite(self.y).all()
        self.v={};self.q={};self.stops={};self.supported={}
        self.train_ks=self.kernels(self.train,True)
        for m in sorted(MASKS,key=int.bit_count,reverse=True):
            k=self.train_ks[m]
            st=self.stop(k)
            self.stops[m]=st
            self.v[(m,0)]=st.max(axis=1)
            for h in range(1,BUDGET-m.bit_count()+1):
                q=self.actions(m,h,k,self.av)
                self.q[(m,h)]=q
                self.v[(m,h)]=np.maximum(st.max(axis=1),q.max(axis=1))
        self.fixed=self.choose_fixed()
    def kernels(self,obs,exclude_epoch=False):
        result={}
        for m in MASKS:
            x=revealed(self.train,m);z=revealed(obs,m)
            valid=np.isfinite(x);counts=valid.sum(axis=0)
            mu=np.divide(np.nansum(x,axis=0),counts,out=np.zeros(len(counts)),where=counts>0)
            sd=np.sqrt(np.nansum(np.where(valid,(x-mu)**2,0),axis=0)/np.maximum(counts,1));sd[sd<1e-6]=1
            def scale(a):return np.column_stack([np.clip(np.nan_to_num((a-mu)/sd,nan=0),-5,5),~np.isfinite(a)])
            dist=cdist(scale(z),scale(x),'sqeuclidean')
            dist[:,(self.av&m)!=m]=np.inf
            if exclude_epoch:dist[obs.epoch.to_numpy()[:,None]==self.train.epoch.to_numpy()[None,:]]=np.inf
            cutoff=np.partition(dist,min(K-1,len(self.train)-1),axis=1)[:,min(K-1,len(self.train)-1)]
            use=(dist<=cutoff[:,None])&np.isfinite(dist)
            weights=np.where(use,1/(1+dist),0)
            result[m]=weights/np.maximum(weights.sum(axis=1,keepdims=True),1e-12)
        return result
    def stop(self,k):
        # An unsupported neighbourhood defaults to abstention.
        return np.column_stack([np.zeros(k.shape[0]),k@np.where(self.y==1,1.,-WRONG),
                                 k@np.where(self.y==-1,1.,-WRONG)])
    def actions(self,m,h,k,av):
        q=np.full((len(k),4),-np.inf)
        if h<=0:return q
        for j in range(4):
            bit=1<<j
            if m&bit:continue
            ok=(self.av&bit)!=0
            mass=k@ok.astype(float)
            v=self.v[(m|bit,h-1)]
            valid=((av&bit)!=0)&(mass>1e-10)
            q[valid,j]=(k[valid]@(v*ok))[...]/mass[valid]-COST
        return q
    def fixed_run(self,perm,ks,av):
        choices=np.zeros(len(av),int);used=np.zeros(len(av),int)
        for j in perm:
            ok=(av&(1<<j))!=0
            choices[ok]|=1<<j;used+=ok
        decision=np.zeros(len(av),int)
        for m in np.unique(choices):
            ii=choices==m
            decision[ii]=self.stop(ks[m][ii]).argmax(axis=1)
        return decision,used
    def choose_fixed(self):
        best=(-np.inf,())
        for size in range(BUDGET+1):
            for subset in itertools.combinations(range(4),size):
                decision,used=self.fixed_run(subset,self.train_ks,self.av)
                r=np.where(decision==0,0,np.where(np.where(decision==1,1,-1)==self.y,1,-WRONG))
                val=float(np.mean(r-COST*used))
                if val>best[0]:best=(val,subset)
        return best[1]
    def evaluate(self,obs,names=RULES):
        obs=obs.reset_index(drop=True);ks=self.kernels(obs)
        av=masks(obs);out=[];log=[]
        for model in names:
            for i,row in obs.iterrows():
                mask=0;seq=[];bel=None
                for step in range(BUDGET+1):
                    k=ks[mask][i:i+1];st=self.stop(k)[0];best=int(np.argmax(st))
                    bel=[(k@(self.y==v).astype(float)).item() for v in [1,-1,0]]
                    remaining=BUDGET-step;act=None
                    if model in ('bellman3','bellman2','myopic') and remaining:
                        h=min({'bellman3':3,'bellman2':2,'myopic':1}[model],remaining)
                        q=self.actions(mask,h,k,av[i:i+1])[0];j=int(np.argmax(q))
                        if q[j]>st[best]+1e-12:act=j
                    elif model in ('fixed','all_joint','reset') and remaining:
                        perm=self.fixed if model=='fixed' else ((0,1,2) if model=='all_joint' or row.needs_spatial else (0,1))
                        available=[j for j in perm if not mask&(1<<j) and av[i]&(1<<j)]
                        if available:act=available[0]
                    if act is None and model=='reset':
                        req=7 if row.needs_spatial else 3
                        early=row.early_contrast if mask&req==req else np.nan
                        best=1 if early>=.02 else 2 if early<=-.02 else 0
                    action=STOP[best] if act is None else SOURCES[act]
                    log.append(dict(task=row.task,method=model,step=step,available_mask=int(av[i]),mask_before=int(mask),action=action,p_plus=bel[0],p_minus=bel[1],p_other=bel[2],evidence_end=row.evidence_end,decision_day=(pd.Timestamp(row.evidence_end)+pd.Timedelta(days=step)).date(),future_release=row.release))
                    if act is None:break
                    mask|=1<<act;seq.append(action)
                out.append(dict(task=row.task,epoch=row.epoch,year=row.year,band=row.band,expr=row.expr,method=model,mask=mask,sequence='|'.join(seq),cost=len(seq),decision=[0,1,-1][best],belief_plus=bel[0],belief_minus=bel[1],fixed_choice='|'.join(SOURCES[x] for x in self.fixed)))
        return pd.DataFrame(out),pd.DataFrame(log)
def run(extra=False):
    ev=pd.read_csv(P/'evidence.csv');known=pd.read_csv(P/('adjudications_train_to_2025.csv' if extra else 'adjudications_train_to_2022.csv'))
    evx=pd.read_csv(P/'evidence_2026.csv') if extra else ev
    res=[];logs=[]
    for expr in ['anchor','open']:
        for cut,start,group,methods in [(2022,2010,'primary',RULES),(2022,2019,'recent4',['bellman3'])]+[(y,2010,'history',['bellman3','fixed','myopic']) for y in [2016,2018,2020]]+([(2025,2010,'updated2025',['bellman3','fixed','myopic'])] if extra else []):
            train=ev[(ev.expr==expr)&(ev.band<8)&ev.year.between(start,cut)].copy()
            obs=evx[(evx.expr==expr)&(evx.year.eq(2026) if extra else evx.year.between(2023,2025))].copy()
            if obs.empty:continue
            mod=Model(train,known[known.year<=cut]);r,tr=mod.evaluate(obs,methods)
            r['train_end']=cut;r['train_start']=start;r['group']=group
            tr['train_end']=cut;tr['train_start']=start;tr['group']=group
            res.append(r);logs.append(tr)
            print('snapshot',expr,group,start,cut,len(train),len(obs),mod.fixed,flush=True)
    if not res:raise ValueError('No complete assessment cell in supplied extension')
    suffix='_2026' if extra else ''
    for df,n in [(pd.concat(res),'decisions'),(pd.concat(logs),'traces')]:
        f=P/(n+suffix+'.csv');body=df.to_csv(index=False,lineterminator='\n',float_format='%.12g').encode('utf8')
        if f.exists() and f.read_bytes()!=body:raise ValueError('A locked reference differs: '+f.name)
        f.write_bytes(body)
    freeze('decisions'+suffix+'.lock.json',dict(decisions=digest(P/('decisions'+suffix+'.csv')),traces=digest(P/('traces'+suffix+'.csv')),protocol=digest(P/'protocol.json'),source=digest(P/'source.lock.json'),open_formula=digest(P/'open_formula.lock.json'),policy=digest(Path(__file__)),inputs=digest(P/('evidence'+suffix+'.csv'))))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--extension',action='store_true');run(p.parse_args().extension)

