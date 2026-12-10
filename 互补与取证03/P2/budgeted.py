"""Prespecified equal-budget sensitivity after optional policy's negative result."""
import argparse,itertools
import numpy as np
import pandas as pd
from policy import P,SOURCES,MASKS,BUDGET,Model,masks,digest,freeze

class ProbabilityModel(Model):
    def __init__(self,train,truth):
        self.train=train.reset_index(drop=True);self.av=masks(self.train)
        self.y=truth.set_index('task').reindex(self.train.task).label.to_numpy();assert np.isfinite(self.y).all()
        self.classes=np.array([-1,0,1])
        self.onehot=(self.y[:,None]==self.classes[None,:]).astype(float)
        self.base=self.onehot.mean(axis=0)
        self.train_ks=self.kernels(self.train,True);self.v={}
        for m in sorted(MASKS,key=int.bit_count,reverse=True):
            k=self.train_ks[m];p=self.probs(k)
            terminal=(p*p).sum(axis=1)
            self.v[(m,0)]=terminal
            for h in range(1,BUDGET-m.bit_count()+1):
                q=self.action_values(m,h,k,self.av)
                val=q.max(axis=1)
                self.v[(m,h)]=np.where(np.isfinite(val),val,terminal)
    def probs(self,k):
        p=k@self.onehot
        no=k.sum(axis=1)<1e-12
        p[no]=self.base
        return p
    def action_values(self,m,h,k,av):
        values=np.full((len(k),4),-np.inf)
        for j in range(4):
            bit=1<<j
            if m&bit:continue
            ok=(self.av&bit)!=0
            norm=k@ok.astype(float);live=((av&bit)!=0)&(norm>1e-12)
            values[live,j]=(k[live]@(ok*self.v[(m|bit,h-1)]))/norm[live]
        return values
    def best_order(self,b):
        best=(np.inf,None)
        for perm in itertools.permutations(range(4)):
            acquired=np.zeros(len(self.av),int);n=np.zeros_like(acquired)
            for j in perm:
                use=((self.av&(1<<j))!=0)&(n<b);acquired[use]|=1<<j;n+=use
            loss=[]
            for m in np.unique(acquired):
                ii=acquired==m
                loss.extend(((self.probs(self.train_ks[m][ii])-self.onehot[ii])**2).sum(axis=1))
            avg=np.mean(loss)
            if avg<best[0]:best=(avg,perm)
        return best[1]
    def evaluate_p(self,obs,methods):
        obs=obs.reset_index(drop=True);ks=self.kernels(obs);av=masks(obs)
        rows=[];traces=[]
        for b in (2,3):
            order=self.best_order(b)
            for name in methods:
                for i,r in obs.iterrows():
                    m=0;seq=[]
                    for step in range(b+1):
                        k=ks[m][i:i+1];p=self.probs(k)[0];rest=b-step;action=None
                        available=[j for j in range(4) if not m&(1<<j) and av[i]&(1<<j)]
                        if available and rest and name!='no_query':
                            if name=='fixed':action=next(j for j in order if j in available)
                            elif name=='reset':
                                action=next(j for j in [0,1,2,3] if j in available)
                            else:
                                depth=min({'bellman3':3,'bellman2':2,'myopic':1}[name],rest)
                                q=self.action_values(m,depth,k,av[i:i+1])[0]
                                if np.isfinite(q).any():action=int(np.argmax(q))
                                else:action=next(j for j in order if j in available)
                        if name=='reset':
                            # An equal-cost current-case empirical comparator, without cross-case fitted coefficients.
                            req=7 if r.needs_spatial else 3
                            est=r.early_contrast if m&req==req else np.nan
                            p=np.array([1/3,1/3,1/3]) if not np.isfinite(est) else np.eye(3)[int(np.sign(est) if abs(est)>=.02 else 0)+1]
                        a='report' if action is None else SOURCES[action]
                        traces.append(dict(task=r.task,epoch=r.epoch,method=name,budget=b,step=step,mask=m,available_mask=av[i],action=a,p_minus=p[0],p_undetermined=p[1],p_plus=p[2],evidence_end=r.evidence_end,decision_day=(pd.Timestamp(r.evidence_end)+pd.Timedelta(days=step)).date(),release=r.release))
                        if action is None:break
                        m|=1<<action;seq.append(a)
                    rows.append(dict(task=r.task,epoch=r.epoch,year=r.year,band=r.band,expr=r.expr,method=name,budget=b,mask=m,sequence='|'.join(seq),cost=len(seq),p_minus=p[0],p_undetermined=p[1],p_plus=p[2],fixed_order='|'.join(SOURCES[x] for x in order)))
        return pd.DataFrame(rows),pd.DataFrame(traces)
def run(extra=False):
    ev=pd.read_csv(P/'evidence.csv')
    tr=pd.read_csv(P/('adjudications_train_to_2025.csv' if extra else 'adjudications_train_to_2022.csv'))
    evx=pd.read_csv(P/'evidence_2026.csv') if extra else ev
    results=[];logs=[]
    for expr in ('anchor','open'):
        for lo,hi,group,methods in [(2010,2022,'primary',['bellman3','bellman2','myopic','fixed','reset','no_query']),(2019,2022,'recent4',['bellman3','fixed'])]+[(2010,h,'history',['bellman3','fixed']) for h in (2016,2018,2020)]+([(2010,2025,'updated2025',['bellman3','fixed'])] if extra else []):
            train=ev[(ev.expr==expr)&(ev.band<8)&(ev.year.between(lo,hi))]
            test=evx[(evx.expr==expr)&(evx.year.eq(2026) if extra else evx.year.between(2023,2025))]
            if test.empty:continue
            model=ProbabilityModel(train,tr[tr.year<=hi]);r,l=model.evaluate_p(test,methods)
            for df,holder in [(r,results),(l,logs)]:
                df['group']=group;df['train_start']=lo;df['train_end']=hi;holder.append(df)
    if not results:raise RuntimeError('No complete archive task.')
    suf='_2026' if extra else ''
    for name,part in [('budgeted_decisions',results),('budgeted_traces',logs)]:
        dst=P/(name+suf+'.csv');buf=pd.concat(part).to_csv(index=False,float_format='%.12g',lineterminator='\n').encode()
        if dst.exists() and dst.read_bytes()!=buf:raise ValueError('Existing locked decisions differ '+str(dst))
        dst.write_bytes(buf)
    freeze('budgeted'+suf+'.lock.json',{str(n):digest(P/n) for n in ['budgeted_protocol.json','policy.py','budgeted.py','open_formula.lock.json','budgeted_decisions'+suf+'.csv','budgeted_traces'+suf+'.csv']})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--extension',action='store_true');run(p.parse_args().extension)

