"""Export actual paired dates for external descriptive alignment; compare locked contrasts."""
import argparse
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
from phase import PH
from prepare import read_data
def run(path=None):
    g=read_data(path);q=g[g.band==7].sort_values('date').set_index('date').copy()
    q['a3']=q.v-q.v.shift(3);q['prior']=q.y.shift().rolling(14,min_periods=7).mean()
    suffix='_2026' if path else ''
    ev=pd.read_csv(PH/('evidence'+suffix+'.csv')).query('band==7 and year>=2023')
    frozen=pd.read_csv(PH/('balance'+suffix+'.csv')).set_index(['task','period']);rows=[]
    for e in ev.itertuples():
        first=pd.Timestamp(e.evidence_end)-pd.Timedelta(days=20)
        for shift,name in [(0,'query'),(35,'future1'),(63,'future2')]:
            b=q.reindex(pd.date_range(first+pd.Timedelta(days=shift),periods=21)).dropna(subset=['v','a3','stations','prior','y'])
            a=b[(b.v>0)&(b.a3>=.005)];d=b[(b.v>0)&(b.a3<=-.005)]
            if len(b)<14 or not len(a) or not len(d):continue
            gap=lambda c:abs(a[c].to_numpy()[:,None]-d[c].to_numpy())
            v=gap('v');n=gap('stations');t=gap('prior');cap=np.maximum(1,np.floor(.15*(a.stations.to_numpy()[:,None]+d.stations.to_numpy())/2))
            cost=v/.08+n/cap+t/.1+np.arange(v.size).reshape(v.shape)*1e-10;ok=(v<=.08)&(n<=cap)&(t<=.1)
            i,j=linear_sum_assignment(np.c_[np.where(ok,cost,1e6),np.full((len(a),len(a)),100.)])
            chosen=j<len(d);i,j=i[chosen],j[chosen]
            f=frozen.loc[(e.task,name)];assert f.pairs==len(i)
            if len(i)>=3:assert np.isclose(f.delta,(a.y.to_numpy()[i]-d.y.to_numpy()[j]).mean())
            for ai,dj in zip(i,j):
                a1=a.iloc[ai];d1=d.iloc[dj]
                rows.append(dict(task=e.task,band=7,period=name,meets_three_pairs=len(i)>=3,accel_date=a.index[ai].date(),decel_date=d.index[dj].date(),accel_v=a1.v,decel_v=d1.v,accel_stations=a1.stations,decel_stations=d1.stations,past_occ_gap=abs(a1.prior-d1.prior)))
    pd.DataFrame(rows).to_csv(PH/('band7_matched_dates'+suffix+'.csv'),index=False)
    print('band7 date pairs',len(rows))
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--extension');run(cli.parse_args().extension)

