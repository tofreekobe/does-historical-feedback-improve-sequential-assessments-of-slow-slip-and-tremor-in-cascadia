"""Lock independent 2026 UNR-only weekly witness predictions before accessing strain or tremor."""
import argparse,hashlib
import pandas as pd,numpy as np
from prepare import P,digest,freeze
def main(path):
    g=pd.read_csv(path,parse_dates=['date'])
    q=g[g.band.eq(7)].set_index('date').v.sort_index()
    assert q.index.is_unique
    q=q.reindex(pd.date_range(q.index.min(),q.index.max()))
    w=q.resample('W-MON',label='left',closed='left')
    a=pd.DataFrame(dict(west_mm_day=w.mean(),gnss_days=w.count(),calendar_days=w.size()))
    a.loc[a.gnss_days<5,'west_mm_day']=np.nan
    a['prior_week_west_mm_day']=a.west_mm_day.shift(1)
    a=a[(a.index>=pd.Timestamp('2026-01-05'))&(a.index<=pd.Timestamp('2026-11-30'))&(a.calendar_days==7)].copy()
    a.index.name='week_start';a.insert(0,'band',7)
    f=P/'witness_2026_gnss_only.csv'
    body=a.to_csv(float_format='%.12g',lineterminator='\n').encode()
    if f.exists() and f.read_bytes()!=body:raise ValueError('External lock mismatch')
    f.write_bytes(body)
    freeze('witness_2026_gnss_only.lock.json',dict(source_sha256=digest(path),predictions=digest(f),n=len(a),missing=int(a.west_mm_day.isna().sum()),start=str(a.index.min().date()),end=str(a.index.max().date()),protocol=digest(P/'protocol.json')))
    print(len(a),digest(f))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');main(p.parse_args().source)

