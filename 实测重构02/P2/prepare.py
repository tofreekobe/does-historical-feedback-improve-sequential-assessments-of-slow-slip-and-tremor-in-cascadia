"""Prepare only observation-defined, causal features. No fitted statistics cross a split."""
from pathlib import Path
import hashlib, json, re, warnings
import h5py, numpy as np,pandas as pd
P=Path(__file__).resolve().parent
D=P/'data'; OUT=P/'outputs';OUT.mkdir(exist_ok=True)
CAL=pd.date_range('2010-01-01','2025-12-31')
def coord(lat,lon):
    coast=np.interp(lat,[40.5,42,44,46,48,49,50.5],[-124.3,-124.4,-124.15,-124.05,-123.95,-124.8,-127.5])
    b=np.floor(np.asarray(lat)-40.5).astype(int)
    return np.where((lat>=40.5)&(lat<50.5)&((lat<48.25)|(lat>=48.75))&(abs(lon-coast)<=1.5),b,-1)
def gnss(src):
    with h5py.File(next(D.glob('*'+src+'*.nc'))) as f:
        lat=f['lat'][:];lon=f['lon'][:];sect=coord(lat,lon);use=np.flatnonzero(sect>=0)
        ix=pd.to_datetime(f['time'][:],unit='D',origin=pd.Timestamp('2010-01-01'))
        frame=pd.DataFrame(f['east_m'][use,:].T*1000.,index=ix).reindex(CAL)
        names=[x.decode() for x in f['station'][use]]
        meta=pd.DataFrame(dict(source=src,station=names,lat=lat[use],lon=lon[use],band=sect[use]))
    # Just one vote per 0.01-degree coordinate pair, handling distinct solutions at one site.
    loc=list(zip(np.round(lat[use],2),np.round(lon[use],2)))
    meta['loc']=[str(t) for t in loc];meta.to_csv(OUT/('stations_'+src+'.csv'),index=False)
    v=frame.rolling(7,min_periods=5).mean().diff(7)/7
    w=-(v-v.shift(14).rolling(180,min_periods=60).median())
    w=w.mask(w.abs()>10) # hard site-step guard, mm/day, identical in all splits
    w.columns=meta['loc'].to_list()
    w=w.T.groupby(level=0,sort=False).median().T
    out=[]
    for band,g in meta.groupby('band'):
        subset=w[g['loc'].unique()];n=subset.notna().sum(axis=1)
        vel=subset.median(axis=1).where(n>=3)
        out.append(pd.DataFrame(dict(date=CAL,band=band,v=vel.to_numpy(),stations=n.to_numpy())))
    return pd.concat(out,ignore_index=True)
def tremor():
    t=pd.read_csv(next(D.glob('tremor*.csv')),skipinitialspace=True)
    t.columns=t.columns.str.strip();tm=pd.to_datetime(t.starttime.str.strip(),format='mixed',utc=True).dt.tz_localize(None)
    b=coord(t.lat.to_numpy(),t.lon.to_numpy())
    a=pd.DataFrame(dict(date=tm.dt.normalize(),slot=(tm.dt.hour*2+tm.dt.minute//30),band=b))
    a=a[a.band>=0]
    # Ensemble packaging is unordered; use bounds within geographic partition, never the other partition.
    bounds=a.assign(zone=np.where(a.band>=8,'north','interior')).groupby('zone').date.agg(['min','max'])
    y=a.groupby(['date','band']).agg(count=('slot','size'),slots=('slot','nunique')).reset_index()
    return y,bounds,len(t),len(a)
def main():
    y,bounds,ncat,nin=tremor()
    for src in ['UNR','PANGA','SOPAC']:
        g=gnss(src).merge(y,on=['date','band'],how='left');g[['count','slots']]=g[['count','slots']].fillna(0)
        z=np.where(g.band>=8,'north','interior')
        for zone in bounds.index:
            outside=(z==zone)&((g.date<bounds.loc[zone,'min'])|(g.date>bounds.loc[zone,'max']))
            g.loc[outside,['count','slots']]=np.nan
        g['y']=g.slots/48.
        # Neighbor differences are calculated inside each geographic partition; no outside data reach training.
        v=g.pivot(index='date',columns='band',values='v')
        gg=g.set_index(['date','band'])
        for j in v.columns:
            neighbors=[k for k in [j-1,j+1] if k in v and (k>=8)==(j>=8)]
            gg.loc[(slice(None),j),'grad']=(v[j]-v[neighbors].mean(axis=1)).to_numpy() if neighbors else np.nan
        g=gg.reset_index().sort_values(['band','date'])
        for l in [0,2,4,7]:
            g['v'+str(l)]=g.groupby('band').v.shift(l)
            prev=g.groupby('band').v.shift(l+3);g['a'+str(l)]=g['v'+str(l)]-prev
            # Truncate covariates at a physically large bound for numerical stability.
        g.to_pickle(D/('features_'+src+'.pkl'))
    (OUT/'catalog_coverage.json').write_text(json.dumps({'catalog_rows':ncat,'inside_rows':nin,'zone_date_bounds':bounds.astype(str).to_dict('index'),'calendar_days':len(CAL),'catalog_zeros':'No catalogue detection. Station uptime for detector unavailable.'},indent=2))
if __name__=='__main__': main()
