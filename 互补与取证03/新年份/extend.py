"""Pinned public extracts for a spatially matched, new-calendar-year archive replay."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime, timezone
import argparse
import gzip
import hashlib
import io
import json
import subprocess

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / '实测重构02' / 'P2'
META = pd.read_csv(OLD / 'outputs' / 'stations_UNR.csv')
CAL = pd.date_range('2025-01-01', '2026-12-06')
FINAL = CAL[CAL.year == 2026]
RAW = HERE / '档案截取'
RAW.mkdir(exist_ok=True)


def fetch(url):
    cmd = ['curl.exe' if __import__('os').name == 'nt' else 'curl', '-fsSL', '--retry', '2',
           '--connect-timeout', '10', '--max-time', '70', url]
    proc = subprocess.run(cmd, capture_output=True)
    return proc.stdout, dict(url=url, retrieved_utc=datetime.now(timezone.utc).isoformat(),
                             returncode=proc.returncode, error=proc.stderr.decode(errors='replace')[-450:],
                             sha256=hashlib.sha256(proc.stdout).hexdigest(), original_bytes=len(proc.stdout))


def station(site):
    site = site.upper()
    target = RAW / (site + '.tenv3.gz')
    receipt = target.with_suffix('.json')
    if not receipt.exists():
        data, info = fetch(f'https://geodesy.unr.edu/gps_timeseries/IGS20/tenv3/IGS20/{site}.tenv3')
        if info['returncode'] == 0:
            lines = data.splitlines()
            if not lines or b'MJD' not in lines[0]:
                raise ValueError(f'Unexpected NGL header for {site}')
            records = [ln for ln in lines[1:] if ln.split()[1][:2] in (b'25',b'26')]
            extract = b'\n'.join([lines[0]] + records) + b'\n'
            target.write_bytes(gzip.compress(extract, mtime=0))
            info.update(year_rows=len(records), extract_sha256=hashlib.sha256(extract).hexdigest())
        receipt.write_text(json.dumps(info,indent=2),encoding='utf8')
    if not target.exists():
        return None
    packed = gzip.decompress(target.read_bytes())
    assert hashlib.sha256(packed).hexdigest() == json.loads(receipt.read_text())['extract_sha256']
    x = pd.read_csv(io.BytesIO(packed),sep=r'\s+',usecols=[3,6,7,8])
    if x.empty:
        return None
    x.columns = ['mjd','meridian','int_e','frac_e']
    x.index = pd.to_datetime(x.mjd,unit='D',origin='1858-11-17')
    x = x[~x.index.duplicated(keep=False)].sort_index()
    east = (x.int_e+x.frac_e)*1000
    # Estimate velocity only within the same reference meridian.
    group = x.meridian.ne(x.meridian.shift()).cumsum()
    out = pd.Series(np.nan,index=CAL,name=site)
    for _, seg in east.groupby(group):
        seg = seg.reindex(pd.date_range(seg.index.min(), seg.index.max()))
        vel = seg.rolling(7, min_periods=5).mean().diff(7)/7
        west = -(vel-vel.shift(14).rolling(180,min_periods=60).median())
        ix = out.index.intersection(west.index)
        out.loc[ix] = west.loc[ix].where(west.loc[ix].abs()<=10)
    return out


def gnss():
    stations=META.drop_duplicates('station')
    with ThreadPoolExecutor(8) as pool:
        series=list(pool.map(station,stations.station))
    obs=pd.concat([s for s in series if s is not None],axis=1)
    bands=[]
    for band,sta in META.groupby('band'):
        cols=[s for s in sta.station.str.upper() if s in obs]
        if not cols:
            bands.append(pd.DataFrame(dict(date=CAL,band=band,stations=0,v=np.nan)))
            continue
        block=obs[cols].copy()
        block.columns=[tuple(x) for x in sta.assign(key=sta.station.str.upper()).set_index('key').loc[cols,['lat','lon']].round(2).to_numpy()]
        block=block.T.groupby(level=0,sort=False).median().T
        count=block.notna().sum(axis=1)
        bands.append(pd.DataFrame(dict(date=CAL,band=band,stations=count.to_numpy(),
                                       v=block.median(axis=1).where(count>=3).to_numpy())))
    features=pd.concat(bands).sort_values(['band','date'])
    grid=features.pivot(index='date',columns='band',values='v')
    for band in grid.columns:
        nearby=[k for k in (band-1,band+1) if k in grid and (k>=8)==(band>=8)]
        features.loc[features.band==band,'grad']=(grid[band]-grid[nearby].mean(axis=1)).values
    subset=features[features.date.dt.year==2026]
    subset.to_csv(HERE/'gnss_2026.csv',index=False)
    old=pd.read_pickle(OLD/'data'/'features_UNR.pkl')
    common=features[features.date.dt.year==2025].merge(old[['date','band','v']],on=['date','band'],suffixes=('_ngl','_crescent')).dropna(subset=['v_ngl','v_crescent'])
    common.groupby('band').apply(lambda a: pd.Series(dict(n=len(a),pearson=a.v_ngl.corr(a.v_crescent),median_abs_diff=(a.v_ngl-a.v_crescent).abs().median())),include_groups=False).to_csv(HERE/'overlap_2025.csv')
    receipts=[json.loads(p.read_text()) for p in RAW.glob('*.tenv3.json')]
    print('GNSS ready. rows, valid station-days, requests, successful:',len(subset),int(subset.v.notna().sum()),len(receipts),sum(r['returncode']==0 for r in receipts))


def tremor():
    counts=[]
    for first in pd.date_range(FINAL[0],FINAL[-1],freq='MS'):
        last=min(FINAL[-1],first+pd.offsets.MonthEnd(0))
        url=(f'https://tremorapi.pnsn.org/api/v3.0/events?starttime={first:%Y-%m-%d}T00:00:00'
             f'&endtime={last:%Y-%m-%d}T23:59:59&format=json')
        path=RAW/('PNSN_'+first.strftime('%Y%m')+'.json.gz')
        receipt=path.with_suffix('.receipt.json')
        if not receipt.exists():
            data,info=fetch(url)
            if not info['returncode']:
                cat=json.loads(data)
                assert 'features' in cat
                path.write_bytes(gzip.compress(data,mtime=0))
            receipt.write_text(json.dumps(info,indent=2),encoding='utf8')
        days=pd.date_range(first,last)
        mi=pd.MultiIndex.from_product([days,range(10)],names=['date','band'])
        if not path.exists():
            counts.append(pd.DataFrame(index=mi,columns=['count','slots','y'],dtype=float))
            continue
        data=gzip.decompress(path.read_bytes())
        assert hashlib.sha256(data).hexdigest()==json.loads(receipt.read_text())['sha256']
        obj=json.loads(data)
        items=obj['features']
        if 'count' in obj: assert len(items)==int(obj['count'])
        rows=[]
        for item in items:
            prop=item['properties']
            timestamp=prop.get('time') or prop.get('starttime')
            if not timestamp: raise KeyError(sorted(prop))
            t=pd.to_datetime(timestamp,utc=True).tz_convert(None)
            lon,lat=item['geometry']['coordinates'][:2]
            coast=np.interp(lat,[40.5,42,44,46,48,49,50.5],[-124.3,-124.4,-124.15,-124.05,-123.95,-124.8,-127.5])
            if 40.5<=lat<50.5 and (lat<48.25 or lat>=48.75) and abs(lon-coast)<=1.5:
                rows.append((t.normalize(),int(np.floor(lat-40.5)),t.hour*2+t.minute//30))
        z=pd.DataFrame(rows,columns=['date','band','slot'])
        q=z.groupby(['date','band']).slot.agg(count='size',slots='nunique').reindex(mi,fill_value=0)
        q['y']=q.slots/48
        counts.append(q)
    g=pd.read_csv(HERE/'gnss_2026.csv',parse_dates=['date'])
    out=g.merge(pd.concat(counts).reset_index(),on=['date','band'],validate='one_to_one')
    out.to_csv(HERE/'archive_2026.csv',index=False)
    print('Wrote combined 2026 replay archive',len(out),'rows.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('part',choices=['gnss','tremor'])
    args=parser.parse_args()
    (gnss if args.part=='gnss' else tremor)()

