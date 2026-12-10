"""Build the acquisition archive and separated future adjudication tables."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

P=Path(__file__).resolve().parent
OLD=P.parents[1]/'实测重构02'/'P2'
FILES=['features_UNR.pkl','features_PANGA.pkl']
SOURCES=['local','tremor','spatial','alternate']
def digest(p):
    with open(p,'rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def freeze(name,obj):
    value=json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)
    dst=P/name
    if dst.exists() and dst.read_text(encoding='utf8')!=value:raise ValueError('Frozen mismatch: '+name)
    dst.write_text(value,encoding='utf8')
def read_data(path=None):
    if path:
        g=pd.read_csv(path,parse_dates=['date'])
        if not {'date','band','v','y','stations'}<=set(g):raise ValueError('date, band, v, y, stations required')
        if 'v_alt' not in g:g['v_alt']=np.nan
    else:
        g=pd.read_pickle(OLD/'data'/FILES[0])[['band','date','v','y','stations','grad']]
        alt=pd.read_pickle(OLD/'data'/FILES[1])[['band','date','v']].rename(columns={'v':'v_alt'})
        g=g.merge(alt,how='left',on=['band','date'],validate='one_to_one')
    assert not g.duplicated(['band','date']).any()
    frames=[]
    for band,m in g.groupby('band'):
        m=m.set_index('date').sort_index().reindex(pd.date_range(g.date.min(),g.date.max()))
        m['band']=band
        frames.append(m.rename_axis('date').reset_index())
    g=pd.concat(frames,ignore_index=True)
    if 'grad' not in g:
        mat=g.pivot(index='date',columns='band',values='v')
        gg=[]
        for band in mat:
            neigh=[k for k in (band-1,band+1) if k in mat and (k>=8)==(band>=8)]
            diff=mat[band]-mat[neigh].mean(axis=1) if neigh else mat[band]*np.nan
            gg.append(diff.rename('grad').rename_axis('date').reset_index().assign(band=band))
        g=g.merge(pd.concat(gg),on=['date','band'],validate='one_to_one')
    return g.sort_values(['band','date']).reset_index(drop=True)

def weekly(g,extension=False):
    q=g[g.band==7][['date','v','y']].copy()
    q['week_start']=q.date-pd.to_timedelta(q.date.dt.weekday,unit='D')
    a=q.groupby('week_start').agg(west_mm_day=('v','mean'),tremor_occupancy=('y','mean'),gnss_days=('v','count'),tremor_days=('y','count'),calendar_days=('date','size'))
    a.loc[a.gnss_days<5,'west_mm_day']=np.nan
    a.loc[a.tremor_days<5,'tremor_occupancy']=np.nan
    a['prior_week_west_mm_day']=a.west_mm_day.shift(1)
    end=a.index+pd.Timedelta(days=6)
    a=a[(a.index.year==end.year)&(a.calendar_days==7)]
    if extension:a=a[(a.index.year==2026)&(a.index<=pd.Timestamp('2026-11-30'))]
    else:a=a[a.index.year<=2025]
    a.insert(0,'band',7)
    filename='witness_2026.csv' if extension else 'witness_predictions.csv'
    p=P/filename
    payload=a.to_csv(index=True,float_format='%.12g',lineterminator='\n').encode('utf8')
    if p.exists() and p.read_bytes()!=payload:raise ValueError('Witness lock mismatch')
    p.write_bytes(payload)
    freeze(filename+'.lock.json',dict(file=filename,sha256=digest(p),protocol=digest(P/'protocol.json'),rows=len(a),prediction='Positive rank association with stronger local two-site same-phase strain amplitude; prior week sensitivity.'))
    print(filename,len(a),digest(p))
def add_terms(g):
    g=g.copy()
    terms=[]
    for lag in [0,2,4,7]:
        v=g.groupby('band').v.shift(lag).clip(-2,2)
        a=v-g.groupby('band').v.shift(lag+3).clip(-2,2)
        grad=g.groupby('band').grad.shift(lag).clip(-2,2)
        for label,arr in [('west',v.clip(lower=0)),('accel',a),('gain',v.clip(lower=0)*np.sign(a)),
                          ('contrast',v.clip(lower=0)*np.sign(grad)),('gradient',grad.clip(lower=0)),
                          ('interaction',v.clip(lower=0)*grad.clip(lower=0))]:
            key=f'{label}_{lag}';g[key]=arr;terms.append(key)
        if lag==4:g['anchor']=v
    return g,terms
def contrast(x,y):
    ok=np.isfinite(x)&np.isfinite(y)
    if sum(ok)<14:return np.nan
    x=x[ok];y=y[ok];n=len(x)//3
    # Rank groups of equal size. Include their boundary ties only when groups remain disjoint.
    order=np.argsort(x,kind='stable');low=x[order[n-1]];high=x[order[-n]]
    if high<=low:return np.nan
    a=y[x<=low];b=y[x>=high]
    return b.mean()-a.mean() if min(len(a),len(b))>=4 else np.nan
def select_formula(g,terms):
    rows=[]
    p=g[(g.band<8)&g.date.dt.year.between(2010,2013)]
    for t in terms:
        annual=[]
        for _,yr in p.groupby(p.date.dt.year):
            diffs=[contrast(seg[t].to_numpy(),seg.y.to_numpy()) for _,seg in yr.groupby('band')]
            finite=[d for d in diffs if np.isfinite(d)]
            annual.append(np.mean(finite) if finite else np.nan)
        if np.isfinite(annual).all():
            sign=1 if np.median(annual)>=0 else -1
            score=np.median(sign*np.array(annual)) if (np.array(annual)*sign>0).all() else -100
            rows.append(dict(term=t,sign=sign,score=score,annual=annual))
    rows.sort(key=lambda r:(-r['score'],r['term']));assert rows
    pd.DataFrame(rows).to_csv(P/'development_formulas.csv',index=False)
    return {'term':rows[0]['term'],'sign':rows[0]['sign'],'trained_on':'2010–13 bands 0–7','candidate_count':len(terms)}
def make_archive(g,spec,tag=''):
    evidence=[];judgments=[]
    for band,group in g.groupby('band'):
        m=group.set_index('date')
        for year in sorted(set(m.index.year)):
            if tag and year!=2026:continue
            for order,start in enumerate([16,130,244]):
                first=pd.Timestamp(year,1,1)+pd.Timedelta(days=start-1); dates=pd.date_range(first,periods=84)
                if dates[-1]>g.date.max():continue
                cell=m.reindex(dates)
                for expr,term,sign in [('anchor','anchor',1),('open',spec['term'],spec['sign'])]:
                    unit=f'{year}_{order}_{band}_{expr}';base=dict(task=unit,year=year,epoch=f'{year}_{order}',season=order,band=band,expr=expr)
                    early=cell.iloc[:21];entry=dict(**base,evidence_end=dates[20],release=dates[83])
                    for source,col in zip(SOURCES,['v','y','grad','v_alt']):
                        vec=early[col].to_numpy();ok=np.isfinite(vec)
                        entry['ok_'+source]=int(ok.sum()>=14)
                        for lab,val in zip(['mean','sd','change'],[np.nanmean(vec) if ok.any() else np.nan,np.nanstd(vec) if ok.any() else np.nan,np.nanmean(vec[-7:])-np.nanmean(vec[:7]) if np.isfinite(vec[-7:]).any() and np.isfinite(vec[:7]).any() else np.nan]):
                            entry[source+'_'+lab]=val
                    entry['early_contrast']=contrast(early[term].to_numpy()*sign,early.y.to_numpy())
                    entry['needs_spatial']=int(term.startswith(('contrast','gradient','interaction')))
                    evidence.append(entry)
                    z=[contrast(cell.iloc[i:i+21][term].to_numpy()*sign,cell.iloc[i:i+21].y.to_numpy()) for i in [35,63]]
                    valid=np.isfinite(z).all()
                    label=(1 if min(z)>=.02 else -1 if max(z)<=-.02 else 0) if valid else 0
                    judgments.append(dict(**base,block1=z[0],block2=z[1],valid=int(valid),label=label,witness1_start=dates[35],witness2_end=dates[83]))
    pd.DataFrame(evidence).to_csv(P/('evidence'+tag+'.csv'),index=False)
    outcome=pd.DataFrame(judgments)
    outcome.to_csv(P/('adjudications'+tag+'.csv'),index=False)
    if not tag:
        for cutoff in (2022,2025):
            outcome[(outcome.year<=cutoff)&(outcome.band<8)].to_csv(P/f'adjudications_train_to_{cutoff}.csv',index=False)
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--extension',type=Path);cli.add_argument('--weekly-only',action='store_true');args=cli.parse_args()
    data=read_data(args.extension);weekly(data,bool(args.extension))
    if not args.weekly_only:
        data,terms=add_terms(data)
        if args.extension:spec=json.loads((P/'open_formula.lock.json').read_text())
        else:
            spec=select_formula(data,terms);freeze('open_formula.lock.json',spec)
            freeze('source.lock.json',{n:digest(OLD/'data'/n) for n in FILES})
        make_archive(data,spec,'_2026' if args.extension else '')

