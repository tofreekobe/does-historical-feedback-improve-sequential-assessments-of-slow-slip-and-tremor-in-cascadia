"""Run the locked, local strain adjudicator. Every release requires the prediction SHA."""
import argparse
import gzip
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from acquire import BASE, RAW, sha

PROTOCOL_HASH = "49235f19e0cb35b2b295ff50f84ffd88031c0ae66d58014afda409c1fc6e03b7"
HIST_HASH = "026da6a3de80a1409d6b9047d7401d5ec36baf551240bc526f62d5945d483517"
NEW_HASH = "f2f680f6cacb9ed21253c4867829e6bab8f7d1ff076aefb8bdc3e05d4d22e340"
GRID_HASH = "22c88b18b447dddd3d28d894db8feb82cae7fad4ccaef3601092f7f82f69a159"
COMP = {"B003": "2Ene", "B004": "Eee-Enn"}
OUT = BASE / "results"
EVENTS = ("2010-08-01", "2011-08-01", "2012-09-01")
SEED = 20261209
D = pd.Timedelta(days=1)


def data_year(station, year):
    archive = RAW/"strain"/f"{station}.{year}.bsm.level2.tar"
    rec = json.loads(archive.with_name(archive.name+".json").read_text())
    assert sha(archive) == rec["sha256"]
    k = COMP[station]
    with tarfile.open(archive) as tar:
        m, = [m for m in tar.getmembers() if m.name.endswith(".xml."+k+".txt.gz")]
        with gzip.GzipFile(fileobj=tar.extractfile(m)) as f:
            tab = pd.read_csv(f, sep=r"\s+", usecols=[1,4,5,6,7,8,9,10,11,13])
    tab.columns = ["date","strain","offset","sq","tide","trend","baro","pq","level","pressure"]
    ix = pd.DatetimeIndex(pd.to_datetime(tab.pop("date"),format="%Y-%m-%dT%H:%M:%S"))
    assert ix.is_unique and (ix.year==year).all() and ((ix.minute%5)==0).all() and (ix.second==0).all()
    tab.index = ix
    cols = ["strain","offset","tide","trend","baro","pressure"]
    values = tab[cols].apply(pd.to_numeric,errors="coerce")
    numbers = np.isfinite(values).all(axis=1) & values.abs().ne(999999.).all(axis=1)
    good = numbers & tab.sq.eq("g") & tab.pq.eq("g") & tab.level.eq("2b")
    signal = 1000*(values.strain+values.offset-values.tide-values.trend-values.baro)
    signal = signal.where(good).sort_index()
    original_days = int((signal.resample("D").count()>=216).sum())
    grid = signal[signal.index.minute.isin([0,30])]
    stats = grid.resample("D").agg(["median","count"])
    stats["median"] = stats["median"].where(stats["count"]>=36)
    report = dict(station=station,year=year,component=k,first=str(ix.min()),last=str(ix.max()),
                  native_rows=len(tab),good_2b=int(good.sum()),all_2a=int(tab.level.eq("2a").sum()),
                  strain_good=int(tab.sq.eq("g").sum()),pressure_good=int(tab.pq.eq("g").sum()),
                  pressure_interpolated=int(tab.pq.eq("i").sum()),original_216_days=original_days,
                  good_half_hours=int(grid.count()),valid_days=int(stats["median"].count()),
                  sha256=rec["sha256"])
    return stats["median"],report


def weeks(year):
    grid = pd.date_range(f"{year}-01-01",f"{year}-12-31",freq="W-MON")
    return grid[(grid+6*D).year==year]


def med(series,start,stop,n):
    vals=series.reindex(pd.date_range(start,stop))
    return vals.median() if vals.count()>=n else np.nan


def get_weekly(years):
    out=[]; audits=[]; days={}
    for station in COMP:
        series=[]
        for y in years:
            daily,audit=data_year(station,y)
            series.append(daily)
            audits.append(audit)
        days[station]=pd.concat(series)
    for year in years:
        for d in weeks(year):
            if year==2026 and d>pd.Timestamp("2026-11-30"):
                continue
            row={"week_start":d}
            for station,series in days.items():
                row[station+"_days"]=int(series.reindex(pd.date_range(d,d+6*D)).count())
                row[station+"_change_ns"]=med(series,d+4*D,d+6*D,2)-med(series,d,d+2*D,2)
            out.append(row)
    return pd.DataFrame(out).set_index("week_start"), pd.DataFrame(audits), days


def calibrate(wk,days):
    historical=wk[wk.index.year<=2016]
    cal={}
    for station in COMP:
        changes=[]
        for start in map(pd.Timestamp, EVENTS):
            series=days[station]
            changes.append(med(series,start+38*D,start+44*D,4)-med(series,start,start+6*D,4))
        finite=np.asarray(changes)[np.isfinite(changes)]
        assert len(finite)>=2 and np.median(finite)!=0
        x=historical[station+"_change_ns"]
        center=x.median()
        scale=(x-center).abs().median()*1.4826
        assert scale>0
        cal[station]={"component":COMP[station],"event_deltas_ns":[float(v) if np.isfinite(v) else None for v in changes],
                      "sign":int(np.sign(np.median(finite))),"center_ns":center,"scale_ns":scale,
                      "n_calibration_weeks":int(x.count())}
    score=apply_cal(historical,cal).score
    cal["score_q90"]=float(score.quantile(.90))
    cal["valid_training_weeks"]=int(score.count())
    return cal


def apply_cal(wk,cal):
    wk=wk.copy()
    for station in COMP:
        c=cal[station]
        wk[station+"_z"]=c["sign"]*(wk[station+"_change_ns"]-c["center_ns"])/c["scale_ns"]
    wk["score"]=wk[["B003_z","B004_z"]].min(axis=1,skipna=False)
    if "score_q90" in cal:
        wk["positive"]=((wk.score>=cal["score_q90"]) & (wk.score>0)).astype(float).where(wk.score.notna())
    return wk


def correlations(x,y):
    both=np.isfinite(x)&np.isfinite(y)
    a=rankdata(np.where(both,x,np.nan),axis=1,nan_policy="omit")
    b=rankdata(np.where(both,y,np.nan),axis=1,nan_policy="omit")
    a-=np.nanmean(a,axis=1,keepdims=True)
    b-=np.nanmean(b,axis=1,keepdims=True)
    scale=np.sqrt(np.nansum(a*a,axis=1)*np.nansum(b*b,axis=1))
    return np.divide(np.nansum(a*b,axis=1),scale,out=np.full(len(a),np.nan),where=scale>0)


def rank_test(table, col):
    x=table[col].to_numpy(float); y=table.score.to_numpy(float)
    n=int((np.isfinite(x)&np.isfinite(y)).sum())
    if n<8 or np.nanstd(x)==0:
        return {"n":n,"rho":None,"shift_p":None,"block_ci":None}
    rng=np.random.default_rng(SEED)
    point=correlations(x[None,:],y[None,:])[0]
    if not np.isfinite(point):
        return {"n":n,"rho":None,"shift_p":None,"block_ci":None}
    blocks=[np.where(table.index.year==yr)[0] for yr in np.unique(table.index.year)]
    null=[]
    for start in range(0,4999,250):
        size=min(250,4999-start)
        shift=np.zeros((size,len(x)))
        for idx in blocks:
            k=len(idx)
            offsets=rng.integers(4,k-3,size=size)
            shift[:,idx]=x[idx[(np.arange(k)[None,:]-offsets[:,None])%k]]
        null.extend(correlations(shift,np.broadcast_to(y,shift.shape)))
    null=np.asarray(null); finite=np.isfinite(null)
    ci=[]
    for start in range(0,1999,250):
        size=min(250,1999-start)
        samples=[]
        for idx in blocks:
            k=len(idx)
            starts=rng.integers(0,k,size=(size,(k+3)//4))
            samples.append(idx[((starts[:,:,None]+np.arange(4))%k).reshape(size,-1)[:,:k]])
        i=np.concatenate(samples,axis=1)
        ci.extend(correlations(x[i],y[i]))
    limits=np.nanquantile(ci,[.025,.975]).tolist() if np.isfinite(ci).any() else None
    return {"n":n,"rho":float(point),"shift_p":float((1+sum(null[finite]>=point))/(1+finite.sum())),
            "block_ci":limits,"null_available":int(finite.sum())}


def families(frame):
    positive=frame.index[frame.positive.eq(1)]
    groups=[]
    for d in positive:
        if not groups or d-groups[-1][-1]>21*D:
            groups.append([])
        groups[-1].append(d)
    ids=pd.Series(pd.NA,index=frame.index,dtype="string")
    for group in groups:
        ids.loc[group]="F"+group[0].strftime("%Y%m%d")
    return ids


def metrics(frame,col,threshold):
    valid=frame.score.notna() & frame[col].notna()
    alerts=(frame[col]>=threshold)&valid
    det=(frame.positive==1)&valid
    fam=frame.loc[det,"family"].dropna().unique()
    return {"calendar_weeks":len(frame),"witness_weeks":int(frame.score.count()),
            "predictor_weeks":int(frame[col].count()),"coobserved_weeks":int(valid.sum()),
            "positive_coobserved":int(det.sum()),"alert_weeks":int(alerts.sum()),
            "hits":int((alerts&det).sum()),"false_alert_weeks":int((alerts&~det).sum()),
            "families_all":int(frame.family.nunique()),"families_with_predictor":len(fam),
            "hit_families":int(frame.loc[alerts&det,"family"].nunique())}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("period",choices=["historical","2026"])
    ap.add_argument("--predictions",type=Path,required=True)
    ap.add_argument("--hash",required=True)
    args=ap.parse_args()
    assert sha(BASE/"盲验协议.md")==PROTOCOL_HASH
    assert sha(BASE/"开发期采样修订.md")==GRID_HASH
    assert sha(args.predictions)==args.hash.lower()
    assert args.hash.lower()==(HIST_HASH if args.period=="historical" else NEW_HASH)
    OUT.mkdir(exist_ok=True)
    name=args.period
    pred=pd.read_csv(args.predictions,parse_dates=["week_start"]).set_index("week_start")
    assert pred.index.is_unique and (pred.index.dayofweek==0).all()
    if name=="2026":
        assert set(pred.index.year)=={2026}
    wk,audits,days=get_weekly(range(2010,2026) if name=="historical" else [2026])
    if name=="historical":
        cal=calibrate(wk,days)
        cal["gnss_q90"]=float(pred.loc[pred.index.year<=2016,"west_mm_day"].quantile(.90))
        (OUT/"calibration.json").write_text(json.dumps(cal,indent=2),encoding="utf8")
    else:
        cal=json.loads((OUT/"calibration.json").read_text())
    frame=apply_cal(wk,cal).join(pred,how="left")
    frame["family"]=families(frame)
    frame["gnss_alert"]=(frame.west_mm_day>=cal["gnss_q90"]).astype(float).where(frame.west_mm_day.notna())
    frame.to_csv(OUT/(name+"_weeks.csv"),index_label="week_start")
    audits.to_csv(OUT/(name+"_source_qc.csv"),index=False)
    periods={"dev":(2010,2016),"diagnostic":(2017,2022),"holdout":(2023,2025)} if name=="historical" else {"new2026":(2026,2026)}
    summary={}
    for key,(a,b) in periods.items():
        table=frame[(frame.index.year>=a)&(frame.index.year<=b)]
        summary[key]={"metrics":metrics(table,"west_mm_day",cal["gnss_q90"]),
                      "correlations":{col:rank_test(table,col) for col in ["west_mm_day","prior_week_west_mm_day","tremor_occupancy"] if col in table}}
    summary["release"]={"utc":datetime.now(timezone.utc).isoformat(),"predictions":str(args.predictions.resolve()),
                        "prediction_sha256":sha(args.predictions),"protocol_sha256":PROTOCOL_HASH,"grid_amendment_sha256":GRID_HASH,
                        "calibration_sha256":sha(OUT/"calibration.json"),"code_sha256":sha(Path(__file__))}
    (OUT/(name+"_audit.json")).write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
