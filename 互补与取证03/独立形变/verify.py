"""Re-derive every headline rank by scipy and independently evaluate sample strain weeks."""
import gzip
import json
import tarfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from witness import BASE,RAW,OUT,COMP,sha

def raw_week(station,week):
    yr=week.year
    f=RAW/"strain"/f"{station}.{yr}.bsm.level2.tar"
    with tarfile.open(f) as src:
        member,=[m for m in src.getmembers() if m.name.endswith(".xml."+COMP[station]+".txt.gz")]
        with gzip.GzipFile(fileobj=src.extractfile(member)) as z:
            a=pd.read_csv(z,sep=r"\s+",index_col="date",parse_dates=True)
    a=a.loc[week:week+pd.Timedelta(days=7)-pd.Timedelta(seconds=1)]
    a=a[(a.index.minute%30==0)&a.strain_quality.eq("g")&a.atmp_c_quality.eq("g")&a.level.eq("2a")]
    nums=a[[COMP[station]+"(mstrain)","s_offset","tide_c","detrend_c","atmp_c","atmp"]]
    nums=nums[np.isfinite(nums).all(axis=1)&nums.abs().ne(999999).all(axis=1)]
    ns=1000*(nums.iloc[:,0]+nums.iloc[:,1]-nums.iloc[:,2:5].sum(axis=1))
    by=ns.resample("D").agg(["median","count"]).reindex(pd.date_range(week,periods=7))
    day=by["median"].where(by["count"]>=36)
    left,right=day.iloc[:3],day.iloc[4:]
    return right.median()-left.median() if min(left.count(),right.count())>=2 else np.nan

def main():
    table=pd.read_csv(OUT/"catalog_weeks.csv",parse_dates=["week_start"]).set_index("week_start")
    rapid=json.loads((OUT/"rapid_audit.json").read_text())
    catalog=json.loads((OUT/"catalog_audit.json").read_text())
    count=0
    for name,q in [("2023_2025",table[table.index.year<2026]),("2026",table[table.index.year==2026])]:
        rs=rapid[name]["correlations"].copy()
        if name=="2026":rs["tremor_occupancy"]=catalog["new_2026_correlation"]
        for c,stats in rs.items():
            paired=q[["score",c]].dropna()
            assert len(paired)==stats["n"] and abs(spearmanr(paired.score,paired[c]).statistic-stats["rho"])<1e-10
            count+=1
    for date in pd.to_datetime(["2023-04-03","2024-08-12","2025-01-13","2026-06-22"]):
        for s in COMP:
            assert np.isclose(raw_week(s,date),table.loc[date,s+"_change_ns"],equal_nan=True)
    assert (table[["B003_z","B004_z"]].min(axis=1,skipna=False)-table.score).abs().max()<1e-11
    assert not table.positive.eq(1).any()
    pairs=pd.read_csv(OUT/"phase_daily_pairs.csv")
    assert len(pairs)==92 and pairs.groupby(["task","period","accel_date"]).size().max()==1
    assert pairs.groupby(["task","period","decel_date"]).size().max()==1
    assert len(pd.read_csv(OUT/"sources.csv"))==36
    out={"independent_scipy_correlations":count,"raw_week_station_checks":8,
         "matched_pairs":len(pairs),"rapid_score_positive_weeks":0,
         "files":{str(p.relative_to(BASE)):sha(p) for folder in [BASE,OUT] for p in sorted(folder.glob("*"))
                  if p.is_file() and p.name!="verification.json"}}
    (OUT/"verification.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf8")
    print("6 rank correlations; 8 independently recomputed station-weeks; 92 unique within-window pairs; 36 receipts.")

if __name__=="__main__":
    main()
