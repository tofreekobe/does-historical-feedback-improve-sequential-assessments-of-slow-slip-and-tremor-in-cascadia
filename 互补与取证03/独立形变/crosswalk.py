"""Descriptive overlap of locked policy horizons and actual strain coverage."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from witness import BASE, OUT, D, sha


def summarize_group(year,q,kind):
    return dict(year=year,product=kind,weeks=len(q),paired=int(q.score.notna().sum()),
                missing_witness=int(q.score.isna().sum()),gnss=float(q.west_mm_day.count()),
                both=int(q[["score","west_mm_day"]].dropna().shape[0]),
                B003_median_change_ns=q.B003_change_ns.median(),B004_median_change_ns=q.B004_change_ns.median(),
                score_median=q.score.median(),score_max=q.score.max(),positive_weeks=int(q.positive.eq(1).sum()),
                family_count=q.family.nunique(),crossing_alerts=int((q.positive.eq(1)&q.gnss_alert.eq(1)).sum()))


def crosswalk(rapid):
    p2=BASE.parent/"P2"
    rows=[]
    for tag in ["","_2026"]:
        src=p2/"phase"/("adjudications"+tag+".csv")
        meta=p2/"phase"/("evidence"+tag+".csv")
        if not src.exists():
            continue
        q=pd.read_csv(src).merge(pd.read_csv(meta)[["task","evidence_end"]],on="task",validate="one_to_one")
        for r in q[q.band.eq(7)&q.year.between(2023,2026)].itertuples():
            start=pd.Timestamp(r.evidence_end)-20*D
            for n,offset in [("future1",35),("future2",63)]:
                t=start+offset*D
                end=t+20*D
                mid=rapid[(rapid.index+3*D>=t)&(rapid.index+3*D<=end)]
                rows.append(dict(task=r.task,epoch=r.epoch,year=r.year,window=n,
                                 start=t.date(),end=end.date(),phase_valid=r.valid,
                                 phase_label=r.label if r.valid else np.nan,phase_block=r.block1 if n=="future1" else r.block2,
                                 week_centers=len(mid),strain_weeks=int(mid.score.count()),
                                 missing_witness=int(mid.score.isna().sum()),mean_score=mid.score.mean(),
                                 strain_positive=int(mid.positive.eq(1).sum()),family_ids="|".join(mid.family.dropna().unique()),
                                 same_week_high_gnss=int((mid.gnss_alert.eq(1)&mid.score.notna()).sum())))
    return pd.DataFrame(rows)


def main():
    a=pd.read_csv(OUT/"historical_weeks.csv",parse_dates=["week_start"]).set_index("week_start")
    b=pd.read_csv(OUT/"2026_weeks.csv",parse_dates=["week_start"]).set_index("week_start")
    quick=pd.read_csv(OUT/"rapid_weeks.csv",parse_dates=["week_start"]).set_index("week_start")
    strict=pd.concat([a,b])
    records=[summarize_group(year,q,kind) for fr,kind in [(strict,"2b"),(quick,"2a")]
             for year,q in fr.groupby(fr.index.year)]
    pd.DataFrame(records).to_csv(OUT/"annual_transport.csv",index=False)
    families=[]
    for kind,f in [("2b",strict),("2a",quick)]:
        for family,g in f.dropna(subset=["family"]).groupby("family"):
            families.append(dict(product=kind,family=family,first=g.index.min().date(),last=g.index.max().date(),
                                 n_positive_weeks=len(g),n_gnss=int(g.west_mm_day.count()),hits=int(g.gnss_alert.eq(1).sum())))
    pd.DataFrame(families).to_csv(OUT/"families.csv",index=False)
    cx=crosswalk(quick)
    cx.to_csv(OUT/"phase_window_overlap.csv",index=False)
    print(pd.DataFrame(records).tail(4).to_string(index=False))
    print(cx.groupby("year")[["week_centers","strain_weeks","missing_witness","strain_positive"]].sum().to_string())
    receipts=[]
    for p in sorted((BASE/"raw"/"strain").glob("*.json")):
        doc=json.loads(p.read_text())
        assert sha(p.with_suffix(""))==doc["sha256"]
        receipts.append({"file":p.with_suffix("").name,"url":doc["url"],"bytes":doc["bytes"],"sha256":doc["sha256"],
                         "retrieved_utc":doc["utc"],"last_modified":doc["headers"][1]})
    pd.DataFrame(receipts).to_csv(OUT/"sources.csv",index=False)
    return records


if __name__=="__main__":
    main()
