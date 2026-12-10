"""Describe observed daily strain on the predictor's frozen, unmodified matched dates."""
import json
import numpy as np
import pandas as pd
from rapid import BASE,OUT,CAL_HASH,COMP,D,sha,station_days


def main():
    ph=BASE.parent/"P2"/"phase"
    specs={"":"b3608e95be03371a71a2e3b036b40b6c1bb09bb04ff4aea72c7777af87233ac4"}
    ext=ph/"band7_matched_dates_2026.csv"
    if ext.exists():
        specs["_2026"]="fb2b30dc6cbdecc6d7a8c86f909381deb41821410a49f5e63c0bc19b2b52d9f5"
    assert sha(BASE/"配对日期核查.md")=="5476cd25be53e7668ddfcb562f76917cc48d9e000ef8a6edd5c93af1c803c513"
    assert sha(OUT/"calibration.json")==CAL_HASH
    cal=json.loads((OUT/"calibration.json").read_text())
    pairs=[]; spectra=[]
    for suffix,expected in specs.items():
        f=ph/("band7_matched_dates"+suffix+".csv")
        assert sha(f)==expected
        rows=pd.read_csv(f,parse_dates=["accel_date","decel_date"])
        balances=pd.read_csv(ph/("balance"+suffix+".csv"))
        mask=balances.task.str.match(r"202[3-6]_[0-9]+_7_phase$")
        spectra.append(balances[mask][["task","period","pairs","delta"]])
        rows["matched_file_sha256"]=expected
        pairs.append(rows)
    df=pd.concat(pairs,ignore_index=True)
    q=pd.concat(spectra,ignore_index=True)
    years=sorted(df.accel_date.dt.year.unique())
    for station in COMP:
        days=pd.concat([station_days(station,year)[0] for year in years]).sort_index()
        days=days.reindex(pd.date_range(days.index.min(),days.index.max()))
        changes=cal[station]["sign"]*days.diff()
        for key in ("accel","decel"):
            df[station+"_"+key+"_increment_ns_day"]=df[key+"_date"].map(changes)
        df[station+"_difference"]=df[station+"_accel_increment_ns_day"]-df[station+"_decel_increment_ns_day"]
    d1=df.B003_difference;d2=df.B004_difference
    df["complete"]=d1.notna()&d2.notna()
    df["both_positive"]=df.complete&(d1>0)&(d2>0)
    df["both_negative"]=df.complete&(d1<0)&(d2<0)
    df["same_week"]=(df.accel_date-df.accel_date.dt.weekday*D)==(df.decel_date-df.decel_date.dt.weekday*D)
    df["signs"]=np.select([~df.complete,df.both_positive,df.both_negative,(d1==0)|(d2==0)],
                         ["missing","++","--","zero"],default="opposed")
    df.to_csv(OUT/"phase_daily_pairs.csv",index=False)
    valid=df.complete
    for station in COMP:
        df.loc[~valid,station+"_difference"]=np.nan
    g=df.groupby(["task","period"]).agg(received=("complete","size"),complete=("complete","sum"),
            same_week=("same_week","sum"),both_positive=("both_positive","sum"),both_negative=("both_negative","sum"),
            B003_delta=("B003_difference","mean"),B004_delta=("B004_difference","mean")).reset_index()
    g=q.merge(g,on=["task","period"],how="left",validate="one_to_one")
    for c in ["received","complete","same_week","both_positive","both_negative"]:
        g[c]=g[c].fillna(0).astype(int)
    assert (g.pairs==g.received).all()
    g["eligible"]=(g.complete>=3)&g.delta.notna()
    g.loc[~g.eligible,["B003_delta","B004_delta"]]=np.nan
    g["epoch"]=g.task.str.extract(r"(\d+_\d+)_")
    g["year"]=g.epoch.str[:4].astype(int)
    g.to_csv(OUT/"phase_daily_windows.csv",index=False)
    future=g[g.period!="query"]
    out=[]
    for name,start,stop in [("2023_2025",2023,2025),("2026",2026,2026)]:
        h=future[future.year.between(start,stop)]
        if not len(h):continue
        eligible=h[h.eligible]
        ep=eligible.groupby("epoch")[["B003_delta","B004_delta"]].mean()
        two=eligible.groupby("epoch").size().eq(2)
        out.append(dict(period=name,calendar_epochs=h.epoch.nunique(),two_qualified_windows=int(two.sum()),
                        windows=len(h),qualified=len(eligible),supplied_pairs=int(h.received.sum()),valid_pairs=int(h.complete.sum()),
                        pairs_in_qualified=int(eligible.complete.sum()),same_week_pairs=int(h.same_week.sum()),
                        both_positive_pairs=int(eligible.both_positive.sum()),both_negative_pairs=int(eligible.both_negative.sum()),
                        window_mean_pos_both=int(((eligible.B003_delta>0)&(eligible.B004_delta>0)).sum()),
                        window_mean_neg_both=int(((eligible.B003_delta<0)&(eligible.B004_delta<0)).sum()),
                        represented_epochs=len(ep),epoch_median_B003_ns_day=ep.B003_delta.median(),epoch_median_B004_ns_day=ep.B004_delta.median()))
    pd.DataFrame(out).to_csv(OUT/"phase_daily_summary.csv",index=False)
    print(pd.DataFrame(out).to_string(index=False))


if __name__=="__main__":
    main()
