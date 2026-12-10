"""Secondary catalog comparison and descriptive chronology of observed tremor clusters."""
import json
import numpy as np
import pandas as pd
from witness import BASE,OUT,HIST_HASH,sha,families,rank_test,correlations

def main():
    historical=BASE.parent/"P2"/"witness_predictions.csv"
    new=BASE.parent/"P2"/"witness_2026.csv"
    assert sha(historical)==HIST_HASH
    assert sha(new)=="ea42848661a7037874d70d18739c299f8a4adb3bcebb3d17b5bd9d2c03fe5a7b"
    read=lambda f:pd.read_csv(f,parse_dates=["week_start"]).set_index("week_start")
    prev=read(historical)
    threshold=prev.loc[prev.index.year<=2016,"tremor_occupancy"].quantile(.90)
    dates=pd.concat([prev,read(new)])
    rapid=read(OUT/"rapid_weeks.csv").drop(columns="tremor_occupancy")
    rapid=rapid.join(dates[["tremor_occupancy"]])
    temp=rapid[["tremor_occupancy"]].copy()
    temp["positive"]=((temp.tremor_occupancy>=threshold)&(temp.tremor_occupancy>0)).astype(float).where(temp.tremor_occupancy.notna())
    rapid["tremor_family"]=families(temp)
    rapid.to_csv(OUT/"catalog_weeks.csv")
    fam=rapid.dropna(subset=["tremor_family"]).groupby("tremor_family")
    records=[]
    for fid,q in fam:
        records.append(dict(family=fid,first=q.index.min().date(),last=q.index.max().date(),
                            tremor_weeks=len(q),with_strain=q.score.count(),with_GNSS=q.west_mm_day.count(),
                            with_both=len(q[["score","west_mm_day"]].dropna()),mean_score=q.score.mean(),
                            max_score=q.score.max(),passing_strain=int(q.positive.eq(1).sum())))
    pd.DataFrame(records).to_csv(OUT/"catalog_families.csv",index=False)
    result={"cutoff_train":float(threshold),"new_2026_correlation":rank_test(rapid[rapid.index.year==2026],"tremor_occupancy")}
    newyear=rapid[rapid.index.year==2026]
    result["exact_2026_shifts"]={}
    for c in ["tremor_occupancy","west_mm_day","prior_week_west_mm_day"]:
        x=newyear[c].to_numpy();y=newyear.score.to_numpy();k=len(x)
        moves=[0,*range(4,k-3)]
        xs=np.array([np.roll(x,offset) for offset in moves])
        rs=correlations(xs,np.broadcast_to(y,xs.shape))
        result["exact_2026_shifts"][c]={"rank":int((rs>=rs[0]).sum()),"total":len(moves),"p_descriptive":float((rs>=rs[0]).mean())}
    for name,q in [("2023_25",rapid[rapid.index.year<2026]),("2026",rapid[rapid.index.year==2026])]:
        h=q.dropna(subset=["tremor_family"])
        result[name]={"active_weeks":len(h),"covered_weeks":int(h.score.count()),"active_families":h.tremor_family.nunique(),
                      "families_with_strain":h[h.score.notna()].tremor_family.nunique(),
                      "families_with_strain_trigger":h[h.positive.eq(1)].tremor_family.nunique()}
    (OUT/"catalog_audit.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
