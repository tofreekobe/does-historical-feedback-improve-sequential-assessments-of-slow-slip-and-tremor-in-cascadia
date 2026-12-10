"""Read only the sealed rapid-product sensitivity periods; retain the strict results."""
import gzip
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from witness import (BASE,RAW,OUT,COMP,HIST_HASH,NEW_HASH,PROTOCOL_HASH,GRID_HASH,D,
                     apply_cal,families,med,metrics,rank_test,sha,weeks)

RAPID_HASH="2c192f148f92aae192e5ee11ba805cb8f07f13e347dc3938b5e084011fc1f612"
CAL_HASH="041422f57f22d9f7886cc99975e45a01d43f5f0928bf0eeb7c764f5027ee6b24"


def station_days(station,year):
    archive=RAW/"strain"/f"{station}.{year}.bsm.level2.tar"
    receipt=json.loads(archive.with_name(archive.name+".json").read_text())
    assert sha(archive)==receipt["sha256"]
    series={}
    seen=set()
    with tarfile.open(archive) as tar:
        member,=[m for m in tar.getmembers() if m.name.endswith(".xml."+COMP[station]+".txt.gz")]
        with gzip.GzipFile(fileobj=tar.extractfile(member)) as f:
            next(f)
            for line in f:
                c=line.split()
                if c[1][14:16] not in (b"00",b"30") or c[1][17:19]!=b"00":
                    continue
                assert c[1] not in seen
                seen.add(c[1])
                if c[6]!=b"g" or c[10]!=b"g" or c[11]!=b"2a":
                    continue
                v=np.array([float(c[k]) for k in (4,5,7,8,9,13)])
                if not np.isfinite(v).all() or (np.abs(v)==999999).any():
                    continue
                value=1000*(v[0]+v[1]-v[2]-v[3]-v[4])
                series.setdefault(c[1][:10].decode("ascii"),[]).append(value)
    out=pd.Series({pd.Timestamp(d):np.median(values) for d,values in series.items() if len(values)>=36},dtype=float)
    return out,{"station":station,"year":year,"nominal_half_hours_present":len(seen),
                "good_2a_half_hours":sum(map(len,series.values())),"good_days":len(out),"sha256":receipt["sha256"]}


def main():
    assert sha(BASE/"快速解附属检验.md")==RAPID_HASH and sha(BASE/"盲验协议.md")==PROTOCOL_HASH
    assert sha(BASE/"开发期采样修订.md")==GRID_HASH and sha(OUT/"calibration.json")==CAL_HASH
    seals={"historical":("witness_predictions.csv",HIST_HASH),"2026":("witness_2026_gnss_only.csv",NEW_HASH)}
    pred=[]
    for fn,h in seals.values():
        f=BASE.parent/"P2"/fn
        assert sha(f)==h
        pred.append(pd.read_csv(f,parse_dates=["week_start"]).set_index("week_start"))
    pred=pd.concat(pred)
    cal=json.loads((OUT/"calibration.json").read_text())
    rows=[];qc=[]
    for yr in range(2023,2027):
        data={}
        for s in COMP:
            data[s],audit=station_days(s,yr)
            qc.append(audit)
        for date in weeks(yr):
            if yr==2026 and date>pd.Timestamp("2026-11-30"):
                continue
            row={"week_start":date}
            for s,x in data.items():
                row[s+"_days"]=x.reindex(pd.date_range(date,date+6*D)).count()
                row[s+"_change_ns"]=med(x,date+4*D,date+6*D,2)-med(x,date,date+2*D,2)
            rows.append(row)
    frame=apply_cal(pd.DataFrame(rows).set_index("week_start"),cal).join(pred)
    frame["family"]=families(frame)
    frame["gnss_alert"]=(frame.west_mm_day>=cal["gnss_q90"]).astype(float).where(frame.west_mm_day.notna())
    frame.to_csv(OUT/"rapid_weeks.csv")
    pd.DataFrame(qc).to_csv(OUT/"rapid_qc.csv",index=False)
    summary={}
    for label,table in [("2023_2025",frame[frame.index.year<2026]),("2026",frame[frame.index.year==2026])]:
        summary[label]={"metrics":metrics(table,"west_mm_day",cal["gnss_q90"]),
                        "correlations":{col:rank_test(table,col) for col in ["west_mm_day","prior_week_west_mm_day","tremor_occupancy"] if table[col].notna().any()}}
    summary["release"]={"utc":datetime.now(timezone.utc).isoformat(),"protocol_sha256":RAPID_HASH,
                        "calibration_sha256":CAL_HASH,"predictions":seals,"code_sha256":sha(Path(__file__))}
    (OUT/"rapid_audit.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
