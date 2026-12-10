"""Cross-check frozen accelerating/decelerating dates with an additional seismic catalog."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import gzip
import hashlib
import json
import time

import numpy as np
import pandas as pd
import requests
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PHASE = ROOT / "互补与取证03/P2/phase"
FEATURES = ROOT / "实测重构02/P2/data/features_UNR.pkl"
DATA = HERE / "inputs"
ENDPOINT = "https://d1a5q8bsxutjyg.cloudfront.net/api/earthquakes"
DOI = "10.1029/2021JB022986"


def download_month(bounds):
    start, stop = bounds
    whole_month = stop == start + pd.offsets.MonthBegin(1) and start.day == 1
    name = f"{start:%Y-%m}" if whole_month else f"{start:%Y%m%d}_{stop:%Y%m%d}"
    path = DATA / f"{name}.json.gz"
    split = DATA / f"{name}.split"
    def smaller_intervals():
        middle = start + pd.Timedelta(days=(stop-start).days//2)
        if middle == start:
            raise ValueError(f"Cannot resolve the saturated daily query {start}")
        records = download_month((start,middle)) + download_month((middle,stop))
        split.write_text(str(middle.date()),encoding="ascii")
        return records
    if split.exists():
        return smaller_intervals()
    params = dict(catalog=15, limit=50000, startDate=start.strftime("%Y-%m-%d"), endDate=stop.strftime("%Y-%m-%d"))
    url = requests.Request("GET", ENDPOINT, params=params).prepare().url
    if not path.exists():
        for attempt in range(3):
            try:
                response = requests.get(url, timeout=55)
                response.raise_for_status()
                raw = response.content
                records = json.loads(raw)["earthquakes"]
                if len(records) >= params["limit"]:
                    return smaller_intervals()
                path.write_bytes(gzip.compress(raw, mtime=0))
                break
            except (requests.RequestException, ValueError):
                if attempt == 2:
                    if (stop-start).days > 4:
                        return smaller_intervals()
                    raise
                time.sleep(3)
    raw = gzip.decompress(path.read_bytes())
    frame = pd.DataFrame(json.loads(raw)["earthquakes"])
    if len(frame) >= params["limit"]:
        raise ValueError("Truncated query")
    receipt = dict(file=path.name, url=url, rows=len(frame), response_sha256=hashlib.sha256(raw).hexdigest())
    if not frame.empty:
        frame["time"] = pd.to_datetime(frame.origin_time, utc=True, format="mixed").dt.tz_localize(None)
        frame = frame.loc[frame.time.between(start, stop, inclusive="left")]
    return [(receipt, frame)]


def catalog():
    DATA.mkdir(exist_ok=True)
    if not (DATA / "catalog_identity.json").exists():
        resp = requests.get(ENDPOINT.rsplit("/", 1)[0] + "/catalogs", timeout=30)
        resp.raise_for_status()
        row, = [r for r in resp.json()["catalogs"] if r["catalog_id"] == 15]
        assert row["doi"].lower() == DOI.lower()
        (DATA / "catalog_identity.json").write_text(json.dumps(row, indent=2), encoding="utf8")
    info = json.loads((DATA / "catalog_identity.json").read_text(encoding="utf8"))
    assert info["doi"].lower() == DOI.lower()
    boundaries = pd.date_range("2010-01-01", "2012-01-01", freq="MS")
    with ThreadPoolExecutor(4) as pool:
        chunks = [part for group in pool.map(download_month, zip(boundaries[:-1], boundaries[1:])) for part in group]
    pd.DataFrame([r for r,_ in chunks]).to_csv(HERE / "sources.csv", index=False)
    raw = pd.concat([g for _,g in chunks if not g.empty], ignore_index=True)
    raw = raw.drop_duplicates(["time", "latitude", "longitude"])
    all_days = set(raw.time.dt.normalize())
    lat = raw.latitude
    coast = np.interp(lat, [40.5,42,44,46,48,49,50.5], [-124.3,-124.4,-124.15,-124.05,-123.95,-124.8,-127.5])
    inside = lat.between(40.5,50.5,inclusive="left") & ((lat < 48.25) | (lat >= 48.75)) & ((raw.longitude-coast).abs() <= 1.5)
    good = raw[inside].copy()
    good["band"] = np.floor(good.latitude - 40.5).astype(int)
    good["day"] = good.time.dt.normalize()
    good["slot"] = good.time.dt.hour * 2 + good.time.dt.minute // 30
    rates = good.groupby(["band","day"]).slot.nunique()/48
    return rates, all_days, dict(records=len(raw), inside=len(good), bands=sorted(good.band.unique().tolist()),
                                 first_detection=str(raw.time.min()),last_detection=str(raw.time.max()))


def matched(block):
    clean = block.dropna(subset=["v","a3","prior","stations","y"])
    a = clean[(clean.v > 0) & (clean.a3 >= .005)]
    d = clean[(clean.v > 0) & (clean.a3 <= -.005)]
    if len(clean) < 14 or a.empty or d.empty:
        return []
    def gap(c):
        return np.abs(a[c].to_numpy()[:,None] - d[c].to_numpy())
    dv, dn, dp = gap("v"), gap("stations"), gap("prior")
    cap = np.maximum(1, np.floor(.15*(a.stations.to_numpy()[:,None]+d.stations.to_numpy())/2))
    allowed = (dv <= .08) & (dn <= cap) & (dp <= .10)
    costs = dv/.08 + dn/cap + dp/.10 + np.arange(dv.size).reshape(dv.shape)*1e-10
    matrix = np.column_stack([np.where(allowed, costs, 1e6), np.full((len(a),len(a)),100.)])
    i,j = linear_sum_assignment(matrix)
    valid = j < len(d)
    return list(zip(a.index[i[valid]],d.index[j[valid]]))


def outcome(v):
    if v.isna().any():
        return "insufficient"
    if v.min() >= .02:
        return "positive"
    if v.max() <= -.02:
        return "contrary"
    return "indeterminate"


def evaluate():
    rates, any_day, summary = catalog()
    features = pd.read_pickle(FEATURES)
    archived = pd.read_csv(PHASE/"balance.csv").set_index(["task","period"])
    windows, pairs = [], []
    for band in summary["bands"]:
        frame = features.query("band == @band").set_index("date").sort_index()
        frame = frame.reindex(pd.date_range(frame.index.min(),frame.index.max()))
        frame["a3"] = frame.v - frame.v.shift(3)
        frame["prior"] = frame.y.shift(1).rolling(14,min_periods=7).mean()
        for year in [2010,2011]:
            for epoch,doy in enumerate([16,130,244]):
                start = pd.Timestamp(year,1,1)+pd.Timedelta(days=doy-1)
                task = f"{year}_{epoch}_{band}_phase"
                for period,lag in [("future1",35),("future2",63)]:
                    days = pd.date_range(start+pd.Timedelta(days=lag),periods=21)
                    rows = []
                    for a,d in matched(frame.loc[days]):
                        ar,dr = rates.get((band,a),0.),rates.get((band,d),0.)
                        row = dict(task=task,period=period,accel_date=a,decel_date=d,pnsn=frame.at[a,"y"]-frame.at[d,"y"],
                                   lfe=ar-dr,accel_lfe=ar,decel_lfe=dr,region_active=a in any_day and d in any_day,
                                   band_active=bool(ar>0 and dr>0))
                        rows.append(row)
                    pairs.extend(rows)
                    frozen = archived.loc[task,period]
                    recon = np.mean([r["pnsn"] for r in rows]) if len(rows)>=3 else np.nan
                    assert frozen.pairs==len(rows) and np.isclose(frozen.delta,recon,atol=1e-12,equal_nan=True)
                    for support in ["region_active","band_active","calendar"]:
                        chosen = rows if support=="calendar" else [r for r in rows if r[support]]
                        row = dict(task=task,band=band,period=period,support=support,original_pairs=len(rows),kept=len(chosen))
                        for key in ["pnsn","lfe"]:
                            row[key] = np.mean([r[key] for r in chosen]) if len(chosen)>=3 else np.nan
                        windows.append(row)
    w=pd.DataFrame(windows)
    pd.DataFrame(pairs).to_csv(HERE/"paired_days.csv",index=False)
    w.to_csv(HERE/"windows.csv",index=False)
    tasks = w.groupby(["support","task"])[["pnsn","lfe"]].agg(outcome).reset_index()
    tasks.to_csv(HERE/"task_outcomes.csv",index=False)
    summary["distinct_tasks"] = tasks.task.nunique()
    summary["original_paired_days"] = len(pairs)
    summary["support"] = {}
    for label,grp in tasks.groupby("support"):
        selected=w[w.support==label]
        summary["support"][label] = dict(matched_pairs=int(selected.kept.sum()),complete=int(grp.lfe.ne("insufficient").sum()),
                                         directional_lfe=int(grp.lfe.isin(["positive","contrary"]).sum()),
                                         directional_pnsn=int(grp.pnsn.isin(["positive","contrary"]).sum()),
                                         windows=int(selected.lfe.notna().sum()),total=len(grp))
    for path in [FEATURES,PHASE/"balance.csv",DATA/"catalog_identity.json"]:
        summary.setdefault("input_sha256",{})[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    (HERE/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    evaluate()
