"""Audit successive training-only formula rankings. These diagnostic proposals are never activated."""
import hashlib,json
import numpy as np,pandas as pd
from prepare import P,read_data,add_terms,contrast,digest
def rank(g,terms):
    cols=[]
    for year,yr in g[g.band<8].groupby(g.date.dt.year):
        for band,seg in yr.groupby('band'):
            y=seg.y.to_numpy()
            for t in terms:cols.append((year,band,t,contrast(seg[t].to_numpy(),y)))
    frame=pd.DataFrame(cols,columns=['year','band','term','contrast'])
    return frame.groupby(['year','term']).contrast.mean().unstack()
if __name__=='__main__':
    g,t=add_terms(read_data());tbl=rank(g,t);rows=[]
    active=json.loads((P/'open_formula.lock.json').read_text())['term']
    for cut in [2013,2016,2018,2020,2022,2025]:
        scores=[];m=tbl.loc[:cut]
        for term in t:
            values=m[term].to_numpy()
            if not np.isfinite(values).all():continue
            sign=1 if np.median(values)>=0 else -1;consistent=(values*sign>0).all()
            metric=float(np.median(sign*values)) if consistent else -100.
            scores.append((metric,term,sign,consistent))
        scores.sort(key=lambda row:(-row[0],row[1]))
        for i,(metric,term,sign,consistent) in enumerate(scores):
            token=hashlib.sha256(f'{cut}|{term}|{sign}|{digest(P/"prepare.py")}'.encode()).hexdigest()[:16]
            rows.append(dict(asof=cut,term=term,rank=i+1,direction=sign,all_year_sign_consistency=bool(consistent),training_score=metric,version_id=token,top_proposal=(i==0 and bool(consistent)),deployed_frozen_formula=term==active,physical_admission='none',note='Development ranking only; no automatic switch'))
    pd.DataFrame(rows).to_csv(P/'formula_versions.csv',index=False)
    print(pd.DataFrame(rows).query('top_proposal')[['asof','term','direction','training_score']].to_string(index=False))

