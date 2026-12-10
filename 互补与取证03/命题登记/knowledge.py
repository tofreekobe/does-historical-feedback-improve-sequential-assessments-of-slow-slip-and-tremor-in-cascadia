from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT=Path(__file__).resolve().parent
P2=ROOT.parent/'P2'
ALPHA=.05/(3*2*13*2)


def qualifies(values):
    n=len(values)
    pos=sum(x==1 for x in values)
    neg=sum(x==-1 for x in values)
    def prob(k):
        return float(binom.sf(k-1,n,.5)) if n else 1.
    return n,pos,neg,prob(pos),prob(neg)


def journal(frame):
    log=[]; checks=[]
    for (term,zone),rows in frame.groupby(['expr','zone']):
        yearly=[]; episodic=[]; since=[]; state='candidate'; version=1
        previous=[]
        for year in range(2014,2027):
            before=state
            epoch_rows=[]
            for epoch,b in rows[rows.year==year].groupby('epoch'):
                ok=b[b.valid==1]
                enough=len(ok)>=(4 if zone=='interior' else 1)
                med=np.array([ok.block1.median(),ok.block2.median()]) if enough else [np.nan,np.nan]
                tag=1 if min(med)>=.02 else -1 if max(med)<=-.02 else 0
                checks.append(dict(expr=term,zone=zone,year=year,epoch=epoch,pre_state=before,
                                   bands=len(ok),valid=int(enough),contrast1=med[0],contrast2=med[1],
                                   direction=tag if enough else None))
                if enough:epoch_rows.append(tag)
            episodic.extend(epoch_rows)
            annual=None
            if len(epoch_rows)>=2:
                annual=1 if np.mean(np.array(epoch_rows)==1)>.5 else -1 if np.mean(np.array(epoch_rows)==-1)>.5 else 0
                yearly.append(annual)
                if state=='admitted':since.append(annual)
            n,plus,minus,p_pos,p_neg=qualifies(yearly)
            trials=qualifies(episodic)
            reason='insufficient_evidence'
            if before=='candidate' and p_pos<=ALPHA:
                state='admitted';since=[];reason='independent_year_repetitions'
            elif before=='admitted' and qualifies(since)[4]<=ALPHA:
                state='withdrawn';reason='new_counterevidence';version+=1
            elif before=='admitted' and len(since)>=3 and since[-3:]==[-1,-1,-1]:
                reason='review_trigger'
            if before!=state:
                previous.append((year,state))
            log.append(dict(expr=term,zone=zone,year=year,version=version,start_state=before,
                            end_state=state,reason=reason,available_following_year=year+1,
                            eligible_epochs=len(epoch_rows),year_direction=annual,years_examined=n,
                            positive_years=plus,contrary_years=minus,p_positive=p_pos,p_contrary=p_neg,
                            epoch_n=trials[0],p_positive_epoch_sensitivity=trials[3],
                            positive_epochs=trials[1],contrary_epochs=trials[2],alpha=ALPHA))
    return pd.DataFrame(log),pd.DataFrame(checks)


def main(args):
    sources=[P2/'adjudications.csv',P2/'phase'/'adjudications.csv']+[p.resolve() for p in args.new]
    df=pd.concat([pd.read_csv(p) for p in sources],ignore_index=True)
    assert not df.duplicated(['year','epoch','band','expr']).any()
    df=df[(df.year>=2014)&(df.year<=2026)].copy()
    df['zone']=np.where(df.band<8,'interior','north')
    log,series=journal(df)
    log.to_csv(ROOT/'knowledge_versions.csv',index=False)
    series.to_csv(ROOT/'epoch_evidence.csv',index=False)
    sig={str(p.relative_to(ROOT.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    (ROOT/'inputs.json').write_text(json.dumps(sig,indent=2),encoding='utf8')
    print(log.groupby(['expr','zone']).tail(1)[['expr','zone','positive_years','contrary_years','years_examined','end_state']].to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--new',nargs='*',default=[],type=Path,help='Additional sealed new-year adjudication files')
    main(parser.parse_args())

