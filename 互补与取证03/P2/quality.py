"""Compare masked forecasts to a degenerate unresolved forecast on identical rows."""
import numpy as np,pandas as pd
from prepare import P
def run():
    output=[]
    for parent in [P,P/'phase']:
        for label,suf in [('historical',''),('2026','_2026')]:
            df=pd.read_csv(parent/('scored_budgeted'+suf+'.csv')).query("group=='primary'")
            for (expr,budget),see in df.groupby(['expr','budget']):
                base=see[see.method=='bellman3'][['task','epoch','band','valid','label','brier']].rename(columns={'brier':'learned'})
                for zone in ['all','interior','north']:
                    sub=base if zone=='all' else base[base.band.lt(8) if zone=='interior' else base.band.ge(8)]
                    for mask in ['unconditional','evaluable']:
                        a=sub if mask=='unconditional' else sub[sub.valid.eq(1)]
                        for method in ['always_undetermined','bellman3','bellman2','myopic','fixed','no_query','reset']:
                            if method=='always_undetermined':
                                q=a.copy();q['loss']=2.*q.label.ne(0)
                            else:
                                q=a.merge(see[see.method==method][['task','brier']],on='task',validate='one_to_one').rename(columns={'brier':'loss'})
                            q['gain']=q.loss-q.learned
                            # Whole calendar blocks resampled, valid-only denominator stays inside each resample.
                            epochs=sub.epoch.unique();sm=q.groupby('epoch').gain.agg(['sum','size']).reindex(epochs,fill_value=0)
                            ids=np.random.default_rng(72411).integers(len(epochs),size=(4000,len(epochs)))
                            den=sm['size'].to_numpy()[ids].sum(1);numer=sm['sum'].to_numpy()[ids].sum(1)
                            bootstrap=numer[den>0]/den[den>0]
                            ci=np.quantile(bootstrap,[.025,.975]) if len(bootstrap) else [np.nan,np.nan]
                            output.append(dict(target=expr,release=label,zone=zone,budget=budget,support=mask,method=method,n=len(q),epochs_with_support=q.epoch.nunique(),directional=int(q.label.ne(0).sum()),mse_brier=q.loss.mean(),gain_vs_learned=q.gain.mean(),lo=ci[0],hi=ci[1]))
    out=pd.DataFrame(output);out.to_csv(P/'quality_baselines.csv',index=False)
    print(out.query("target=='phase_matched' and zone=='all' and budget==2 and method in ['always_undetermined','fixed','bellman3']")[['release','support','method','n','mse_brier']].to_string(index=False))
if __name__=='__main__':run()

