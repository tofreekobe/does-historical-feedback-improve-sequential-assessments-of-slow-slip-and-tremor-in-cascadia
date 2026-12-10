"""Create grayscale vector and raster plates from the scored archive tables."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from prepare import P
LABELS={'phase_matched':'Acceleration, matched','anchor':'Lagged velocity control','open':'Discovered spatial term'}
ORDER=list(LABELS)
def combine(name,suf):return pd.concat([pd.read_csv(x/(name+suf+'.csv')) for x in [P,P/'phase']],ignore_index=True)
def save(fig,name):
    target=P/'figures';target.mkdir(exist_ok=True)
    for ext in ['svg','png']:
        fig.savefig(target/(name+'.'+ext),dpi=300,metadata={'Date':None} if ext=='svg' else {})
    plt.close(fig)
def figures(extra=False):
    suf='_2026' if extra else ''
    dec=combine('scored_optional',suf).query("group=='primary' and method=='bellman3'")
    styles={'positive':('white','///'),'contrary':('.45',''),'unresolved':('.77','..'),'insufficient':('white','xx')}
    fig,ax=plt.subplots(figsize=(6.85,2.42));fig.subplots_adjust(left=.25,right=.965,top=.91,bottom=.31)
    for i,expr in enumerate(ORDER):
        f=dec[dec.expr==expr];counts=[(f.label==1).sum(),(f.label==-1).sum(),((f.label==0)&(f.valid==1)).sum(),(f.valid==0).sum()]
        left=0
        for (text,(col,hatch)),n in zip(styles.items(),counts):
            ax.barh(i,n,left=left,color=col,hatch=hatch,edgecolor='.2',height=.56,linewidth=.65,label=text.capitalize() if i==0 else None)
            if n>=10:ax.text(left+n/2,i,str(n),ha='center',va='center',fontsize=8)
            left+=n
    ax.set(yticks=range(3),yticklabels=[LABELS[k] for k in ORDER],xlabel='Band-by-period tasks')
    fig.legend(*ax.get_legend_handles_labels(),ncol=4,bbox_to_anchor=(.53,.025),loc='lower center',frameon=False,handlelength=1.2,columnspacing=1)
    save(fig,'archived_adjudications'+suf)
    f=combine('budgeted_comparisons',suf).query("zone=='all' and comparator=='fixed'")
    fig,axes=plt.subplots(1,2,figsize=(6.85,2.35),sharey=True);fig.subplots_adjust(left=.26,right=.98,bottom=.28,top=.8,wspace=.16)
    for ax,b in zip(axes,[2,3]):
        q=f[f.budget==b].set_index('expr').loc[ORDER];x=q.gain_vs_comparator
        ax.errorbar(x,range(3),xerr=[x-q.lo,q.hi-x],fmt='o',color='.16',markersize=4,capsize=2)
        ax.axvline(0,lw=.75,ls='--',color='.44');ax.set_title(f'Budget of {b} source requests')
        ax.set(yticks=range(3),yticklabels=[LABELS[k] for k in ORDER]);ax.tick_params(axis='x',labelrotation=15)
    fig.supxlabel('Brier loss of best fixed design minus learned policy',y=.03,fontsize=9)
    save(fig,'paired_brier'+suf)
    tr=combine('budgeted_traces',suf).query("group=='primary' and method=='bellman3' and budget==3")
    tr['expr']=tr.task.map(lambda t:'phase_matched' if t.endswith('_phase') else t.split('_')[-1])
    names=['local','tremor','spatial','alternate','report'];title=['Local GNSS','Tremor','Neighbour GNSS','Second solution','Stop']
    fig,axes=plt.subplots(1,3,figsize=(6.85,2.8),sharey=True);fig.subplots_adjust(left=.09,right=.985,bottom=.38,top=.84,wspace=.18)
    for ax,expr in zip(axes,ORDER):
        z=tr[(tr.expr==expr)&(tr.step<3)];mat=pd.crosstab(z.step,z.action).reindex(index=range(3),columns=names,fill_value=0)
        ax.imshow(mat,aspect='auto',cmap='Greys',vmin=0,vmax=max(1,mat.max().max()))
        for step in range(3):
            for j in range(5):
                v=mat.iloc[step,j];ax.text(j,step,str(v),va='center',ha='center',color='white' if v>.55*mat.max().max() else '.18',fontsize=8)
        ax.set(xticks=range(5),xticklabels=title,yticks=range(3),yticklabels=['First','Second','Third'],title=LABELS[expr]);ax.tick_params(axis='x',labelrotation=60)
    save(fig,'revealed_actions'+suf)
    y=pd.read_csv(P/'phase'/('adjudications'+suf+'.csv'));y=y[y.year==2026] if extra else y[y.year>=2023]
    fig,ax=plt.subplots(figsize=(4.0,3.5));fig.subplots_adjust(left=.21,bottom=.20,right=.96,top=.92)
    for z,mask,marker,face in [('Interior',y.band<8,'o','.22'),('North',y.band>=8,'D','white')]:
        a=y[mask & (y.valid==1)];ax.scatter(a.block1,a.block2,marker=marker,facecolor=face,edgecolor='.2',s=19,label=z,linewidth=.75)
    for v in [-.02,.02]:ax.axhline(v,color='.52',ls='--',lw=.7);ax.axvline(v,color='.52',ls='--',lw=.7)
    ax.set(xlabel='Later window 1: occupancy contrast',ylabel='Later window 2: occupancy contrast');ax.legend(frameon=False)
    save(fig,'matched_phase_replication'+suf)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--extension',action='store_true')
    plt.rcParams.update({'font.size':8,'axes.titlesize':8.4,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','svg.hashsalt':'P2-archives'})
    figures(p.parse_args().extension)

