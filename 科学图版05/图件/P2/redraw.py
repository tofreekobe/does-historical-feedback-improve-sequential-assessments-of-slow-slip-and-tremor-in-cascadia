"""Regenerate the seven Cascadia plates from the locked research archives.

Run with Python 3.12, numpy, pandas and matplotlib. The 02 and 03 releases are
sibling directories of this release. Inputs are read only. No network is used.
"""
from pathlib import Path
from functools import lru_cache
import gzip
import hashlib
import io
import json
import re
import struct
import tarfile
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import dates as mdates
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator

OUT = Path(__file__).resolve().parent
STUDIES = OUT.parents[2]
ARCH = STUDIES / "互补与取证03"
P = ARCH / "P2"
OLD = STUDIES / "实测重构02" / "P2"
RAW = ARCH / "独立形变"
WIDTH = 170 / 25.4
INK, GRAY, GUIDE = "#182730", "#54646b", "#a9b4ba"
BLUE, RUST = "#225979", "#a14829"
POS, NEG, PALE = "#e7eff4", "#f5ebe4", "#edf0f1"
TARGETS = ["phase_matched", "anchor", "open"]
NAMES = ["Matched phase", "Lagged speed", "Spatial term"]
HASHES = {}
CHECKS = {}
plt.rcParams.update({"font.family":"Arial","font.size":8.4,"axes.labelsize":8.4,
    "axes.titlesize":9.2,"xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":8,
    "axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none","pdf.fonttype":42,
    "svg.hashsalt":"cascadia-05","text.color":INK,"axes.edgecolor":GRAY,"axes.labelcolor":INK,
    "xtick.color":INK,"ytick.color":INK,"axes.linewidth":.64,"xtick.major.width":.6,
    "ytick.major.width":.6,"xtick.major.size":3,"ytick.major.size":3,"lines.solid_capstyle":"round",
    "figure.facecolor":"white","savefig.facecolor":"white"})
def input_file(path):
    key=path.relative_to(STUDIES).as_posix()
    if key not in HASHES:HASHES[key]=hashlib.sha256(path.read_bytes()).hexdigest()
    return path

def csv(path, **options):
    return pd.read_csv(input_file(path),**options)

@lru_cache()
def daily_obs():
    return pd.read_pickle(input_file(OLD/"data/features_UNR.pkl"))

def dual(name,suffix=""):
    return pd.concat([csv(p/(name+suffix+".csv")) for p in [P,P/"phase"]],ignore_index=True)

def all_adjudications():
    old=dual("adjudications").query("2023 <= year <= 2025")
    new=dual("adjudications","_2026").query("year==2026")
    return pd.concat([old,new],ignore_index=True)

def panel(ax,letter,name):
    ax.set_title(f"({letter})  {name}",loc="left",weight="bold",pad=7)

def head(fig,x,y,letter,name):
    fig.text(x,y,f"({letter})  {name}",ha="left",va="baseline",weight="bold",fontsize=9.2)

def clean(ax):
    ax.spines[:].set_visible(False);ax.tick_params(length=0)

def save(fig,n):
    for suffix in ["svg","pdf","png"]:
        meta={"Date":None} if suffix=="svg" else {"CreationDate":None,"ModDate":None} if suffix=="pdf" else {}
        fig.savefig(OUT/f"Fig{n}.{suffix}",dpi=600,metadata=meta)
    plt.close(fig)

def marker(color,symbol,label,fill=True):
    return Line2D([],[],ls="",marker=symbol,markersize=5,markeredgewidth=.9,
                  markeredgecolor=color,markerfacecolor=color if fill else "none",label=label)

def coast():
    with zipfile.ZipFile(input_file(OLD/"data/ne_50m_coastline.zip")) as archive:
        stream=io.BytesIO(archive.read(next(k for k in archive.namelist() if k.endswith(".shp"))))
    stream.seek(100);parts=[]
    while headbytes:=stream.read(8):
        _,length=struct.unpack(">ii",headbytes); b=stream.read(2*length)
        if len(b)<44 or struct.unpack_from("<i",b)[0]!=3:continue
        west,south,east,north=struct.unpack_from("<4d",b,4)
        if west>-120 or east<-130 or south>52 or north<39:continue
        segments,points=struct.unpack_from("<ii",b,36)
        starts=np.frombuffer(b,"<i4",segments,44)
        xy=np.frombuffer(b,"<f8",2*points,44+4*segments).reshape(-1,2)
        for sub in np.split(xy,starts[1:]):
            within=(sub[:,0]>=-131)&(sub[:,0]<=-118)&(sub[:,1]>=38)&(sub[:,1]<=53)
            for local in np.split(sub,np.flatnonzero(within[1:]!=within[:-1])+1):
                if len(local)>1 and -131<=local[0,0]<=-118 and 38<=local[0,1]<=53:parts.append(local)
    return parts

def plate1():
    fig=plt.figure(figsize=(WIDTH,4.55))
    a=fig.add_axes([.072,.17,.30,.70]);b=fig.add_axes([.48,.626,.49,.225])
    m=csv(OLD/"outputs/stations_UNR.csv")
    a.add_collection(LineCollection(coast(),colors="#526368",linewidths=.64,zorder=1))
    a.axhspan(48.25,48.75,facecolor="#eaedec",edgecolor="#c4cdcc",hatch="////",lw=0,zorder=0)
    for sel,col,mk,size in [(m.band.lt(8),BLUE,"o",7),(m.band.ge(8),RUST,"^",12)]:
        a.scatter(m.loc[sel,"lon"],m.loc[sel,"lat"],marker=mk,s=size,c=col,lw=0,zorder=3)
    location=[]
    for site in ("B003","B004"):
        metadata=input_file(RAW/"raw/strain"/(site+".README.txt")).read_text(encoding="utf8",errors="replace")
        hit=re.search(r"Latitude\s+([\d.-]+)\s+Longitude\s+([\d.-]+)",metadata)
        assert hit
        location.append((float(hit[2]),float(hit[1])))
    longitude,latitude=zip(*location)
    a.scatter(longitude,latitude,marker="D",s=21,
              facecolor="white",edgecolor=INK,lw=.9,zorder=4)
    a.annotate("B003 / B004",xy=(-124.30,48.12),xytext=(-129.0,46.45),ha="left",fontsize=8,
               arrowprops=dict(arrowstyle="-",lw=.7,color=INK))
    a.set(xlim=(-129.1,-121.5),ylim=(40.25,50.7),xticks=[-128,-125,-122],yticks=[41,44,47,50])
    a.set_aspect(1/np.cos(np.deg2rad(46)))
    a.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{abs(x):.0f}°W"))
    a.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:.0f}°N"))
    head(fig,.035,.945,"a","Network and spatial holdout")
    fig.legend(handles=[marker(BLUE,"o","Interior GNSS"),marker(RUST,"^","Northern holdout"),marker(INK,"D","Strainmeter",False)],
               frameon=False,loc="lower left",bbox_to_anchor=(.045,.005),ncol=1,handletextpad=.15,labelspacing=.28)
    head(fig,.47,.945,"b","84-day evidence schedule")
    b.set(xlim=(-1,84),ylim=(0,3.3),xticks=[0,20,35,55,63,83],yticks=[])
    b.spines["left"].set_visible(False);b.set_xlabel("Elapsed day",labelpad=2)
    for l,r,h,color,txt in [(0,20,2.0,BLUE,"Read"),(35,55,.9,GRAY,"Test 1"),(63,83,.9,GRAY,"Test 2")]:
        b.broken_barh([(l,r-l+1)],(h,.38),facecolors=color,lw=0)
        b.text((l+r)/2,h+.48,txt,ha="center",fontsize=8.2)
    b.vlines(23,0,2.8,color=INK,lw=.85,ls=(0,(3,2)))
    b.annotate("Seal by day 23",xy=(23,2.75),xytext=(33,2.83),fontsize=8,
               va="center",arrowprops=dict(arrowstyle="-",lw=.65,color=INK))
    head(fig,.47,.49,"c","First-source substitution")
    swap=csv(P/"phase/counterfactual_action_check.csv").query("changed==1 and prior_mask==2").iloc[0]
    ev=csv(P/"phase/evidence.csv").set_index("task")
    names={"spatial":"Neighbour GNSS","local":"Local GNSS"}
    obs=daily_obs();means=[]
    for i,(task,action,identity,col) in enumerate([(swap.task,swap.observed_action,"Observed",BLUE),(swap.donor_task,swap.altered_action,"Substituted",RUST)]):
        r=ev.loc[task];end=pd.Timestamp(r.evidence_end);start=end-pd.Timedelta(days=20)
        data=obs[obs.band.eq(r.band)].set_index("date").sort_index().loc[start:end,"y"]
        assert len(data)==21 and np.isclose(data.mean(),r.tremor_mean)
        means.append(data.mean())
        c=fig.add_axes([.48,.285-.18*i,.291,.115]);x=np.arange(21)
        c.bar(x,data,width=.85,facecolor=col if i==0 else "white",edgecolor=col,lw=.6)
        c.set(xlim=(-.7,20.7),ylim=(0,1.02),yticks=[0,1],xticks=[0,10,20])
        c.set_title(f"{identity} band {int(r.band)} · mean {r.tremor_mean:.3f}",loc="left",pad=2,fontsize=8)
        if i==0:c.set_xticklabels([])
        else:c.set_xlabel("Query day",labelpad=1)
        fig.text(.80,.348-.18*i,names[action],va="center",color=INK,fontsize=8.4)
    fig.text(.48,.441,"Daily tremor occupancy",fontsize=8);fig.text(.80,.441,"Next request",fontsize=8)
    CHECKS["substitution"]={"task":str(swap.task),"donor":str(swap.donor_task),"21_day_means":means}
    save(fig,1)

def plate2():
    y=all_adjudications()
    y["status"]=np.select([y.valid.eq(0),y.label.eq(1),y.label.eq(-1)],[3,0,1],default=2)
    q=y[y.expr.eq("phase_matched")]
    epochs=sorted(q.epoch.unique());assert len(epochs)==12 and len(q)==120
    fig=plt.figure(figsize=(WIDTH,4.45))
    head(fig,.045,.953,"a","Where both later windows can be tested")
    a=fig.add_axes([.16,.535,.795,.355]);a.set(xlim=(-.5,11.5),ylim=(-.5,9.5))
    axcodes=[("+",BLUE),("−",RUST),("•",INK),("×","#68777c")]
    for r in q.itertuples():
        j=epochs.index(r.epoch);i=r.band
        a.add_patch(Rectangle((j-.49,i-.47),.98,.94,facecolor=[POS,NEG,"#edf1f2","white"][r.status],
                              edgecolor="#c0c9cc",lw=.4))
        txt,col=axcodes[r.status];a.text(j,i,txt,color=col,ha="center",va="center",
                                        fontsize=12 if r.status<2 else (10 if r.status==2 else 8),weight="bold" if r.status<2 else "normal")
    for xx in (2.5,5.5,8.5):a.axvline(xx,color=GRAY,lw=.9)
    a.axhline(7.5,color=INK,ls=(0,(4,2)),lw=.85)
    a.set(yticks=[0,2,4,6,8,9],ylabel="Latitude band",xticks=range(12),xticklabels=["I","II","III"]*4)
    a.tick_params(length=0);a.spines[:].set_visible(False)
    for j,year in enumerate(range(2023,2027)):a.text(3*j+1,9.92,str(year),ha="center",clip_on=False)
    for j,epoch in enumerate(epochs):
        vals=q[q.epoch.eq(epoch)];a.text(j,-2.05,str(vals.valid.sum()),ha="center",va="center",clip_on=False)
    a.text(-.60,-2.05,"Eligible / 10",ha="right",va="center",clip_on=False,fontsize=8)
    fig.text(.16,.385,"+  Supported       −  Reversed       •  Indeterminate       ×  Insufficient",fontsize=8)
    head(fig,.045,.30,"b","Outcome counts across propositions")
    b=fig.add_axes([.07,.025,.89,.235]);b.axis("off")
    xpos=[.00,.27,.43,.58,.75,.96]
    for xx,title in zip(xpos,["Proposition","Period","Supported","Reversed","Indeterminate","Insufficient"]):
        b.text(xx,.98,title,transform=b.transAxes,ha="left" if xx==0 else "center",fontsize=8)
    b.plot([0,1],[.91,.91],transform=b.transAxes,color=GRAY,lw=.6)
    for i,(e,nm) in enumerate(zip(TARGETS,NAMES)):
        for j,(yr,era) in enumerate([(False,"2023–25"),(True,"2026")]):
            yy=.78-i*.29-j*.12
            f=y[(y.expr==e)&(y.year.eq(2026)==yr)]
            if j==0:b.text(0,yy-.055,nm,transform=b.transAxes,va="center")
            b.text(xpos[1],yy,era,transform=b.transAxes,ha="center",va="center")
            for k in range(4):
                b.text(xpos[k+2],yy,str((f.status==k).sum()),transform=b.transAxes,ha="center",va="center")
        if i<2:b.plot([0,1],[yy-.078,yy-.078],transform=b.transAxes,color="#d1d7da",lw=.45)
    CHECKS["qualified_per_epoch"]=[int(q[q.epoch.eq(e)].valid.sum()) for e in epochs]
    save(fig,2)

def plate3():
    data=all_adjudications().query("expr=='phase_matched' and valid==1").copy()
    fig=plt.figure(figsize=(WIDTH,5.05))
    head(fig,.07,.96,"a","2023–2025  ·  30 of 90 eligible")
    head(fig,.56,.96,"b","2026  ·  8 of 30 eligible")
    for col,era in enumerate([False,True]):
        d=data[data.year.eq(2026)==era];xpos=.136+.487*col
        for row,(lim,ticks) in enumerate([(.31,[-.3,0,.3]),(.0505,[-.04,-.02,0,.02,.04])]):
            a=fig.add_axes([xpos,.555 if row==0 else .119,.28,.355])
            a.add_patch(Rectangle((.02,.02),lim-.02,lim-.02,fc=POS,ec="none"))
            a.add_patch(Rectangle((-lim,-lim),lim-.02,lim-.02,fc=NEG,ec="none"))
            for v in [-.02,.02]:
                a.axhline(v,ls=(0,(4,2.2)),lw=.65,color=GRAY)
                a.axvline(v,ls=(0,(4,2.2)),lw=.65,color=GRAY)
            if row==0:
                a.add_patch(Rectangle((-.05,-.05),.10,.10,fill=False,lw=.85,ec=INK,ls=":"))
            for (x,z,north),g in d.groupby(["block1","block2",d.band.ge(8)]):
                if abs(x)>lim or abs(z)>lim:continue
                a.scatter(x,z,s=29 if north else 12,marker="D" if north else "o",edgecolor=RUST if north else BLUE,
                          facecolor="none" if north else BLUE,lw=.9,zorder=5 if north else 4)
            a.set(xlim=(-lim,lim),ylim=(-lim,lim),aspect="equal",xticks=ticks,yticks=ticks)
            a.tick_params(pad=1)
            if row==1 and not era:
                a.annotate("8 at origin",xy=(0,0),xytext=(-.045,.033),fontsize=8,ha="left",va="center",
                           arrowprops=dict(arrowstyle="-",lw=.65,color=INK,shrinkB=5))
            if row==1:a.set_xlabel("Window 1 occupancy difference")
            if col==0:a.set_ylabel("Window 2 occupancy difference")
        fig.text(xpos+.142,.505,"Central ±0.05",fontsize=8.1,ha="center")
    fig.legend(handles=[marker(BLUE,"o","Interior"),marker(RUST,"D","Northern holdout",False)],
               loc="lower center",bbox_to_anchor=(.54,-.003),ncol=2,frameon=False,handletextpad=.28,columnspacing=1.2)
    save(fig,3)

def comparison(frame,target,budget):
    rows=frame[(frame.expr==target)&(frame.budget==budget)]
    assert len(rows)==1
    return rows.iloc[0]

def plot_interval(ax,r,y,budget):
    color,symbol=(BLUE,"^") if budget==2 else (RUST,"D")
    value=r.gain_vs_comparator
    ax.hlines(y,r.lo,r.hi,lw=1.25,color=color)
    ax.plot([r.lo,r.hi],[y,y],ls="",marker="|",mew=.9,ms=5,color=color)
    ax.scatter(value,y,s=22,marker=symbol,facecolors=color if budget==2 else "white",
               edgecolors=color,lw=1,zorder=4)

def plate4():
    f=dual("budgeted_comparisons").query("zone=='all' and comparator=='fixed'")
    fig=plt.figure(figsize=(WIDTH,3.70))
    head(fig,.045,.942,"a","Fixed minus learned Brier loss  ·  2023–2025")
    ax=fig.add_axes([.20,.462,.47,.39]);table_ax=fig.add_axes([.695,.462,.285,.39])
    for axis in [ax,table_ax]:axis.set_ylim(-.44,2.44)
    ax.set(xlim=(-.047,.023),yticks=[2,1,0],yticklabels=NAMES,xticks=[-.04,-.02,0,.02])
    ax.spines["left"].set_visible(False);ax.tick_params(axis="y",length=0)
    ax.axvline(0,lw=.8,color=GRAY,ls="--");table_ax.axis("off")
    table_ax.set_title("Gain  [95% interval]",fontsize=8,loc="left",pad=5)
    def fmt(x):return f"{x:+.5f}".replace("-","−")
    for i,e in enumerate(TARGETS):
        for budget,off in [(2,.18),(3,-.18)]:
            r=comparison(f,e,budget);yy=2-i+off;plot_interval(ax,r,yy,budget)
            table_ax.text(0,yy,f"{fmt(r.gain_vs_comparator)}  [{fmt(r.lo)}, {fmt(r.hi)}]",va="center",fontsize=8.0)
    head(fig,.045,.31,"b","Matched phase near zero")
    zoom=fig.add_axes([.205,.115,.47,.125])
    zoom.axvline(0,color=GRAY,ls="--",lw=.8)
    for y,budget in [(1,2),(0,3)]:plot_interval(zoom,comparison(f,TARGETS[0],budget),y,budget)
    zoom.set(xlim=(-.001,.001),ylim=(-.48,1.48),yticks=[1,0],yticklabels=["2 requests","3 requests"],
             xticks=[-.001,0,.001],xlabel="Fixed − learned loss")
    zoom.spines["left"].set_visible(False);zoom.tick_params(axis='y',length=0)
    handles=[marker(BLUE,"^","2 requests"),marker(RUST,"D","3 requests",False)]
    fig.legend(handles=handles,frameon=False,loc="lower left",bbox_to_anchor=(.70,.065),ncol=1,handletextpad=.3)
    save(fig,4)

def plate5():
    raw=csv(P/"phase/budgeted_traces.csv").query("method=='bellman3' and group=='primary' and budget==3 and step<3")
    tq=raw.pivot(index="task",columns="step",values="action")
    exhausted=raw[raw.action.eq("report")]
    assert len(exhausted)==8 and exhausted.available_mask.eq(exhausted["mask"]).all() and len(tq)==90
    names=["tremor","local","spatial","alternate","report"];names_full=["Tremor","Local","Neighbour","Alternate","Exhausted"]
    fig=plt.figure(figsize=(WIDTH,4.6))
    head(fig,.05,.95,"a","Historical requests by step")
    head(fig,.54,.95,"b","Second request after substitution")
    # Source totals use one common count scale at every step.
    a=fig.add_axes([.16,.555,.30,.295])
    counts=pd.crosstab(raw.action,raw.step).reindex(index=names,columns=[0,1,2],fill_value=0)
    for i,src in enumerate(names):
        for j in range(3):
            n=int(counts.loc[src,j])
            a.hlines(i+.30,j-.45,j+.45,color="#d1d7da",lw=.6)
            a.add_patch(Rectangle((j-.45,i+.21),.90*n/90,.16,fc=BLUE if src!="report" else GRAY,ec="none"))
            a.text(j,i-.05,str(n),va="center",ha="center")
    a.set(xlim=(-.5,2.5),ylim=(4.6,-.5),xticks=range(3),xticklabels=["First","Second","Third"],
          yticks=range(5),yticklabels=names_full);clean(a)
    b=fig.add_axes([.68,.555,.27,.295])
    for suf,offset,col,mk in [("",.15,BLUE,"o"),("_2026",-.15,RUST,"s")]:
        cf=csv(P/("counterfactual_action_check"+suf+".csv"));ph=csv(P/"phase"/("counterfactual_action_check"+suf+".csv")).assign(expr="phase_matched")
        f=pd.concat([cf,ph],ignore_index=True)
        for i,e in enumerate(TARGETS):
            v=f[f.expr==e].changed;val=v.mean()*100; yy=2-i+offset
            b.plot(val,yy,mk,ms=4,mec=col,mfc=col if not suf else "white")
            b.annotate(f"{int(v.sum())}/{len(v)}",xy=(val,yy),xytext=(4,0),textcoords="offset points",va="center",fontsize=8)
    b.set(xlim=(0,50),ylim=(-.45,2.45),xticks=[0,20,40],xlabel="Choice changed (%)",yticks=[2,1,0],yticklabels=["Phase","Speed","Spatial"])
    b.spines["left"].set_visible(False);b.tick_params(axis="y",length=0)
    fig.legend(handles=[marker(BLUE,"o","2023–25"),marker(RUST,"s","2026",False)],loc="center right",bbox_to_anchor=(.986,.432),ncol=2,frameon=False,handletextpad=.19,columnspacing=.6)
    head(fig,.05,.334,"c","Observed branching after a first neighbour-GNSS request")
    first=tq[tq[0].eq("spatial")]
    second=first[1].value_counts();assert len(first)==27 and second.get("tremor")==13
    paths=tq.apply(lambda row:tuple(row),axis=1).value_counts()
    assert paths.get(("spatial","tremor","local"))==11 and paths.get(("spatial","local","alternate"))==10
    # Direct branch-count table: distinct columns encode actual consecutive actions.
    x=[.078,.353,.64];yy=.26
    for xc,strval in zip(x,["First · n","Second · n","Third · n"]):
        fig.text(xc,yy,strval,fontsize=8,color=GRAY)
    fig.text(x[0],.145,"Neighbour   27")
    for k,sec in enumerate(["tremor","local","alternate"]):
        y=.207-.067*k;subset=first[first[1].eq(sec)]
        fig.text(x[1],y,f"{names_full[names.index(sec)]}   {len(subset)}",va="center")
        ch=subset[2].value_counts()
        leaves=",  ".join(f"{names_full[names.index(n)]} {val}" for n,val in ch.items())
        fig.text(x[2],y,leaves,va="center",fontsize=8)
    CHECKS["historical_complete_tasks"]=int((~tq[2].eq("report")).sum())
    CHECKS["historical_exhausted"]=len(exhausted)
    save(fig,5)

def plate6():
    d=csv(P/"quality_baselines.csv").query("release=='2026' and target=='phase_matched' and zone=='all' and budget==2")
    q=d.pivot(index="method",columns="support",values="mse_brier")
    fig=plt.figure(figsize=(WIDTH,3.36))
    head(fig,.04,.93,"a","Matched phase · denominator change")
    head(fig,.565,.93,"b","All 30 transfer tasks")
    a=fig.add_axes([.103,.24,.34,.53]);b=fig.add_axes([.67,.24,.285,.53])
    assert d.query("support=='unconditional'").n.eq(30).all() and d.query("support=='evaluable'").n.eq(8).all()
    for method,label,col,mk,dash in [("bellman3","Learned",BLUE,"o","-"),("fixed","Fixed",RUST,"s","--"),("always_undetermined","Always undetermined",INK,"x",":")]:
        vals=q.loc[method,["unconditional","evaluable"]].to_numpy()*1000
        a.plot([0,1],vals,color=col,linestyle=dash,lw=1.25,marker=mk,
               mfc="white" if method=="fixed" else col,ms=4.5,label=label)
        for xi,v in enumerate(vals):
            a.annotate(f"{v:.3f}" if v else "0",xy=(xi,v),xytext=(3 if xi else -4,3),textcoords="offset points",ha="left" if xi else "right",va="bottom",fontsize=8)
    a.set(xlim=(-.38,1.46),ylim=(-.14,2.75),xticks=[0,1],xticklabels=["All 30","Eligible 8"],yticks=[0,1,2],ylabel="Brier loss (× 0.001)")
    a.tick_params(axis="x",length=0);a.spines["bottom"].set_visible(False)
    a.legend(loc="upper left",bbox_to_anchor=(-.23,-.21),ncol=2,frameon=False,fontsize=8,handlelength=1.5,columnspacing=.8)
    data=dual("budgeted_comparisons","_2026").query("zone=='all' and comparator=='fixed'")
    b.axvline(0,color=GRAY,lw=.8,ls="--")
    for i,e in enumerate(TARGETS):
        for budget,h in [(2,.15),(3,-.15)]:plot_interval(b,comparison(data,e,budget),2-i+h,budget)
    b.set(xlim=(-.024,.013),ylim=(-.42,2.42),xticks=[-.02,0,.01],yticks=[2,1,0],yticklabels=["Phase","Speed","Spatial"],xlabel="Fixed − learned Brier loss")
    b.spines["left"].set_visible(False);b.tick_params(axis="y",length=0)
    fig.legend(handles=[marker(BLUE,"^","2 requests"),marker(RUST,"D","3 requests",False)],
               frameon=False,loc="lower right",bbox_to_anchor=(.988,.016),ncol=2,handletextpad=.16,columnspacing=.65)
    CHECKS["2026_brier"]=q.loc[["bellman3","fixed","always_undetermined"],["unconditional","evaluable"]].to_dict(orient="index")
    save(fig,6)

def raw_days(site):
    comp={"B003":"2Ene","B004":"Eee-Enn"}[site]
    path=input_file(RAW/"raw/strain"/f"{site}.2023.bsm.level2.tar")
    rec=json.loads(input_file(path.with_name(path.name+".json")).read_text(encoding="utf8"))
    assert HASHES[path.relative_to(STUDIES).as_posix()]==rec["sha256"]
    with tarfile.open(path) as archive:
        member,=[m for m in archive if m.name.endswith(".xml."+comp+".txt.gz")]
        with gzip.GzipFile(fileobj=archive.extractfile(member)) as stream:
            raw=pd.read_csv(stream,sep=r"\s+",usecols=[1,4,5,6,7,8,9,10,11,13])
    raw.columns=["date","strain","offset","sq","tide","trend","baro","pq","level","pressure"]
    raw.index=pd.DatetimeIndex(pd.to_datetime(raw.date,format="%Y-%m-%dT%H:%M:%S"))
    raw=raw.loc["2023-03-06":"2023-05-21"]
    assert raw.index.is_unique
    numeric=raw[["strain","offset","tide","trend","baro","pressure"]]
    ok=(np.isfinite(numeric).all(axis=1)&numeric.abs().ne(999999).all(axis=1)&
        raw.sq.eq("g")&raw.pq.eq("g")&raw.level.eq("2a")&raw.index.minute.isin([0,30])&(raw.index.second==0))
    a=1000*(raw.strain+raw.offset-raw.tide-raw.trend-raw.baro)
    groups=a[ok].resample("D");return groups.median().where(groups.count()>=36)

def plate7():
    obs=daily_obs();x0=pd.Timestamp("2023-03-06");x1=pd.Timestamp("2023-05-21")
    daily=obs[obs.band.eq(7)].set_index("date").sort_index().loc[x0:x1]
    exp=csv(RAW/"results/rapid_weeks.csv",parse_dates=["week_start"]).set_index("week_start").loc[x0:x1]
    event=csv(ARCH/"公开专家判断/Cascadia/events.csv").query("id=='E2'").iloc[0]
    beg=pd.Timestamp(event["first"]);end=pd.Timestamp(event["last"])+pd.Timedelta(days=1)
    fig,axes=plt.subplots(4,1,figsize=(WIDTH,5.48),sharex=True,gridspec_kw={"height_ratios":[1.18,.85,1,1]})
    fig.subplots_adjust(left=.16,right=.97,top=.90,bottom=.12,hspace=.62)
    fig.text(.548,.965,"PNSN tremor episode  ·  4–25 April 2023",ha="center",fontsize=8.4)
    for a in axes:
        a.axvspan(beg,end,fc="#e6ecee",ec="none",zorder=-3)
        a.spines["bottom"].set_visible(False);a.tick_params(axis="x",length=0)
    a,b,c,d=axes
    a.plot(daily.index,daily.v,lw=1.1,color=BLUE);a.axhline(0,color=GUIDE,lw=.55)
    a.set_ylabel("mm/day")
    b.bar(daily.index,daily.y,width=.87,color=GRAY,align="edge",lw=0)
    b.set(ylim=(0,1.03),yticks=[0,.5,1],ylabel="Fraction of day")
    largest=0;errors=[]
    for ax,site,col,mk,ls in [(c,"B003",BLUE,"o","-"),(d,"B004",RUST,"s","--")]:
        days=raw_days(site);ax.axhline(0,color=GUIDE,lw=.65,ls=":")
        for t,row in exp.iterrows():
            ix=pd.date_range(t,periods=7);week=days.reindex(ix);early=week.iloc[:3];late=week.iloc[4:7]
            if early.count()<2 or late.count()<2:
                assert not np.isfinite(row[site+"_change_ns"]);continue
            centred=week-early.median();difference=late.median()-early.median()
            errors.append(abs(difference-row[site+"_change_ns"]))
            largest=max(largest,float(centred.abs().max()))
            ax.plot(ix,centred,color=GRAY,marker=".",ms=2.6,lw=.64)
            ax.plot([ix[4],ix[6]], [difference]*2,color=col,lw=1.55,ls=ls)
            ax.plot(ix[5],difference,marker=mk,color=col,ms=3.6,mfc=col if site=="B003" else "white")
        ax.set_ylabel("Nanostrain")
    assert len(errors)==22 and max(errors)<1e-5,(len(errors),max(errors))
    extent=max(10,10*np.ceil(largest/10))
    c.set(ylim=(-extent,extent));d.set(ylim=(-extent,extent))
    for ax,letter,title in zip(axes,"abcd",["Westward velocity anomaly","Detected tremor occupancy","B003 engineering shear","B004 differential strain"]):panel(ax,letter,title)
    c.text(1,1.13,"Daily levels relative to Mon–Wed",ha="right",va="bottom",transform=c.transAxes,fontsize=8)
    d.text(1,1.13,"Heavy segment: Fri–Sun median",ha="right",va="bottom",transform=d.transAxes,fontsize=8)
    d.spines["bottom"].set_visible(True);d.tick_params(axis="x",length=3)
    d.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1,15]));d.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    d.set(xlim=(x0,x1+pd.Timedelta(days=1)),xlabel="2023 (UTC)")
    CHECKS["weekly_strain"]={"component_weeks":len(errors),"maximum_absolute_difference_nanostrain":float(max(errors))}
    save(fig,7)

if __name__=="__main__":
    plate1();plate2();plate3();plate4();plate5();plate6();plate7()
    (OUT/"source_sha256.json").write_text(json.dumps(HASHES,indent=2,ensure_ascii=False),encoding="utf8")
    (OUT/"numerical_checks.json").write_text(json.dumps(CHECKS,indent=2,ensure_ascii=False),encoding="utf8")
