"""Draw Fig. 8 from matched-task case and block-level archive replays."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "paired_results"
DESTINATION = HERE.parent / "图件" / "P2"
BLUE, RUST, INK, GREY = "#1d607d", "#aa542d", "#25343a", "#667278"
CATS = [
    ("Same request", "#d8dedf", "#67757a", ""),
    ("Changed; tied loss", "#ffffff", "#687780", "...."),
    ("Changed; lower loss", BLUE, BLUE, ""),
    ("Changed; higher loss", RUST, "#934727", "//"),
    ("One source available", "white", "#8b9599", "\\\\"),
]

def end_style(ax):
    ax.spines[["top","right"]].set_visible(False)
    for spine in ax.spines.values():spine.set_color("#879398")
    ax.tick_params(width=.6,length=3,color="#78858a")
    ax.set_axisbelow(True)


def estimate(ax, row, y, marker, color):
    m = 1000*row[0]
    lo, hi = 1000*row[1],1000*row[2]
    if np.isfinite(lo):
        ax.hlines(y,lo,hi,color=color,linewidth=1.15)
        ax.plot([lo,hi],[y,y],"|",ms=5,mew=.9,color=color)
    ax.plot(m,y,marker,ms=5,mec=color,mew=1.15,
            mfc="white" if marker=="s" else color,clip_on=False)


def main():
    DESTINATION.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.titlesize":9.5,
        "axes.labelsize":8,"xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":8,
        "text.color":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
        "axes.linewidth":.7,"svg.fonttype":"none","pdf.fonttype":42,"savefig.facecolor":"white",
        "svg.hashsalt":"p2-branch07","hatch.linewidth":.55})
    cases=pd.read_csv(RESULTS/"branch_cases.csv").query("scenario=='train_query_three' and expr=='phase_matched'").copy()
    budget=pd.read_csv(RESULTS/"budget_summary.csv").query("scenario=='train_query_three' and expr=='phase_matched' and method=='fixed' and budget==2")
    branch=pd.read_csv(RESULTS/"branch_summary.csv").query("scenario=='train_query_three' and expr=='phase_matched' and subset=='all'")
    assert np.all(cases.loc[~cases.eligible, "reason"].eq("fewer than two requests"))
    records=[]
    for key, group in cases.groupby("epoch",sort=True):
        counts=[sum(group.eligible&(group.changed==0)),
                sum((group.changed==1)&(group.route_delta.abs()<=1e-12)),
                sum(group.route_delta>1e-12),sum(group.route_delta< -1e-12),sum(~group.eligible)]
        assert sum(counts)==len(group)==10
        records.append(counts)
    counts=np.array(records)
    fig=plt.figure(figsize=(170/25.4,129/25.4))
    a=fig.add_axes([.10,.575,.86,.282])
    b=fig.add_axes([.165,.153,.328,.240])
    c=fig.add_axes([.71,.153,.254,.240])
    for ax in (a,b,c):end_style(ax)
    xx=np.arange(12)
    bottom=np.zeros(12)
    for (_,fill,edge,hatch),values in zip(CATS,counts.T):
        a.bar(xx,values,bottom=bottom,width=.72,color=fill,edgecolor=edge,lw=.45,hatch=hatch,zorder=2)
        bottom+=values
    a.set(xlim=(-.65,11.65), ylim=(0,10.1),yticks=[0,2,4,6,8,10],ylabel="Tasks per epoch",
          xticks=xx,xticklabels=["I","II","III"]*4)
    for j,y in enumerate([2023,2024,2025,2026]):
        a.text(3*j+1,10.43,str(y),ha="center",va="bottom",fontweight="bold")
        if j:a.axvline(j*3-.5,linestyle=":",color="#66757a",lw=.65,zorder=1)
    a.grid(axis="y",color="#e1e5e6",lw=.45)
    fig.text(.055,.974,"(a)  Effect of substituting the first observation on the next request",fontweight="bold",fontsize=9.5,va="top")
    fig.legend(handles=[Patch(facecolor=f,edgecolor=e,hatch=h,label=l,lw=.65) for l,f,e,h in CATS],
               loc="upper center",bbox_to_anchor=(.52,.954),ncols=3,frameon=False,
               borderaxespad=0,handlelength=1.4,columnspacing=1.6,handletextpad=.5)
    fig.text(.055,.466,"(b)  Fixed minus learned loss",weight="bold",fontsize=9.5)
    fig.text(.57,.466,"(c)  Substituted − observed route loss",weight="bold",fontsize=9.1)
    for i,period in enumerate(["2023-25","2026"]):
        y=1-i
        for subset,offset,m,col in [("all",.12,"o",BLUE),("evaluable",-.12,"s",RUST)]:
            rec=budget.loc[(budget.release==period)&(budget.subset==subset)].iloc[0]
            estimate(b,(rec.comparator_minus_learned,rec.paired_lo,rec.paired_hi),y+offset,m,col)
        rec=branch.loc[branch.release==period].iloc[0]
        estimate(c,(rec.alternate_minus_observed,rec.paired_lo,rec.paired_hi),y,"o",BLUE)
    for ax in (b,c):
        ax.set(yticks=[0,1],yticklabels=["2026","2023–25"],ylim=(-.42,1.42),xlabel="Brier loss difference (× 10⁻³)")
        ax.axvline(0,color="#7b8789",lw=.7,ls="--",zorder=0)
    b.set(xticks=[-1,0,.5],xlim=(-1.34,.8))
    c.set(xticks=[0,.5,1],xlim=(-.35,1.01))
    handles=[Line2D([],[],marker="o",ls="none",mfc=BLUE,mec=BLUE,label="All tasks"),
             Line2D([],[],marker="s",ls="none",mfc="white",mec=RUST,label="Evaluable tasks")]
    b.legend(handles=handles,loc="upper left",bbox_to_anchor=(-.04,-.38),frameon=False,ncols=2,
             handlelength=.85,columnspacing=1.25,borderaxespad=0)
    c.text(0,-.40,"Paired routes: 82 and 30 tasks",transform=c.transAxes,fontsize=8,va="top",ha="left")
    for fmt in ("svg","pdf","png"):
        meta={"Date":None} if fmt=="svg" else ({"CreationDate":None,"ModDate":None} if fmt=="pdf" else {})
        fig.savefig(DESTINATION/("Fig8."+fmt),dpi=600,metadata=meta)
    plt.close(fig)

if __name__=="__main__":
    main()
