"""Render the independent data coverage, baseline shift and rank associations."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from pathlib import Path
from witness import OUT

def main():
    winfont=Path("C:/Windows/Fonts/msyh.ttc")
    if winfont.exists():
        fm.fontManager.addfont(str(winfont))
        plt.rcParams["font.family"]=fm.FontProperties(fname=str(winfont)).get_name()
    plt.rcParams.update({"font.size":9,"axes.unicode_minus":False,"svg.fonttype":"path",
                         "axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white"})
    annual=pd.read_csv(OUT/"annual_transport.csv")
    strict=annual[annual["product"]=="2b"];rapid=annual[annual["product"]=="2a"]
    audit=json.loads((OUT/"rapid_audit.json").read_text())
    cat=json.loads((OUT/"catalog_audit.json").read_text())
    c1="#176f77";c2="#bd542c"
    fig,axes=plt.subplots(1,3,figsize=(12.5,3.8),gridspec_kw={"width_ratios":[1.15,1.05,.97]},layout="constrained")
    a,b,c=axes
    for ax in axes:
        ax.grid(axis="y",color="#e5e9e8",linewidth=.7,zorder=0)
        ax.set_axisbelow(True)
    a.bar(strict.year,100*strict.paired/strict.weeks,color=c1,label="2b 精处理")
    a.bar(rapid.year,100*rapid.paired/rapid.weeks,color=c2,label="2a 快速解")
    a.set(title="A   双站合格覆盖率",ylabel="合格周 / 完整日历周（%）",ylim=(0,108),yticks=[0,25,50,75,100])
    a.legend(frameon=False,loc="lower left",fontsize=8,facecolor="white",framealpha=.93).get_frame().set_visible(True)
    for ax in (a,b):
        ax.set_xticks([2010,2014,2018,2022,2026])
        ax.set_xlabel("年份")
    for name,color,marker in [("B003",c1,"o"),("B004",c2,"s")]:
        var=name+"_median_change_ns"
        b.plot(strict.year,strict[var],marker=marker,ms=3,color=color,label=name,linewidth=1.3)
        b.plot(rapid.year,rapid[var],marker=marker,ms=4,color=color,linestyle="--",markerfacecolor="white",linewidth=1.1)
    b.set(title="B   实测周增量的年度中位数",ylabel="周后段相对前段的变化（纳应变）")
    b.legend(frameon=False,fontsize=8)
    labels=["同期 GNSS","上周 GNSS","同期震颤"]
    vars=["west_mm_day","prior_week_west_mm_day","tremor_occupancy"]
    for year,color,d in [("2023_2025",c1,-.10),("2026",c2,.10)]:
        for j,var in enumerate(vars):
            r=(cat["new_2026_correlation"] if year=="2026" and var=="tremor_occupancy"
               else audit[year]["correlations"][var])
            rho=r["rho"];lo,hi=r["block_ci"];level=2-j+d
            c.errorbar(rho,level,xerr=[[rho-lo],[hi-rho]],fmt="o",ms=4,color=color,capsize=2,
                       label=("2023–25" if year=="2023_2025" else "2026") if j==0 else None)
    c.axvline(0,color="#454d50",linestyle=":",linewidth=.8)
    c.set(title="C   对双站强度的周级关联",yticks=[2,1,0],yticklabels=labels,xlim=(-.65,.65),
          ylim=(-.55,2.55),xlabel="Spearman ρ 与四周块 95% 区间")
    c.legend(frameon=False,fontsize=8,ncol=2,loc="upper left")
    for ext in ("png","svg"):
        fig.savefig(OUT/("独立形变核验."+ext),dpi=230,bbox_inches="tight",pad_inches=.1)
    plt.close(fig)

if __name__=="__main__":
    main()
