"""Plot post-hoc two-stage scoring at the terminal observations of each frozen route."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "图件/P2"


def main():
    d = pd.read_csv(HERE/"summary.csv")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,
                         "text.color":"#25343a","axes.labelcolor":"#25343a",
                         "xtick.color":"#25343a","ytick.color":"#25343a",
                         "svg.fonttype":"none","pdf.fonttype":42,
                         "svg.hashsalt":"cascadia-two-outcomes-07"})
    fig = plt.figure(figsize=(170/25.4,70/25.4))
    specs = [("brier_valid", .145, .326, "(a)  Can the windows be evaluated?",
              [-.008,.103], [0,.025,.05,.075,.1], ["0",".025",".050",".075",".100"]),
             ("brier_direction_if_valid", .622, .34, "(b)  Direction when evaluable",
              [-.0052,.0018], [-.004,-.002,0,.001], ["−.004","−.002","0",".001"])]
    for key,x0,width,title,limits,at,labels in specs:
        ax = fig.add_axes([x0,.245,width,.525])
        fig.text(x0-.105,.90,title,weight="bold",fontsize=9)
        ax.set(xlim=limits,ylim=(-.52,1.47),xticks=at,xticklabels=labels,
               yticks=[1,0],yticklabels=["2023–25","2026"])
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#879398")
        ax.tick_params(length=3,width=.6)
        ax.tick_params(axis="y",length=0)
        ax.axvline(0,color="#727d80",linestyle=(0,(3,3)),linewidth=.85,zorder=0)
        for y,period,shape,colour,fill in [(1,"2023-25","o","#1d607d","#1d607d"),(0,"2026","s","#38474c","white")]:
            row=d.loc[(d.score==key)&(d.period==period)].iloc[0]
            if pd.notna(row.lo):
                ax.plot([row.lo,row.hi],[y,y],color=colour,lw=1.3,
                        marker="|",ms=7,mew=1.0,zorder=2)
            ax.plot(row.fixed_minus_learned,y,marker=shape,mec=colour,mfc=fill,ms=6,mew=1.1,zorder=3)
            plural="blocks" if row.blocks!=1 else "block"
            # Counts sit on their own line, clear of the estimates and intervals.
            ax.text(.01,y-.24,f"{int(row.tasks)} tasks · {int(row.blocks)} {plural}",
                    transform=ax.get_yaxis_transform(),ha="left",va="center",size=8.1,color="#4d585d",
                    bbox=dict(facecolor="white",edgecolor="none",pad=.35))
    fig.text(.5,.047,"Brier loss difference (fixed − learned)",ha="center",size=9)
    for ext in ("svg","pdf","png"):
        meta={"Date":None} if ext=="svg" else {"CreationDate":None,"ModDate":None} if ext=="pdf" else {}
        fig.savefig(OUT/f"Fig9.{ext}",dpi=600,metadata=meta,facecolor="white")
    plt.close(fig)

if __name__=="__main__":
    main()
