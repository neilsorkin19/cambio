"""Plot the strength signal at each simulated Cambio score limit."""

import json
from pathlib import Path

import numpy as np
from cambio_charts import BLUE, MUTED, PAPER, TEAL, layout, panel
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    path=Path("cambio_luck_results")
    data=json.loads((path/"summary.json").read_text())
    fig,axes=layout(
        "How often does the stronger Cambio strategy come out ahead?",
        "Four players with the same timing and memory model. One uses the evolved strategy, three use the original.",
        "95% bootstrap intervals resample matched game seeds. Dashed lines show equal-strength reference rates.\n"
        "Pairwise ties are split equally. Longer score limits keep the same policy rules.",
    )
    xs=np.arange(len(data))
    for ax,key,color,title,reference in [
        (axes[0],"win",BLUE,"Wins the whole table",.25),
        (axes[1],"pairwise",TEAL,"Outscores a randomly chosen rival",.5),
    ]:
        panel(ax,title,"Share","Score limit and average rounds")
        points=np.asarray([a[key] for a in data.values()])
        low,high=np.asarray([a[key+"_ci"] for a in data.values()]).T
        ax.errorbar(xs,points,yerr=np.maximum(0,[points-low,high-points]),color=color,
                    ls="-",lw=1.7,marker="o",capsize=4)
        ax.set_xticks(xs,[f"{t} pts\n{d['rounds']:.1f} rounds" for t,d in data.items()],fontsize=8.5)
        ax.axhline(reference,color=MUTED,ls="--",lw=1)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_ylim(reference-.035,max(high)+.055)
        for x,p,h in zip(xs,points,high):
            ax.annotate(f"{p:.1%}",(x,h),xytext=(0,6),textcoords="offset points",
                        ha="center",fontsize=8.5,color=color)
    fig.savefig(path/"luck-and-skill.pdf",facecolor=PAPER)
    fig.savefig(path/"luck-and-skill.png",dpi=160,facecolor=PAPER)


if __name__=="__main__":
    main()
