"""Plot the independent neural/challenger league and its confirmation matches."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from cambio_charts import BLUE, GRID, MUTED, PAPER, TEAL, layout, panel, read_rows
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",nargs="?",type=Path,default=Path("cambio_final_results"))
    path=p.parse_args().directory
    raw=read_rows(path/"qualification.csv")
    result=json.loads((path/"result.json").read_text())
    scores=defaultdict(lambda:defaultdict(int))
    for row in raw:
        scores[row["style"]][int(row["block"])]+=int(row["win"])
    blocks=sorted({int(r["block"]) for r in raw})
    boot=np.random.default_rng(861).integers(0,len(blocks),(3500,len(blocks)))
    styles=sorted(scores,key=lambda name:-sum(scores[name].values()))
    points=np.asarray([[scores[s][i]/4 for i in blocks] for s in styles])
    means=points.mean(axis=1)
    lo,hi=np.quantile(points[:,boot].mean(axis=2),(.025,.975),axis=1)
    fig,(qual,final)=layout(
        "Which Cambio strategy generalizes?",
        f"{len(blocks)*8:,} rotating qualification games, then {result['held_out']['all']['n']:,} new paired deals",
        "Qualification seats rotate in four-game blocks. The finalist is chosen only from new challengers.\n"
        "The confirmation replay replaces that finalist with evolved rules on the same deals, against the same opponents.",
    )
    panel(qual,"Qualification wins",xlabel="Full-game win rate")
    y=np.arange(len(styles))
    qual.errorbar(means,y,xerr=np.maximum(0,[means-lo,hi-means]),ls="none",marker="o",
                  color=BLUE,capsize=3)
    qual.set_yticks(y,styles,fontsize=8)
    qual.invert_yaxis()
    qual.axvline(.25,color=MUTED,lw=1,ls="--")
    qual.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    panel(final,f"Confirmation · {result['selected']}",xlabel="Win-rate difference vs. evolved rules (percentage points)")
    metric=result["held_out"]
    groups=["physical","forgetful","all"]
    vals=np.array([[metric[k][s]*100 for s in ("diff","low","high")] for k in groups])
    final.errorbar(vals[:,0],np.arange(3),xerr=np.maximum(0,[vals[:,0]-vals[:,1],vals[:,2]-vals[:,0]]),
                   color=TEAL,ls="none",marker="o",capsize=4)
    final.axvline(0,color=MUTED,lw=1,ls="--")
    final.set_yticks(range(3),["Reference memory","Triple decay","Combined"],fontsize=8)
    final.invert_yaxis()
    for ax in (qual,final):
        ax.grid(axis="y",visible=False)
        ax.grid(axis="x",color=GRID,lw=.75)
    fig.subplots_adjust(left=.20,right=.965,wspace=.42)
    fig.savefig(path/"final-league.pdf",facecolor=PAPER)
    fig.savefig(path/"final-league.png",dpi=160,facecolor=PAPER)


if __name__=="__main__":
    main()
