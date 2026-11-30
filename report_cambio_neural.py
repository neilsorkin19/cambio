"""Summarize neural Cambio experiments and render a two-page report."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from cambio_charts import BLUE,MUTED,TEAL,ORANGE,PAPER,layout,panel,read_rows
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter


ENV={"instant":"Instant reach","physical":"Physical table","forgetful":"3× memory decay",
     "perfect":"Perfect memory"}
BOT={"baseline":"Original rules","evolved":"Evolved rules","imitation":"Imitation net","neural":"Evolved net"}
COLORS=[MUTED,TEAL,ORANGE,BLUE]


def interval(diff, boot):
    return np.quantile(diff[boot].mean(axis=1),(.025,.975))


def effects(path, raw):
    trials={}
    for row in raw:
        trials.setdefault((row["table"],row["policy"]),[]).append(row)
    keys=trials[next(iter(trials))]
    boot=np.random.default_rng(512).integers(0,len(keys),size=(4000,len(keys)))
    output=[]
    for env in [*ENV,"all"]:
        for comparison in ("evolved","imitation"):
            diff=[]
            for table in ENV if env=="all" else [env]:
                a=trials[table,"neural"]
                b=trials[table,comparison]
                assert [(r["seed"],r["seat"]) for r in a]==[(r["seed"],r["seat"]) for r in b]
                diff.append(np.array([int(x["win"])-int(y["win"]) for x,y in zip(a,b)]))
            delta=np.mean(diff,axis=0)
            lo,hi=interval(delta,boot)
            output.append(dict(table=env,against=comparison,delta=float(delta.mean()),
                               low=float(lo),high=float(hi)))
    with (path/"effects.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]))
        w.writeheader()
        w.writerows(output)
    return {(r["table"],r["against"]):r for r in output}


def comparison(rows, paired):
    fig,(win,impact)=layout(
        "Can the learned player beat the hand-written bots?",
        f"{rows[0]['n']} fresh matched deals per policy per setting, rotating all four seats.",
        "Bootstraps resample matched deals. A positive difference means more games won by the evolved neural player.\n"
        "In each setting, every player uses the same memory and physical timing model.",
    )
    panel(win,"Full-game win rate","Share of games won")
    panel(impact,"Evolved net compared with both controls",xlabel="Win-rate difference (percentage points)")
    data={(r["table"],r["policy"]):float(r["win_rate"]) for r in rows}
    x=np.arange(4)
    for j,(tag,color) in enumerate(zip(BOT,COLORS)):
        win.bar(x+(j-1.5)*.18,[data[env,tag] for env in ENV],width=.16,color=color,label=BOT[tag])
    win.set_xticks(x,list(ENV.values()),fontsize=8)
    win.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    win.set_ylim(0,max(data.values())*1.38)
    win.legend(ncol=2,frameon=False,fontsize=8,loc="upper left")
    names=[*ENV,"all"]
    y=np.arange(len(names))
    for j,(against,color) in enumerate(zip(("evolved","imitation"),(TEAL,ORANGE))):
        r=[paired[k,against] for k in names]
        d=np.array([v["delta"]*100 for v in r])
        lo=np.array([v["low"]*100 for v in r])
        hi=np.array([v["high"]*100 for v in r])
        impact.errorbar(d,y+(j-.5)*.22,xerr=np.maximum(0,[d-lo,hi-d]),color=color,
                        ls="none",marker="o",capsize=3,label=BOT[against])
    impact.axvline(0,color=MUTED,ls="--",lw=1)
    impact.set_yticks(y,[*ENV.values(),"Average"],fontsize=8)
    impact.invert_yaxis()
    impact.legend(loc="upper right",fontsize=8,frameon=False)
    fig.subplots_adjust(wspace=.49)
    return fig


def tournament(history,bouts):
    fig,(train,pod)=layout(
        "Selection and direct competition",
        "The neural network starts by imitating a rules player, then its weights are mutated and tested in full games.",
        "Each generation uses new deals. Training wins are selection metrics. The direct games come from fresh seeds.\n"
        "Every direct-game block rotates all four policies through every seat on the same initial deal seed.",
    )
    panel(train,"Evolution tournament","Win rate","Generation")
    panel(pod,"Balanced direct games by physical seat","Win rate","Seat")
    for line,color,edge in [("Best",BLUE,min),("Median",TEAL,np.median)]:
        grouped=[]
        for g in sorted({int(r["generation"]) for r in history}):
            rates=[int(r["wins"])/int(r["games"]) for r in history if int(r["generation"])==g]
            grouped.append((g,max(rates) if line=="Best" else edge(rates)))
        train.plot(*np.asarray(grouped).T,marker="o",color=color,label=line)
    train.legend(frameon=False)
    train.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    for bot,color in zip(("evolved","imitation","neural"),(TEAL,ORANGE,BLUE)):
        rates=[]
        for seat in range(4):
            rs=[int(r["win"]) for r in bouts if r["policy"]==bot and int(r["seat"])==seat]
            rates.append(np.mean(rs))
        pod.plot(np.arange(1,5),rates,marker="o",label=BOT[bot],color=color)
    pod.set_xticks(np.arange(1,5))
    pod.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    pod.legend(frameon=False,fontsize=8)
    return fig


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",nargs="?",type=Path,default=Path("cambio_neural_results"))
    path=parser.parse_args().directory
    data=read_rows(path/"summary.csv")
    raw=read_rows(path/"games.csv")
    history=read_rows(path/"evolution.csv")
    bouts=read_rows(path/"bouts.csv")
    paired=effects(path,raw)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
    with PdfPages(path/"cambio-neural-figures.pdf") as pdf:
        for name,fig in (("held-out",comparison(data,paired)),("competition",tournament(history,bouts))):
            fig.savefig(path/(name+".png"),dpi=160,facecolor=PAPER)
            pdf.savefig(fig,facecolor=PAPER)
            plt.close(fig)
    tbl={f"{t}/{p}":[r["win_rate"] for r in data if r["table"]==t and r["policy"]==p][0]
         for t in ENV for p in BOT}
    print(json.dumps(tbl,indent=2))
    print("Mean neural effects",paired["all","evolved"],paired["all","imitation"])


if __name__=="__main__":
    main()
