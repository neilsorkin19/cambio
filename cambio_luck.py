"""Measure how reliably Cambio ranks a fixed stronger policy as games get longer."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from random import Random

import numpy as np

from cambio_arena import STYLES
from cambio_engine import play_game
from cambio_neural import TABLES,round_factory

TARGETS=(50,100,200,400)


def outcomes(rounds, seat, targets):
    results={}
    total=[0]*4
    triggered=set()
    for i,r in enumerate(rounds,1):
        total=[a+b for a,b in zip(total,r["scores"])]
        triggered.update(t for t in targets if max(total)>=t)
        if total.count(min(total))!=1:
            continue
        for t in sorted(triggered-results.keys()):
            score=total[seat]
            ranks=[v for p,v in enumerate(total) if p!=seat]
            results[t]={
                "rounds":i,"win":int(score==min(total)),
                "pairwise":sum(1 if score<v else .5 if score==v else 0 for v in ranks)/3,
                "advantage":sum(ranks)/3-score,
            }
    if len(results)!=len(targets):
        raise RuntimeError("Missing terminal score")
    return results


def simulate(task):
    seed,seat=task
    table=TABLES["physical"]
    teacher=STYLES["evolved"]
    original=STYLES["baseline"]
    bots=[original]*4
    bots[seat]=teacher
    game=play_game(bots,seed,round_factory=round_factory(seed,table),target_score=max(TARGETS))
    own=outcomes(game["rounds"],seat,TARGETS)
    control=play_game([original]*4,seed,round_factory=round_factory(seed,table))
    baseline=outcomes(control["rounds"],seat,(100,))[100]
    return [{"seed":seed,"seat":seat,"target":t,**own[t],
             "baseline_win":baseline["win"] if t==100 else ""} for t in TARGETS]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games",type=int,default=640)
    p.add_argument("--output",type=Path,default=Path("cambio_luck_results"))
    a=p.parse_args()
    rng=Random(21495975)
    fixtures=[(rng.getrandbits(63),i%4) for i in range(a.games)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=[r for group in pool.map(simulate,fixtures,chunksize=5) for r in group]
    a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/"games.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    boot=np.random.default_rng(421).integers(0,a.games,size=(4000,a.games))
    summary={}
    for t in TARGETS:
        setting=[r for r in rows if r["target"]==t]
        group={k:np.array([r[k] for r in setting]) for k in ("rounds","win","pairwise","advantage")}
        summary[t]={k:float(v.mean()) for k,v in group.items()}
        for k in ("win","pairwise"):
            summary[t][k+"_ci"]=np.quantile(group[k][boot].mean(axis=1),(.025,.975)).tolist()
        if t==100:
            base=np.array([r["baseline_win"] for r in setting])
            delta=group["win"]-base
            summary[t].update(baseline_rate=float(base.mean()),gain=float(delta.mean()),
                              gain_ci=np.quantile(delta[boot].mean(axis=1),(.025,.975)).tolist(),
                              flipped_to_win=int((delta==1).sum()),flipped_to_loss=int((delta==-1).sum()))
    print(json.dumps(summary,indent=2))
    (a.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    main()
