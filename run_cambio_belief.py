"""Paired full-game screening for the opponent-weighted challengers."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
from random import Random

import numpy as np

from cambio_belief import TEACHER, make_belief
from cambio_engine import play_game
from cambio_neural import NeuralPlayer, TABLES, round_factory


def setup(weights):
    global BOT_POOL
    with np.load(weights) as model:
        BOT_POOL = {
            "teacher": TEACHER,
            **{name: NeuralPlayer(tuple(model[f"{name}_{i}"] for i in range(6)))
               for name in ("neural", "imitation")},
        }


def run(task):
    trial, seed, seat, name, condition = task
    candidates = [BOT_POOL[key] for key in ("teacher", "neural", "imitation")]
    candidates.insert(seat, TEACHER if name == "teacher" else make_belief(name))
    factory = round_factory(seed,TABLES[condition])
    game = play_game(candidates, seed, round_factory=factory)
    calls = [call for rnd in game["rounds"] for call in rnd["calls"]
             if call["player"] == seat and call["status"] != "canceled"]
    failures = sum(call["status"] == "fail" for call in calls)
    return {
        "table": condition, "trial": trial, "seed": seed, "seat": seat,
        "policy": name, "win": int(game["winner"] == seat),
        "score": game["totals"][seat],
        "margin": game["totals"][seat] - min(x for pos,x in enumerate(game["totals"]) if pos != seat),
        "calls": len(calls), "failures": failures,
    }


def save(path, rows):
    with path.open("w",newline="",encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games",type=int,default=160)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--seed",type=int,default=621199397)
    parser.add_argument("--tables",nargs="+",default=["instant", "physical"])
    parser.add_argument("--styles",nargs="+",default=["tactical","calls","combined","powers","matches","full"])
    parser.add_argument("--out",type=Path,default=Path("cambio_belief_results"))
    parser.add_argument("--weights",type=Path,default=Path("cambio_neural_results/models.npz"))
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    rng=Random(args.seed)
    fixtures=[(rng.getrandbits(63),rng.randrange(4)) for _ in range(args.games)]
    names=["teacher",*args.styles]
    tasks=[(i,s,p,style,t) for t in args.tables for style in names
           for i,(s,p) in enumerate(fixtures)]
    games = []
    with ProcessPoolExecutor(args.workers,initializer=setup,initargs=(args.weights,)) as pool:
        for row in pool.map(run,tasks,chunksize=6):
            games.append(row)
            if len(games) % args.games == 0:
                batch = games[-args.games:]
                print(row["table"], row["policy"], sum(r["win"] for r in batch),
                      f"of {args.games}, mean score {np.mean([r['score'] for r in batch]):.2f}", flush=True)
    save(args.out/"games.csv",games)
    grouped=defaultdict(list)
    for row in games:
        grouped[row["table"],row["policy"]].append(row)
    indexer=np.random.default_rng(args.seed).integers(0,args.games,size=(3000,args.games))
    rows=[]
    for table in args.tables:
        baseline=grouped[table,"teacher"]
        for name in names:
            records=grouped[table,name]
            wins=np.array([r["win"] for r in records])
            delta=wins-np.array([r["win"] for r in baseline])
            lo,hi=np.quantile(delta[indexer].mean(axis=1),(.025,.975))
            margins=np.array([r["margin"] for r in records])-np.array([r["margin"] for r in baseline])
            mlo,mhi=np.quantile(margins[indexer].mean(axis=1),(.025,.975))
            rows.append({"table":table,"policy":name,"n":len(records),"wins":sum(wins),
                         "win_share":wins.mean(),"delta_win":delta.mean(),"delta_low":lo,"delta_high":hi,
                         "mean_margin":np.mean([r["margin"] for r in records]),
                         "margin_delta":margins.mean(),"margin_low":mlo,"margin_high":mhi,
                         "failed_call_share":sum(r["failures"] for r in records)/max(1,sum(r["calls"] for r in records))})
    save(args.out/"summary.csv",rows)


if __name__=="__main__":
    main()
