"""Independent balanced league and confirmatory tests for frozen Cambio agents."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import importlib
import json
from pathlib import Path
from random import Random

import numpy as np

from cambio_arena import STYLES
from cambio_engine import play_game
from cambio_neural import NeuralPlayer, TABLES, round_factory
from run_cambio_neural import write


@lru_cache(maxsize=32)
def load_player(spec):
    if spec in ("neural","imitation"):
        with np.load("cambio_neural_results/models.npz") as file:
            return NeuralPlayer(tuple(file[f"{spec}_{j}"] for j in range(6)))
    if ":" not in spec:
        return STYLES[spec]
    module, maker, *arg=spec.split(":")
    factory=getattr(importlib.import_module(module),maker)
    return factory(*arg)


def match(task):
    block,seed,environment,lineup=task
    game=play_game([load_player(spec) for _,spec in lineup],seed,
                   round_factory=round_factory(seed,TABLES[environment]))
    counts=[0]*4
    misses=[0]*4
    for r in game["rounds"]:
        for item in r["calls"]:
            if item["status"]!="canceled":
                p=item["player"]
                counts[p]+=1
                misses[p]+=int(item["status"]=="fail")
    return [{"block":block,"seed":seed,"table":environment,"seat":seat,
             "style":tag,"win":int(seat==game["winner"]),"total":game["totals"][seat],
             "calls":counts[seat],"failed":misses[seat],"rounds":len(game["rounds"]),
             "opponents":"|".join(name for idx,(name,_) in enumerate(lineup) if idx!=seat)}
            for seat,(tag,_) in enumerate(lineup)]


def balanced_tasks(roster, rng, blocks):
    for block in range(blocks):
        entries=list(roster.items())
        rng.shuffle(entries)
        for i in range(0,len(entries),4):
            seed=rng.getrandbits(63)
            table=("physical","forgetful")[(block+i//4)%2]
            group=entries[i:i+4]
            for seat in range(4):
                yield block,seed,table,tuple(group[seat:]+group[:seat])


def confirm_tasks(winner, key, rng, games):
    for block in range(games):
        seed=rng.getrandbits(63)
        focal=block%4
        table=("physical","forgetful")[(block//4)%2]
        opponents=[("evolved rules","evolved"),("imitation net","imitation"),
                   (variant:=rng.choice(("repeat_evolved","early_peek","margin_match","clue_reader")),variant)]
        rng.shuffle(opponents)
        for candidate in [("challenger",key),("rules control","evolved")]:
            line=opponents[:]
            line.insert(focal,candidate)
            yield block,seed,table,tuple(line)


def run_stage(pool,tasks):
    return [row for match_rows in pool.map(match,tasks,chunksize=6) for row in match_rows]


def summaries(rows):
    grouped=defaultdict(list)
    for r in rows:
        grouped[r["style"]].append(r)
    return sorted([{
        "style":name,"games":len(games),"wins":sum(r["win"] for r in games),
        "win_rate":np.mean([r["win"] for r in games]),
        "mean_total":np.mean([r["total"] for r in games]),
        "failure_rate":sum(r["failed"] for r in games)/max(1,sum(r["calls"] for r in games)),
    } for name,games in grouped.items()],key=lambda r:-r["win_rate"])


def confirm_summary(rows):
    pair=defaultdict(dict)
    for r in rows:
        if r["style"] in ("challenger","rules control"):
            pair[r["block"]][r["style"]]=r
    rng=np.random.default_rng(1618)
    summary={}
    for key in ("physical","forgetful","all"):
        groups=[p for p in pair.values() if key in ("all",p["challenger"]["table"])]
        wins,bases=np.asarray([(p["challenger"]["win"],p["rules control"]["win"]) for p in groups]).T
        difference=wins-bases
        boot=rng.integers(0,len(groups),size=(3000,len(groups)))
        lo,hi=np.quantile(difference[boot].mean(axis=1),(.025,.975))
        summary[key]={"n":len(groups),"challenger":wins.mean(),"rules":bases.mean(),
                      "diff":difference.mean(),"low":lo,"high":hi}
    return summary


def specs_from_cli(raw):
    challenger={}
    for item in raw:
        name,sep,factory=item.partition("=")
        if not sep:
            raise ValueError("Expected NAME=module:factory[:arg]")
        challenger[name]=factory
    return challenger


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate",action="append",default=[])
    p.add_argument("--blocks",type=int,default=84)
    p.add_argument("--confirm",type=int,default=800)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--output",type=Path,default=Path("cambio_final_results"))
    a=p.parse_args()
    candidates=specs_from_cli(a.candidate)
    if len(candidates)>3:
        p.error("This tournament is configured for up to three challengers")
    roster={"evolved rules":"evolved","first evolved net":"neural","imitation net":"imitation",
            "earlier cautious":"cautious","second evolved rules":"repeat_evolved"}
    roster.update(candidates)
    for fallback in ("clue_reader","margin_match","scoreboard"):
        if len(roster)<8:
            roster[fallback]=fallback
    candidates=candidates or {name:key for name,key in roster.items() if name==key}
    for spec in roster.values():
        load_player(spec)
    a.output.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        games=run_stage(pool,list(balanced_tasks(roster,Random(7171319),a.blocks)))
        write(a.output/"qualification.csv",games)
        results=summaries(games)
        write(a.output/"qualification_summary.csv",results)
        selected=next(r["style"] for r in results if r["style"] in candidates)
        print("Qualification:",[(r["style"],r["wins"],r["games"]) for r in results],flush=True)
        confirmation=run_stage(pool,list(confirm_tasks(selected,candidates[selected],Random(886314),a.confirm)))
        write(a.output/"confirmation.csv",confirmation)
        result={"selected":selected,"policies":roster,"held_out":confirm_summary(confirmation)}
        (a.output/"result.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
