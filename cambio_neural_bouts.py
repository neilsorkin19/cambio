"""Play neural and hand-written Cambio agents on the same physical table."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from random import Random

import numpy as np

from cambio_arena import STYLES
from cambio_engine import play_game
from cambio_neural import TABLES, NeuralPlayer, round_factory
from run_cambio_neural import write


def bout(task):
    seed, table, order, models = task
    bots=[NeuralPlayer(models[tag]) if tag in models else STYLES[tag] for tag in order]
    game=play_game(bots,seed,round_factory=round_factory(seed,table))
    return [
        dict(seed=seed, table=table.name, seat=i, policy=tag, win=int(i==game["winner"]),
             score=game["totals"][i], opener=int(i==game["rounds"][0]["starter"]))
        for i,tag in enumerate(order)
    ]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("cambio_neural_results"))
    p.add_argument("--games",type=int,default=640)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--forgetting",type=float,help="Override the loss multiplier on all bout tables")
    p.add_argument("--reaction-ms",type=float,default=180)
    p.add_argument("--reach-speed",type=float,default=2.4)
    p.add_argument("--pile",type=float,nargs=2,metavar=("X","Y"),default=(.16,-.12))
    p.add_argument("--seats",type=float,nargs=8,metavar="METRES",
                   help="Override the four clockwise X,Y pairs")
    a=p.parse_args()
    if a.games<4 or a.games%4 or a.reach_speed<=0 or a.reaction_ms<0 or (a.forgetting is not None and a.forgetting<0):
        p.error("Use complete four-game blocks and nonnegative dials with positive reach speed")
    seats=tuple(zip(a.seats[::2],a.seats[1::2])) if a.seats else TABLES["physical"].seats
    if len(set(seats))!=4 or (0.,0.) in seats:
        p.error("Seat coordinates must be distinct and off center")
    with np.load(a.output/"models.npz") as data:
        models={t:tuple(data[f"{t}_{j}"] for j in range(6)) for t in ("neural","imitation")}
    rng=Random(710125)
    tasks=[]
    for i in range(a.games):
        if i%4==0:
            base=["neural","imitation","evolved",rng.choice(["margin_match","red_king_pickup","clue_reader"])]
            rng.shuffle(base)
            seed=rng.getrandbits(63)
        order=tuple(base[i%4:]+base[:i%4])
        table=TABLES[("physical","forgetful")[(i//4)%2]]
        table=replace(table, forgetting=table.forgetting if a.forgetting is None else a.forgetting,
                      pile=tuple(a.pile),seats=seats,reaction_ms=a.reaction_ms,reach_m_per_s=a.reach_speed)
        tasks.append((seed,table,order,models))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows=[row for group in pool.map(bout,tasks,chunksize=5) for row in group]
    write(a.output/"bouts.csv",rows)
    for style in ("neural","imitation","evolved","margin_match","red_king_pickup","clue_reader"):
        subset=[x for x in rows if x["policy"]==style]
        if subset:
            print(style, sum(x["win"] for x in subset),len(subset))


if __name__=="__main__":
    main()
