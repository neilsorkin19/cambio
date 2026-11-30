"""Recover the first physical-table win changed by the learned policy."""

import json
from pathlib import Path

import numpy as np

from cambio_arena import STYLES, read_records
from cambio_engine import play_game, card_name
from cambio_neural import TABLES, NeuralPlayer, round_factory
from run_cambio_neural import fixtures


def public_line(event):
    name=event["event"]
    if name=="draw":
        return f"seat {event['player']+1} draws from {event['source']}"
    if name=="discard":
        return f"seat {event['player']+1} discards {card_name(event['card'])}"
    if name=="call":
        return f"seat {event['player']+1} calls Cambio"
    if name=="match":
        return f"seat {event['player']+1} matches {card_name(event['card'])}"
    if name=="replace":
        return f"seat {event['player']+1} replaces slot {event['slot']+1}"
    return name.replace("_"," ")


def main():
    path=Path("cambio_neural_results")
    raw=read_records(path/"games.csv")
    ref={int(r["seed"]):r for r in raw if r["table"]=="physical" and r["policy"]=="evolved"}
    learned=[r for r in raw if r["table"]=="physical" and r["policy"]=="neural"]
    row=next((r for r in learned if r["win"]=="1" and ref[int(r["seed"])]["win"]=="0"),None)
    if row is None:
        row=next(r for r in learned if r["win"]!=ref[int(r["seed"])]["win"])
    train=json.loads((path/"training.json").read_text())
    seed, seat, rivals=next(f for f in fixtures(train["seed"]+900000,len(learned)) if f[0]==int(row["seed"]))
    with np.load(path/"models.npz") as data:
        weights=tuple(data[f"neural_{i}"] for i in range(6))
    games={}
    for tag,bot in (("evolved rules",STYLES["evolved"]),("evolved neural",NeuralPlayer(weights))):
        players=[STYLES[t] for t in rivals]
        players.insert(seat,bot)
        games[tag]=play_game(players,seed,trace=True,round_factory=round_factory(seed,TABLES["physical"]))
    (path/"example-replay.json").write_text(json.dumps(games,indent=2))
    one,two=games.values()
    lines=["# A paired physical-table replay","",
           f"Seed {seed}, with the focal policy at seat {seat+1}. This example was selected for a changed winner.",
           "",f"- Evolved rules totals by seat: {one['totals']}.",
           f"- Evolved neural totals by seat: {two['totals']}.",""]
    for i,(ra,rb) in enumerate(zip(one["rounds"],two["rounds"]),1):
        a,b=ra["trace"],rb["trace"]
        if a!=b:
            pos=next(j for j,(ea,eb) in enumerate(zip(a,b)) if ea!=eb)
            lines.extend([f"The first divergent event was in round {i}, turn {min(a[pos]['turn'],b[pos]['turn'])}.",
                          "",f"- Rules: {public_line(a[pos])}.",
                          f"- Neural: {public_line(b[pos])}.","",
                          f"Round totals were {ra['scores']} with the rules player and {rb['scores']} with the net."])
            break
    (path/"example-replay.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__=="__main__":
    main()
