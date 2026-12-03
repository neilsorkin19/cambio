"""Record a physical-table Cambio game and render observer-specific forecast data."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from random import Random

import numpy as np

from cambio_arena import STYLES
from cambio_engine import card_name, play_game, value, VACANT
from cambio_neural import TABLES, TimedRound, round_factory

ROOT = Path(__file__).resolve().parent
EVENTS = {
    "opening", "draw", "replace", "discard", "own_peek", "opponent_peek", "blind_swap",
    "king_exchange", "match", "stack_penalty", "deck_penalty", "wrong_grab",
    "call", "call_canceled", "go_out", "score", "reshuffle", "forget_position",
}
# Jules uses the public-knowledge strategy in the guided Jack-chain replay.
POLICY = ["evolved", "repeat_evolved", "early_peek", "pass_aware"]
BASELINE = ["baseline"] * 4
RNG = np.random.default_rng(823174)
CARD_VALUES = np.array([value(c) for c in range(52)])
SAMPLES = 384


class RecordingRound(TimedRound):
    """Snapshot observer views at real engine events, including a private draw in transit."""

    def __init__(self, *args, frames, round_number, **kwargs):
        self.frames = frames
        self.round_number = round_number
        self.pending = None
        self.active = None
        super().__init__(*args, **kwargs)

    def log(self, event, **data):
        super().log(event, **data)
        if event not in EVENTS:
            return
        if event == "draw":
            self.active = data["player"]
            self.pending = (self.active, data["card"], data["source"] == "discard")
        elif event == "replace":
            self.pending = (data["player"], data["outgoing"], False)
        elif event == "discard":
            self.pending = None
        views = [self.view(i) for i in range(4)]
        revealed = event == "score"
        event_data = {k:v for k,v in data.items() if k != "cards"}
        self.frames.append({
            "e": event, "a": event_data, "r": self.round_number, "t": self.turn,
            "active": self.active if self.active is not None else self.starter,
            "starter": self.starter, "caller": self.caller, "pending": self.pending,
            "top": self.discards[-1] if self.discards else None,
            "deck": len(self.deck), "count": self.stack_count, "out": self.out.copy(),
            "totals": list(self.cumulative), "tie": self.tiebreak,
            "actual": [list(h) for h in self.hands],
            "views": [[list(h) for h in (self.hands if revealed else v.hands)] for v in views],
            "clues": [list(v.unlocated) if not revealed else [] for v in views],
            "publicSeen": [list(row) for row in self.public_seen_by],
            "passHints": [list(row) for row in self.no_match_ranks],
            "seen": [sorted(v.seen) for v in views],
        })


def recording_game(seed, lineup=POLICY):
    frames = []
    base = round_factory(seed, TABLES["physical"])
    # Initialize the random streams exactly as in the original physical-table engine.
    rng = Random(seed ^ 1262457)
    memory = [Random(rng.getrandbits(64)) for _ in range(4)]
    timing = Random(rng.getrandbits(64))

    def factory(*args):
        number = sum(f["e"] == "opening" for f in frames) + 1
        return RecordingRound(*args, frames=frames, round_number=number).configure(
            TABLES["physical"], memory, timing)

    policies = [STYLES[k] for k in lineup]
    ref = play_game(policies, seed, round_factory=base)
    game = play_game(policies, seed, round_factory=factory, trace=True)
    assert ref["totals"] == game["totals"], "Observer captures changed play"
    frames[-1]["winner"] = game["winner"]
    return game, frames


def choose_example():
    for seed in range(4201, 4270):
        game, frames = recording_game(seed)
        events = Counter(f["e"] for f in frames)
        if (5 <= len(game["rounds"]) <= 10 and events["stack_penalty"] >= 4
            and events["own_peek"] >= 4 and events["opponent_peek"] >= 4
            and events["forget_position"] >= 2 and any(
                r["scores"] != r["raw_scores"] for r in game["rounds"])):
            return game, frames
    raise RuntimeError("Could not find a replay containing all required events")


def empirical_rounds():
    series = {}
    with (ROOT.parent / "cambio_results/rounds.csv").open(newline="") as file:
        for r in csv.DictReader(file):
            key = (r["game_id"], r["round"])
            series.setdefault(key, [0]*4)[int(r["seat"])] = int(r["score"])
    return np.array(list(series.values()))


def forecast_future(totals, tiebreak, futures, permutes):
    """Simulate from settled scores using a common empirical round distribution."""
    still_open = np.ones(len(totals), dtype=bool)
    crossed = np.full(len(totals), tiebreak, dtype=bool)
    winners = np.full(len(totals), -1, dtype=int)
    for i in range(len(futures)+1):
        crossed |= totals.max(axis=1)>=100
        minima = totals.min(axis=1)
        terminal = still_open & crossed & ((totals == minima[:,None]).sum(axis=1)==1)
        winners[terminal] = totals[terminal].argmin(axis=1)
        still_open[terminal] = False
        if not still_open.any() or i == len(futures):
            break
        totals[still_open] += futures[i][permutes[i]][still_open]
    if (winners < 0).any():
        raise RuntimeError("An odds projection exceeded the continuation budget")
    return winners


def locate_clues(clues, order):
    """Place uncertain known cards without replacement, from compatible visible slots."""
    def visit(i, occupied):
        if i == len(clues):
            return occupied
        card, options = clues[i]
        for j in options[np.argsort(order[options])]:
            if int(j) not in occupied:
                result = visit(i+1, occupied | {int(j):card})
                if result is not None:
                    return result
        return None
    return visit(0, {})


def odds(frame, viewer, noise, rounds, perms):
    # Only the selected viewer's observed state is read here.
    hands = frame["views"][viewer]
    slots = [(owner,slot) for owner,h in enumerate(hands) for slot,c in enumerate(h) if c is None]
    fixed = np.array([sum(value(c) for c in h if c is not None and c != VACANT) for h in hands])
    seen = set(frame["seen"][viewer])
    pending = frame["pending"]
    if pending and (pending[0] == viewer or pending[2]):
        seen.add(pending[1])
    clues = sorted([(card, np.array([i for i,p in enumerate(slots) if p in places]))
                    for card,places in frame["clues"][viewer] if card not in seen],key=lambda x:len(x[1]))
    clue_cards = {c for c,_ in clues}
    own=np.tile(fixed,(SAMPLES,1))
    slot_owner=np.array([p for p,_ in slots],dtype=int)
    available = np.array(sorted(set(range(52))-seen-clue_cards))
    if not slots or not clues:
        located_count=len(slots)
        if located_count:
            draws=available[np.argsort(noise[:,available],axis=1)[:,:located_count]]
            for p in range(4):
                own[:,p]+=CARD_VALUES[draws[:,slot_owner==p]].sum(axis=1)
    else:
        for j in range(SAMPLES):
            # Shared pseudo-random orders make updates steady from one frame to the next.
            keys=np.argsort(noise[j,:len(slots)])
            assignment=locate_clues([(c, options) for c,options in clues],np.argsort(keys))
            if assignment is None:
                raise RuntimeError("Inconsistent forgotten-position clues")
            rest=iter(available[np.argsort(noise[j,available])])
            for i,(p,_) in enumerate(slots):
                own[j,p]+=value(assignment[i] if i in assignment else next(rest))
    raw = own.copy()
    if frame["caller"] is not None:
        call=frame["caller"]
        own[:,call] += 10*(raw[:,call]>raw.min(axis=1))
    elif frame["e"]!="score":
        pass
    if frame["e"]=="score":
        raw[:]=frame["a"]["raw_scores"]
        own[:]=frame["a"]["scores"]
    round_low=(own[:,viewer]==own.min(axis=1)).mean()
    totals=own+np.array(frame["totals"])
    win=forecast_future(totals.copy(),frame["tie"],rounds,perms)
    return {
        "self":round((win==viewer).mean()*100),
        "all":[round((win==p).mean()*100) for p in range(4)],
        "round":round(round_low*100),
        "estimate":round(raw[:,viewer].mean(),1),
        "range":np.quantile(raw[:,viewer],[.1,.9]).round().astype(int).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="Record a specific simulation seed")
    parser.add_argument("--baseline", action="store_true", help="Use the baseline policy in all four seats")
    parser.add_argument("--output", type=Path, default=ROOT / "replay-data.json")
    options = parser.parse_args()
    if options.baseline and options.seed is None:
        parser.error("--baseline requires a replay seed")
    game,frames=choose_example() if options.seed is None else recording_game(
        options.seed, BASELINE if options.baseline else POLICY)
    historical=empirical_rounds()
    noise=RNG.random((SAMPLES,52))
    unshuffled=historical[RNG.integers(0,len(historical),(32,SAMPLES))]
    orders=RNG.random((32,SAMPLES,4)).argsort(axis=-1)
    continuation=np.take_along_axis(unshuffled,orders,axis=-1)
    continuation_indices=np.tile(np.arange(SAMPLES),(len(continuation),1))
    for f in frames:
        f["odds"]=[odds(f,i,noise,continuation,continuation_indices) for i in range(4)]
        del f["seen"]
        del f["publicSeen"]
        del f["passHints"]
    path=options.output
    path.parent.mkdir(parents=True, exist_ok=True)
    data={"seed":game["seed"],"frames":frames,"names":["Maya","Theo","Inez","Jules"],
          "cards":[card_name(c) for c in range(52)]}
    path.write_text(json.dumps(data,separators=(",",":")),encoding="utf-8")
    print(f"{len(frames)} frames across {len(game['rounds'])} rounds. Final scores {game['totals']}.")
    print(Counter(f["e"] for f in frames))


if __name__=="__main__":
    main()
