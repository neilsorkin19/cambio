"""Matched full-engine replays for the CUDA elite memory study."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from random import Random

import numpy as np

from cambio_az_network import PolicyValue
from cambio_az_search import CALL, DirectPlayer
from cambio_engine import VACANT, card_name, play_game, rank, value
from cambio_neural import TABLES, TimedRound
from cambio_policy import unknown_mean
from cambio_replay.build_replay import RecordingRound
from run_cambio_az import write


MODES = ("equal recall", "worse recall", "replace within 4", "replace and infer",
         "replace infer and peek", "equal recall with tactics")
RECOVER = MODES[3:]
PEEK = MODES[4:]


class RecallDraw:
    def __init__(self, source, multiplier):
        self.source = source
        self.inverse = 1 / multiplier

    def random(self):
        return self.source.random() ** self.inverse


def deduce(view):
    hands = [list(hand) for hand in view.hands]
    options = {card: {(p, s) for p, s in locations if hands[p][s] is None}
               for card, locations in view.unlocated}
    found = {}
    while options:
        singles = {card: next(iter(slots)) for card, slots in options.items() if len(slots) == 1}
        if not singles or len(set(singles.values())) != len(singles):
            break
        found.update(singles)
        located = set(singles.values())
        options = {card: slots - located for card, slots in options.items() if card not in singles}
    if not found:
        return view
    for card, (p, s) in found.items():
        hands[p][s] = card
    return replace(view, hands=tuple(map(tuple, hands)), seen=view.seen.union(found),
                   unlocated=tuple(clue for clue in view.unlocated if clue[0] not in found))


class Coach:
    def view(self, player):
        raw = super().view(player)
        return deduce(raw) if player == self.focal and self.infer and raw.unlocated else raw


class CoachingRound(Coach, TimedRound):
    pass


class CoachingRecordingRound(Coach, RecordingRound):
    pass


class Learner(DirectPlayer):
    def __init__(self, model, mode, interventions=None):
        super().__init__(model, heads=(CALL,))
        self.mode = mode
        self.interventions = interventions
        self.round = 0

    def play(self, view, card):
        slot = super().play(view, card)
        if self.mode in MODES[:2] or slot is None:
            return slot
        known = view.hands[view.player]
        if None not in known or known[slot] is None or any(
            c is not None and c != VACANT and rank(c) == rank(card) for c in known
        ):
            return slot
        if self.mode in PEEK and 7 <= rank(card) <= 9 and value(known[slot]) >= 12:
            return None
        if rank(card) <= 4:
            mean = unknown_mean(view.seen)
            if mean > value(card) and value(known[slot]) - mean <= 4:
                if self.interventions is not None:
                    self.interventions.append({
                        "round": self.round, "turn": view.turn, "draw": card,
                        "hand": known, "usual": slot, "alternate": known.index(None),
                        "estimated_unknown": mean,
                    })
                return known.index(None)
        return slot


def setup(checkpoint):
    global MODEL
    MODEL = PolicyValue.load(checkpoint)


def game(seed, seat, table_name, mode, record=False):
    frames = [] if record else None
    interventions = [] if record else None
    focal = Learner(MODEL, mode, interventions)
    opponents = [DirectPlayer(MODEL, heads=(CALL,))] * 3
    opponents.insert(seat, focal)
    rng = Random(seed ^ 1262457)
    memory = [Random(rng.getrandbits(64)) for _ in range(4)]
    timing = Random(rng.getrandbits(64))
    multiplier = 1 if mode in (MODES[0], MODES[-1]) else 1.5

    def factory(*args):
        focal.round += 1
        if record:
            state = CoachingRecordingRound.__new__(CoachingRecordingRound)
            state.focal, state.infer = seat, mode in RECOVER
            state.__init__(*args, frames=frames, round_number=focal.round)
        else:
            state = CoachingRound(*args)
            state.focal, state.infer = seat, mode in RECOVER
        # Wrap the original random generator once for this round only.
        streams = list(memory)
        streams[seat] = RecallDraw(memory[seat], multiplier)
        return state.configure(TABLES[table_name], streams, timing)

    result = play_game(opponents, seed, trace=record, round_factory=factory)
    scores = result["totals"]
    margin = scores[seat] - min(score for p, score in enumerate(scores) if p != seat)
    if record:
        return {"frames": frames, "interventions": interventions, "totals": scores,
                "winner": result["winner"], "gap": max(margin, 0)}
    failures = sum(call["player"] == seat and call["status"] == "fail"
                   for rnd in result["rounds"] for call in rnd["calls"])
    return (result["winner"] == seat, max(margin, 0), margin, scores[seat], failures)


def evaluate(task):
    seed, seat, table = task
    return [game(seed, seat, table, mode) for mode in MODES]


def summarize(data, seed):
    rows = []
    rng = np.random.default_rng(seed)
    for i, mode in enumerate(MODES):
        y = data[:, i]
        for ri in (0, 1):
            old = data[:, ri]
            paired = y - old
            gap = paired[:, 1]
            interval = 1.96 * gap.std(ddof=1) / np.sqrt(len(y))
            wins = paired[:, 0]
            f = np.bincount(wins + 1, minlength=3) / len(wins)
            d = rng.multinomial(len(wins), f, size=20_000)
            lo, hi = np.quantile((d[:,2]-d[:,0]) / len(wins), [.025,.975])
            lost = (y[:, 1] > 0) & (old[:, 1] > 0)
            rows.append(dict(policy=mode, reference=MODES[ri], games=len(y), wins=int(y[:,0].sum()),
                             win_delta=wins.mean(), win_lo=lo, win_hi=hi,
                             loss_gap=y[:,1].mean(), gap_delta=gap.mean(),
                             gap_lo=gap.mean()-interval, gap_hi=gap.mean()+interval,
                             loss_15=(y[:,1]>=15).mean(), both_lost=lost.sum(),
                             both_lost_gap_delta=gap[lost].mean(), final_score=y[:,3].mean(),
                             failed_calls=y[:,4].mean()))
    return rows


def example(output, fixtures, data):
    baseline, adapted = data[:,1,1], data[:,2,1]
    improved_score = data[:,2,3] < data[:,1,3]
    for i in np.flatnonzero((adapted > 0) & (baseline - adapted >= 5) &
                            (baseline - adapted <= 14) & improved_score):
        seed, seat, table = fixtures[i]
        tactic = game(seed, seat, table, MODES[2], record=True)
        if not tactic["interventions"]:
            continue
        ordinary = game(seed, seat, table, MODES[1], record=True)
        assert baseline[i] == ordinary["gap"] and adapted[i] == tactic["gap"]
        chosen = tactic["interventions"][0]
        r, turn = chosen["round"], chosen["turn"]
        summary = {"seed": seed, "seat": seat, "table": table, "decision": chosen,
                   "cards": [card_name(c) for c in range(52)]}
        for label, path in (("ordinary", ordinary), ("tactic", tactic)):
            frames = path.pop("frames")
            path.pop("interventions")
            replace_frame = next(f for f in frames if f["r"] == r and f["t"] == turn and
                                 f["e"] == "replace" and f["a"]["player"] == seat)
            path["replaced"] = replace_frame["a"]
            path["score_in_round"] = next(f["a"]["scores"] for f in frames if f["r"] == r and f["e"] == "score")
            path["turn_frames"] = [f for f in frames if f["r"] == r and f["t"] == turn]
            summary[label] = path
        (output / "example.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Replay: seat {seat+1}, round {r}, turn {turn}, loss gap {baseline[i]} to {adapted[i]}", flush=True)
        return
    raise RuntimeError("No crossing example found")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("cambio_az_results/model_100.json"))
    parser.add_argument("--deals", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=29512638)
    args = parser.parse_args()
    if args.deals < 8 or args.deals % 8 or args.workers < 1:
        parser.error("Deal count must be a positive multiple of eight")
    rng = Random(args.seed)
    fixtures = [(rng.getrandbits(63), (i//2)%4, ("physical","forgetful")[i%2])
                for i in range(args.deals)]
    records = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup, initargs=(args.checkpoint,)) as pool:
        for i, rows in enumerate(pool.map(evaluate, fixtures, chunksize=2), 1):
            records.append(rows)
            if i % 512 == 0:
                print(f"{i:,}/{args.deals:,} matched deals per policy", flush=True)
    data = np.asarray(records)
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "python_summary.csv", summarize(data, args.seed + 1))
    np.savez_compressed(args.output / "python_matches.npz", records=data, modes=MODES,
                        seeds=[fixture[0] for fixture in fixtures])
    setup(args.checkpoint)
    example(args.output, fixtures, data)


if __name__ == "__main__":
    main()
