"""Match extreme grab speed against perfect memory in the full Python simulator."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import numpy as np

from cambio_az_network import PolicyValue
from cambio_az_search import CALL, DirectPlayer
from cambio_engine import play_game
from cambio_neural import TABLES, TimedRound
from run_cambio_az import write


BASE = ("normal", 1)
FAST_MILD = ("fast", 1.5)
SLOW_PERFECT = ("slow", 0)
CASES = {
    "standard": BASE,
    "fast with mild forgetting": FAST_MILD,
    "slow with perfect recall": SLOW_PERFECT,
    "fast with perfect recall": ("fast", 0),
    "slow with mild forgetting": ("slow", 1.5),
}


class Recall:
    def __init__(self, rng, multiplier):
        self.rng = rng
        self.exponent = 1 / multiplier if multiplier else None

    def random(self):
        return self.rng.random() ** self.exponent if self.exponent is not None else 0.


class AdvantageRound(TimedRound):
    def delay(self, action, prepared):
        delay = super().delay(action, prepared)
        speed = self.abilities[action[0]][0]
        if speed == "fast":
            return 0.
        return max(1., delay + (250. if speed == "slow" else 0.))

    def log(self, event, **details):
        super().log(event, **details)
        if event == "match":
            self.hit_counts[details["player"]] += 1
        elif event == "timed_contest":
            self.contest_counts[details["player"]] += 1


def setup(checkpoint):
    global BOT
    BOT = DirectPlayer(PolicyValue.load(checkpoint), heads=(CALL,))


def game(seed, abilities):
    rng = Random(seed ^ 1262457)
    memory = [Recall(Random(rng.getrandbits(64)), mult) for _, mult in abilities]
    timing = Random(rng.getrandbits(64))
    hits, contests = [0] * 4, [0] * 4

    def factory(*args):
        state = AdvantageRound(*args).configure(TABLES["physical"], memory, timing)
        state.abilities = abilities
        state.hit_counts = hits
        state.contest_counts = contests
        return state

    outcome = play_game([BOT] * 4, seed, round_factory=factory)
    scores = outcome["totals"]
    turns = sum(r["turns"] for r in outcome["rounds"])
    return [(int(outcome["winner"] == p), scores[p],
             max(0, scores[p] - min(scores)), hits[p], contests[p], turns)
            for p in range(4)]


def evaluate(task):
    seed, seat, second = task
    rows = []
    for config in CASES.values():
        abilities = [BASE] * 4
        abilities[seat] = config
        rows.append(game(seed, abilities)[seat])
    for fast, slow in ((seat, second), (second, seat)):
        abilities = [BASE] * 4
        abilities[fast], abilities[slow] = FAST_MILD, SLOW_PERFECT
        result = game(seed, abilities)
        rows.extend((result[fast], result[slow]))
    return rows


def summary(name, values, reference, rng):
    d = values[:,0] - reference[:,0]
    n = len(d)
    # Direct comparisons average across the two seat assignments per seed.
    counts = np.bincount((2*d + 2).astype(int), minlength=5) / n
    samples = rng.multinomial(n, counts, size=16000)
    lo, hi = np.quantile(samples @ np.arange(-2, 3) / (2*n), [.025,.975])
    return dict(policy=name, deals=n, win_rate=values[:,0].mean(), win_delta=d.mean(),
                lo=lo, hi=hi, score=values[:,1].mean(), loss_gap=values[:,2].mean(),
                matches_per_100_turns=100*values[:,3].sum()/values[:,5].sum(),
                contests_per_100_turns=100*values[:,4].sum()/values[:,5].sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("cambio_az_results/model_100.json"))
    parser.add_argument("--deals", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=84516033)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.deals < 12 or args.deals % 4 or args.workers < 1:
        parser.error("Use a positive worker count and deal count divisible by four.")
    args.output.mkdir(parents=True, exist_ok=False)
    rng = Random(args.seed)
    fixtures = [(rng.getrandbits(63), i % 4, (i % 4 + 1 + (i // 4) % 3) % 4)
                for i in range(args.deals)]
    records = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup,
                             initargs=(args.checkpoint,)) as pool:
        for i, rows in enumerate(pool.map(evaluate, fixtures, chunksize=2), 1):
            records.append(rows)
            if i % 512 == 0:
                print(f"{i:,}/{args.deals:,} paired deals", flush=True)
    data = np.asarray(records)
    rng = np.random.default_rng(args.seed + 1)
    rows = [summary(name,data[:,i],data[:,0],rng) for i,name in enumerate(CASES)]
    rows.append(summary("fast minus slow, separate", data[:,1], data[:,2], rng))
    fast = data[:,[5,7]].mean(axis=1)
    slow = data[:,[6,8]].mean(axis=1)
    rows.append(summary("fast on shared table", fast, slow, rng))
    rows.append(summary("slow on shared table", slow, fast, rng))
    write(args.output / "summary.csv", rows)
    np.savez_compressed(args.output / "paired_games.npz", data=data, fixtures=fixtures, cases=tuple(CASES))
    for row in rows:
        print(row, flush=True)


if __name__ == "__main__":
    main()
