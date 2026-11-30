"""Learn Cambio calls from paired rollouts of identical observable positions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
from copy import deepcopy

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from cambio_arena import STYLES
from cambio_engine import VACANT, play_game, value
from cambio_neural import TABLES, TEACHER, TimedRound, round_factory
from cambio_policy import unknown_mean


def features(view):
    """Information available to the calling player, clockwise from that seat."""
    player = view.player
    order = [(player + i) % 4 for i in range(4)]
    unknown_expected = unknown_mean(view.seen)
    rounds = []
    output = [view.turn, unknown_expected, len(view.seen), int(view.stack_count),
              (player - view.dealer) % 4, len(getattr(view, "unlocated", ()))]
    for owner in order:
        hand = view.hands[owner]
        known = [value(card) for card in hand if card not in (None, VACANT)]
        unknown_count = hand.count(None)
        known_total = sum(known)
        estimate = known_total + unknown_count * unknown_expected
        rounds.append(estimate)
        output.extend((estimate, known_total, unknown_count, len(known), max(known, default=0),
                       view.cumulative[owner], int(view.out[owner])))
    projected = [view.cumulative[p] + q for p, q in zip(order, rounds)]
    output.extend((min(rounds[1:]) - rounds[0], min(projected[1:]) - projected[0],
                   max(projected), max(view.cumulative), max(rounds)))
    return output


def eligible(view):
    """Limit learning to positions with a plausible call or imminent game ending."""
    own = TEACHER.estimate(view, view.player)
    return (TEACHER.call(view) or own <= 14
            or max(view.cumulative) >= 82 and own <= 22)


def forecast(scores, tiebreak):
    """Estimated fair-play win utility after the simulated remainder of a round."""
    sums = np.asarray(scores)
    lowest = sums == sums.min()
    if (max(sums) >= 100 or tiebreak) and lowest.sum() == 1:
        return lowest.astype(float)
    if max(sums) >= 100 or tiebreak:
        # More play needed on a tied lead, usually one further round.
        spread = 6.
    else:
        spread = 6. * max(1., (100 - max(sums)) / 15) ** 0.5
    odds = np.exp(-(sums - min(sums)) / spread)
    return odds / odds.sum()


def rollout(state, player, call):
    """Branch into precisely the regular rule transitions after a call decision."""
    continuation = object.__new__(TimedRound)
    continuation.__dict__ = deepcopy({
        name: value_ for name, value_ in vars(state).items()
        if name not in ("examples", "focal", "sampling_rng")
    })
    if call:
        continuation.declare(player)
    next_seat = (player + 1) % 4
    for _ in range(400):
        if continuation.final_queue is not None:
            while continuation.final_queue and continuation.out[continuation.final_queue[0]]:
                continuation.final_queue.pop(0)
            if not continuation.final_queue:
                break
            next_seat = continuation.final_queue.pop(0)
        else:
            if all(continuation.out):
                break
            while continuation.out[next_seat]:
                next_seat = (next_seat + 1) % 4
        continuation.take_turn(next_seat)
        if continuation.caller is None and not continuation.out[next_seat]:
            if continuation.policies[next_seat].call(continuation.view(next_seat)):
                continuation.declare(next_seat)
        if continuation.final_queue == [] or all(continuation.out):
            break
        next_seat = (next_seat + 1) % 4
    else:
        raise RuntimeError("Counterfactual round exceeded 400 turns")
    cards = [card for hand in continuation.hands for card in hand if card != VACANT]
    if sorted(continuation.deck + continuation.discards + cards) != list(range(52)):
        raise RuntimeError("Counterfactual round violated card conservation")
    raw = [sum(value(card) for card in hand if card != VACANT) for hand in continuation.hands]
    caller = continuation.caller
    if caller is not None and raw[caller] > min(raw):
        raw[caller] += 10
    totals = [x + y for x, y in zip(continuation.cumulative, raw)]
    return forecast(totals, continuation.tiebreak)[player], raw


class RecorderRound(TimedRound):
    def take_turn(self, player):
        super().take_turn(player)
        if (player != self.focal or self.caller is not None or self.out[player]
                or self.turn >= TEACHER.force_call_turn):
            return
        view = self.view(player)
        if not eligible(view):
            return
        if self.sampling_rng.random() > (0.85 if TEACHER.call(view) else 0.55):
            return
        called, _ = rollout(self, player, True)
        waited, _ = rollout(self, player, False)
        self.examples.append((features(view), called - waited))


def recorder_factory(seed, table, player, records):
    rng = Random(seed ^ 1262457)
    memory = [Random(rng.getrandbits(64)) for _ in range(4)]
    timing = Random(rng.getrandbits(64))
    sample_rng = Random(seed ^ 826172)

    def factory(*args):
        state = RecorderRound(*args).configure(table, memory, timing)
        state.examples, state.focal, state.sampling_rng = records, player, sample_rng
        return state

    return factory


@dataclass(frozen=True)
class CounterfactualPolicy:
    model: object
    threshold: float = 0.0
    endgame_only: bool = False

    def draw(self, view):
        return TEACHER.draw(view)

    def play(self, view, card):
        return TEACHER.play(view, card)

    def discard_swap(self, view):
        return TEACHER.discard_swap(view)

    def power(self, view, card):
        return TEACHER.power(view, card)

    def king_keep(self, view, card, target, slot):
        return TEACHER.king_keep(view, card, target, slot)

    def grab(self, view):
        return TEACHER.grab(view)

    def gift(self, view, recipient):
        return TEACHER.gift(view, recipient)

    def call(self, view):
        if view.caller is not None or view.out[view.player]:
            return False
        if (view.turn >= TEACHER.force_call_turn or not eligible(view)
                or self.endgame_only and max(view.cumulative) < 65):
            return TEACHER.call(view)
        return float(self.model.predict(np.asarray([features(view)]))[0]) > self.threshold


def load_policy(directory="cambio_counterfactual_results"):
    folder = Path(directory)
    settings = json.loads((folder / "selection.json").read_text())
    return CounterfactualPolicy(joblib.load(folder / "model.joblib"), **settings["settings"])


def fixture_set(n, seed):
    rng = Random(seed)
    for i in range(n):
        enemies = ["evolved", "repeat_evolved", rng.choice(
            ("cautious", "margin_match", "scoreboard", "clue_reader", "red_king_pickup")
        )]
        rng.shuffle(enemies)
        table = "physical" if i % 4 < 3 else "forgetful"
        yield rng.getrandbits(63), i % 4, enemies, table


def gather(fixture):
    seed, player, enemies, table_name = fixture
    records = []
    policies = [STYLES[name] for name in enemies]
    policies.insert(player, TEACHER)
    play_game(policies, seed, round_factory=recorder_factory(seed, TABLES[table_name], player, records))
    return records


def evaluate(task):
    fixture, candidate = task
    seed, player, enemies, table_name = fixture
    policies = [STYLES[name] for name in enemies]
    policies.insert(player, candidate)
    result = play_game(policies, seed, round_factory=round_factory(seed, TABLES[table_name]))
    calls = [c for rnd in result["rounds"] for c in rnd["calls"] if c["player"] == player]
    return {
        "seed": seed, "seat": player, "table": table_name, "win": int(result["winner"] == player),
        "score": result["totals"][player],
        "margin": min(s for p, s in enumerate(result["totals"]) if p != player) - result["totals"][player],
        "calls": sum(c["status"] in ("success", "fail") for c in calls),
        "failed": sum(c["status"] == "fail" for c in calls),
    }


def run(pool, fixtures, policy):
    return list(pool.map(evaluate, ((part, policy) for part in fixtures), chunksize=5))


def compare(named, control):
    a = np.asarray([x["win"] for x in named])
    b = np.asarray([x["win"] for x in control])
    idx = np.random.default_rng(1624).integers(0, len(a), size=(3200, len(a)))
    ci = np.quantile((a - b)[idx].mean(axis=1), (.025, .975))
    return {
        "games": len(a), "wins": int(a.sum()), "win_rate": float(a.mean()),
        "delta": float((a-b).mean()), "lo": float(ci[0]), "hi": float(ci[1]),
        "score": float(np.mean([x["score"] for x in named])),
        "calls": int(sum(x["calls"] for x in named)),
        "failed": int(sum(x["failed"] for x in named)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("cambio_counterfactual_results"))
    parser.add_argument("--training", type=int, default=300)
    parser.add_argument("--select", type=int, default=120)
    parser.add_argument("--test", type=int, default=400)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    configurations = [
        {"threshold": 0.005, "endgame_only": False},
        {"threshold": 0.018, "endgame_only": False},
        {"threshold": 0.005, "endgame_only": True},
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        samples = []
        for index, entries in enumerate(pool.map(gather, fixture_set(args.training, 41832631), chunksize=4), 1):
            samples.extend(entries)
            if index % 50 == 0:
                print(f"Training games {index}/{args.training}: {len(samples)} counterfactuals", flush=True)
        x, y = zip(*samples)
        model = HistGradientBoostingRegressor(max_iter=110, max_leaf_nodes=9, learning_rate=.075,
                                              min_samples_leaf=28, l2_regularization=4, random_state=42)
        model.fit(x, y)
        joblib.dump(model, args.output / "model.joblib")
        tuning_seeds = list(fixture_set(args.select, 42832211))
        control = run(pool, tuning_seeds, TEACHER)
        ratings = []
        for configuration in configurations:
            scores = run(pool, tuning_seeds, CounterfactualPolicy(model, **configuration))
            ratings.append(compare(scores, control))
            print(configuration, ratings[-1], flush=True)
        best = max(range(len(ratings)), key=lambda i: (ratings[i]["wins"], -ratings[i]["score"]))
        metadata = {"settings": configurations[best], "selection": ratings, "candidates": configurations,
                    "training_examples": len(samples), "training_games": args.training}
        (args.output / "selection.json").write_text(json.dumps(metadata, indent=2))
        fixtures = list(fixture_set(args.test, 43814812))
        base = run(pool, fixtures, TEACHER)
        custom = run(pool, fixtures, CounterfactualPolicy(model, **configurations[best]))
    with (args.output / "heldout.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["policy", *base[0]])
        writer.writeheader()
        writer.writerows({"policy": label, **r} for label, data in (("evolved", base), ("counterfactual", custom)) for r in data)
    summary = {"evolved": compare(base, base), "counterfactual": compare(custom, base)}
    for env in ("physical", "forgetful"):
        summary[env] = compare([x for x in custom if x["table"] == env],
                               [x for x in base if x["table"] == env])
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
