"""Evolve Cambio policies using randomized four-player lobbies and matched holdouts."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from cambio_engine import play_game, rank, value
from cambio_policy import BASELINE, CAUTIOUS, Policy, unknown_mean


@dataclass(frozen=True)
class Strategy(Policy):
    """Interpretable changes to how a bot values actions."""

    unknown_call_cost: float = 0.0
    draw_cutoff: float = 4.5
    self_peek_value: float = 1.8
    rival_peek_value: float = 1.25
    penalty_buffer: float = 2.5
    caller_pressure: float = 0.0

    def call(self, view):
        if view.caller is not None or view.out[view.player]:
            return False
        if view.turn >= self.force_call_turn:
            return True
        if view.turn < self.call_min_turn:
            return False
        expected = unknown_mean(view.seen)
        own = self._score(view, view.player, expected)
        own += self.unknown_call_cost * view.hands[view.player].count(None)
        rival = min(self._score(view, p, expected) for p in range(4) if p != view.player)
        return own <= self.call_max and rival - own >= self.call_gap

    def draw(self, view):
        if view.top is None or value(view.top) > 6:
            return "deck"
        expected = unknown_mean(view.seen)
        worst = self._worst(view, view.player, expected)
        if worst is None:
            return "deck"
        gain = self._slot_value(worst[1], expected) - value(view.top)
        cutoff = self.draw_cutoff + (1.25 if worst[1] is None else 0)
        return "discard" if gain >= cutoff else "deck"

    def _discard_benefit(self, view, drawn, expected, worst):
        benefit = super()._discard_benefit(view, drawn, expected, worst)
        number = rank(drawn)
        if 7 <= number <= 9 and None in view.hands[view.player]:
            return benefit + self.self_peek_value - 1.8
        if number == 12 and self.power(view, drawn) is not None:
            return benefit + self.rival_peek_value - 1.25
        return benefit

    def power(self, view, card):
        if rank(card) not in (10, 11) or not self.caller_pressure or view.caller is None:
            return super().power(view, card)
        expected = unknown_mean(view.seen)
        worst = self._worst(view, view.player, expected)
        if worst is None:
            return None
        worst_points = self._slot_value(worst[1], expected)
        choices = []
        for p in self._opponents(view, expected):
            for slot, held in self._slots(view, p):
                target_value = self._swap_target_value(view, p, slot, held, expected)
                gain = worst_points - target_value
                if gain > 0:
                    weight = 1 + self.caller_pressure * (p == view.caller)
                    exposure = self._swap_target_exposure(view, p, slot)
                    choices.append((-gain * weight, exposure, p, slot))
        if not choices:
            return None
        _, _, target, slot = min(choices, key=lambda choice: choice[:2])
        return worst[0], target, slot

    def grab(self, view):
        if not self.caller_pressure and self.penalty_buffer == 2.5:
            return super().grab(view)
        if view.top is None or view.stack_owner is None:
            return None
        player, owner = view.player, view.stack_owner
        expected = unknown_mean(view.seen)
        worst = self._worst(view, owner, expected)
        if worst is None:
            return None
        transfer = self._slot_value(worst[1], expected)
        if owner != player and None in view.hands[owner]:
            transfer = max(transfer, min(20.0, expected + self.penalty_buffer))
        top_rank = rank(view.top)
        options = []
        for slot, held in self._slots(view, player):
            if held is None or rank(held) != top_rank:
                continue
            cost = transfer if player != owner and view.stack_count >= 2 else 0
            gain = value(held) - cost
            if gain > 0:
                options.append((gain, player, slot))
        if player == owner and transfer > 0:
            for target in self._opponents(view, expected):
                for slot, held in self._slots(view, target):
                    if held is None or rank(held) != top_rank:
                        continue
                    gain = transfer + .55 * (transfer - value(held))
                    if target == view.caller:
                        gain += 1 + self.caller_pressure * (transfer - value(held))
                    if gain > 0:
                        options.append((gain, target, slot))
        return max(options, key=lambda option: option[0])[1:] if options else None


SPACE = {
    "call_max": (4, 6, 8, 9, 11, 14),
    "call_gap": (-2, 0, 2, 4, 6, 8),
    "call_min_turn": (1, 3, 6, 9, 12, 16),
    "unknown_call_cost": (0.0, .75, 1.5, 3.0),
    "draw_cutoff": (0.5, 2.5, 4.5, 6.5, 9.0),
    "self_peek_value": (0.25, 1.8, 3.5, 6.0),
    "rival_peek_value": (0.25, 1.25, 3.0, 5.5),
    "penalty_buffer": (0.0, 2.5, 5.0, 8.0),
    "caller_pressure": (0.0, .5, 1.25, 2.5),
}
CALL_GENES = tuple(list(SPACE)[:4])
PLAY_GENES = tuple(k for k in SPACE if k not in CALL_GENES)
CONTROL = Strategy()
CONTROL_CAUTIOUS = Strategy(call_max=6, call_gap=4, call_min_turn=9, name="cautious")
CONTROL_EARLY = Strategy(call_max=15, call_gap=0, call_min_turn=3, name="early")


def random_strategy(rng, name):
    return Strategy(name=name, **{k: rng.choice(options) for k, options in SPACE.items()})


def offspring(rng, left, right, name):
    genome = {
        k: rng.choice(options) if rng.random() < .20 else getattr(rng.choice((left, right)), k)
        for k, options in SPACE.items()
    }
    return Strategy(name=name, **genome)


def record_game(task):
    seed, lobby = task
    game = play_game(lobby, seed)
    return game["winner"], game["totals"], len(game["rounds"])


def schedule(rng, pool, n_per_genotype):
    """Each shuffled block seats every genotype once in a randomly composed lobby."""
    for _ in range(n_per_genotype):
        block = pool.copy()
        rng.shuffle(block)
        for i in range(0, len(block), 4):
            yield rng.getrandbits(63), block[i:i+4]


def evolve(rng, workers, generations, exposure):
    pool = [CONTROL, CONTROL_CAUTIOUS, CONTROL_EARLY]
    pool.extend(random_strategy(rng, f"g0-{i}") for i in range(9))
    history = []
    for generation in range(generations):
        wins, totals = Counter(), defaultdict(list)
        tasks = list(schedule(rng, pool, exposure))
        for (_, lobby), (winner, scores, _) in zip(tasks, workers.map(record_game, tasks, chunksize=5)):
            wins[lobby[winner].name] += 1
            for player, score in zip(lobby, scores):
                totals[player.name].append(score)
        pool.sort(key=lambda p: (-wins[p.name], mean(totals[p.name])))
        for place, player in enumerate(pool, 1):
            history.append({
                "generation": generation, "rank": place, "games": exposure,
                "wins": wins[player.name], "win_rate": wins[player.name] / exposure,
                "mean_score": mean(totals[player.name]), **asdict(player),
            })
        print(f"Generation {generation+1}: {pool[0].name} {wins[pool[0].name]}/{exposure}; "
              f"{pool[1].name} {wins[pool[1].name]}/{exposure}; "
              f"{pool[2].name} {wins[pool[2].name]}/{exposure}", flush=True)
        if generation + 1 == generations:
            break
        elites = pool[:4]
        next_gen = elites + ([CONTROL] if CONTROL not in elites else [])
        next_gen += [offspring(rng, rng.choice(elites), rng.choice(elites), f"g{generation+1}-{i}")
                     for i in range(10 - len(next_gen))]
        next_gen += [random_strategy(rng, f"g{generation+1}-random-{i}") for i in range(2)]
        pool = next_gen
    return pool, history


def reset_genes(policy, fields, name):
    return replace(policy, name=name, **{k: getattr(CONTROL, k) for k in fields})


def evaluate(workers, pool, n, seed):
    rng = Random(seed)
    conditions = ["baseline table", "cautious table", "evolved rivals"]
    champion, runner = pool[:2]
    same_as_champion = all(getattr(runner, gene) == getattr(champion, gene) for gene in SPACE)
    opponents = [(BASELINE,) * 3, (CAUTIOUS,) * 3, tuple(pool[1:4])]
    variants = [
        ("baseline", CONTROL), ("cautious", CONTROL_CAUTIOUS),
        ("champion", champion), ("runner-up (same genes)" if same_as_champion else "runner-up", runner),
        ("champion with baseline calling", reset_genes(champion, CALL_GENES, "baseline-calling")),
        ("champion with baseline play", reset_genes(champion, PLAY_GENES, "baseline-play")),
    ]
    # Every comparison shares the game seed, opening deal and focal seat.
    fixtures = [(rng.getrandbits(63), rng.randrange(4)) for _ in range(n)]
    boot = np.random.default_rng(seed + 1).integers(0, n, size=(3000, n))
    summary, raw = [], []
    for table, rivals in zip(conditions, opponents):
        for name, player in variants:
            tasks = []
            for seed, focal in fixtures:
                players = list(rivals)
                players.insert(focal, player)
                tasks.append((seed, players))
            results = np.asarray([
                (int(winner == focal), scores[focal], rounds)
                for (_, focal), (winner, scores, rounds) in zip(
                    fixtures, workers.map(record_game, tasks, chunksize=6)
                )
            ])
            wins = results[:, 0]
            if name == "baseline":
                ref = wins
            delta_boot = (wins - ref)[boot].mean(axis=1)
            delta_ci = np.quantile(delta_boot, [.025, .975])
            summary.append({
                "table": table, "policy": name, "name": player.name, "n": len(wins),
                "wins": wins.sum(), "win_rate": wins.mean(), "delta": (wins-ref).mean(),
                "delta_lo": delta_ci[0], "delta_hi": delta_ci[1],
                "mean_score": results[:,1].mean(), "mean_rounds": results[:,2].mean(),
            })
            raw.extend({"table": table, "policy": name, "seed": seed, "seat": focal, "win": int(row[0]),
                        "score": int(row[1]), "rounds": int(row[2])}
                       for (seed, focal), row in zip(fixtures, results))
            print(f"{table}: {name} {wins.sum()}/{len(wins)}", flush=True)
    return summary, raw


def record_focal(task):
    seed, focal, lobby = task
    game = play_game(lobby, seed, trace=True)
    rounds = game["rounds"]
    calls = [
        call for rnd in rounds for call in rnd["calls"]
        if call["player"] == focal and call["status"] != "canceled"
    ]
    draws = Counter()
    actions = Counter()
    for rnd in rounds:
        for event in rnd["trace"]:
            if event.get("player") != focal:
                continue
            actions[event["event"]] += 1
            if event["event"] == "draw":
                draws[event["source"]] += 1
    return {
        "win": int(game["winner"] == focal),
        "score": game["totals"][focal],
        "rounds": len(rounds),
        "calls": len(calls),
        "failed_calls": sum(call["status"] == "fail" for call in calls),
        "fallback_calls": sum(call["turn"] >= lobby[focal].force_call_turn for call in calls),
        "discretionary_calls_with_unknowns": sum(
            None in call["hands"][focal] and call["turn"] < lobby[focal].force_call_turn for call in calls
        ),
        "draws": draws.total(), "discard_draws": draws["discard"],
        "own_peeks": actions["own_peek"], "opponent_peeks": actions["opponent_peek"],
    }


def summarize_across_tables(games, seed):
    """Aggregate across table types while clustering all three games by opening seed."""
    wins = defaultdict(Counter)
    appearances = Counter((row["seed"], row["seat"]) for row in games if row["policy"] == "baseline")
    for row in games:
        wins[row["policy"]][row["seed"], row["seat"]] += int(row["win"])
    fixtures = list(appearances)
    arrays = {
        policy: np.array([outcomes[fixture] / appearances[fixture] for fixture in fixtures])
        for policy, outcomes in wins.items()
    }
    n = len(fixtures)
    boot = np.random.default_rng(seed).integers(0, n, size=(6000, n))
    summary = []
    for name, win in arrays.items():
        vs_base = win - arrays["baseline"]
        vs_champ = win - arrays["champion"]
        base_lo, base_hi = np.quantile(vs_base[boot].mean(axis=1), [.025, .975])
        champ_lo, champ_hi = np.quantile(vs_champ[boot].mean(axis=1), [.025, .975])
        summary.append({
            "policy": name, "n_seeds": n, "games": appearances.total(), "win_rate": win.mean(),
            "delta_base": vs_base.mean(), "delta_base_lo": base_lo, "delta_base_hi": base_hi,
            "delta_champion": vs_champ.mean(), "delta_champion_lo": champ_lo, "delta_champion_hi": champ_hi,
        })
    return summary


def ablate(workers, finalists, n_games, seed, calls_only=False):
    """Reset single decisions to baseline to test which parts of the champion matter."""
    rng = Random(seed)
    champion = finalists[0]
    rivals = [BASELINE, CAUTIOUS, finalists[2]]
    fixtures = []
    for _ in range(n_games):
        order = rivals.copy()
        rng.shuffle(order)
        fixtures.append((rng.getrandbits(63), rng.randrange(4), order))
    variants = [
        ("champion", champion),
        ("baseline", CONTROL),
        ("baseline pickup cutoff", reset_genes(champion, ("draw_cutoff",), "pickup")),
        ("baseline own-peek value", reset_genes(champion, ("self_peek_value",), "own-peek")),
        ("baseline rival-peek value", reset_genes(champion, ("rival_peek_value",), "rival-peek")),
        ("baseline late-grab cost", reset_genes(champion, ("penalty_buffer",), "late-grab")),
        ("baseline call thresholds", reset_genes(champion, CALL_GENES, "call")),
    ]
    if calls_only:
        variants = [
            ("champion", champion),
            ("baseline score cap alone", reset_genes(champion, ("call_max",), "score-cap")),
            ("baseline lead alone", reset_genes(champion, ("call_gap",), "lead")),
            ("baseline minimum turn alone", reset_genes(champion, ("call_min_turn",), "min-turn")),
            ("baseline unknown surcharge alone", reset_genes(champion, ("unknown_call_cost",), "unknown")),
        ]
    summary, raw = [], []
    boot = np.random.default_rng(seed).integers(0, n_games, size=(4000, n_games))
    for name, policy in variants:
        tasks = []
        for deal, focal, other in fixtures:
            lobby = other.copy()
            lobby.insert(focal, policy)
            tasks.append((deal, focal, lobby))
        games = [
            {"policy": name, "seed": deal, "seat": focal, **row}
            for (deal, focal, _), row in zip(tasks, workers.map(record_focal, tasks, chunksize=6))
        ]
        wins = np.asarray([row["win"] for row in games])
        if name == "champion":
            reference = wins
        delta = wins - reference
        lo, hi = np.quantile(delta[boot].mean(axis=1), [.025, .975])
        calls = sum(row["calls"] for row in games)
        summary.append({
            "policy": name, "games": n_games, "wins": wins.sum(), "win_rate": wins.mean(),
            "delta": delta.mean(), "delta_lo": lo, "delta_hi": hi,
            "mean_score": mean(g["score"] for g in games), "calls": calls,
            "failed_calls": sum(g["failed_calls"] for g in games),
            "fallback_calls": sum(g["fallback_calls"] for g in games),
            "discretionary_calls_with_unknowns": sum(g["discretionary_calls_with_unknowns"] for g in games),
            "draws": sum(g["draws"] for g in games),
            "discard_draws": sum(g["discard_draws"] for g in games),
            "own_peeks": sum(g["own_peeks"] for g in games),
            "opponent_peeks": sum(g["opponent_peeks"] for g in games),
        })
        raw.extend(games)
        print(f"Swap one decision: {name} {wins.sum()}/{n_games}", flush=True)
    return summary, raw


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", type=int, default=7)
    parser.add_argument("--exposure", type=int, default=120)
    parser.add_argument("--validation", type=int, default=360)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=921631)
    parser.add_argument("--output", type=Path, default=Path("cambio_evolution"))
    parser.add_argument("--ablate", type=int, metavar="N", help="Run N games per decision swap")
    parser.add_argument("--calls-only", action="store_true", help="Dissect the four call parameters with --ablate")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        if args.ablate:
            finalists = [Strategy(**row) for row in json.loads((args.output / "finalists.json").read_text())]
            summary, raw = ablate(workers, finalists, args.ablate, args.seed ^ 0x72834B, args.calls_only)
            title = "calling_ablation" if args.calls_only else "ablation"
            write_csv(args.output / f"{title}_summary.csv", summary)
            write_csv(args.output / f"{title}_games.csv", raw)
            return
        pool, history = evolve(Random(args.seed), workers, args.generations, args.exposure)
        write_csv(args.output / "generations.csv", history)
        (args.output / "finalists.json").write_text(
            json.dumps([asdict(p) for p in pool[:4]], indent=2) + "\n", encoding="utf-8")
        summary, raw = evaluate(workers, pool, args.validation, args.seed ^ 0x80742)
        write_csv(args.output / "holdout_summary.csv", summary)
        write_csv(args.output / "holdout_games.csv", raw)
        write_csv(args.output / "holdout_across_tables.csv", summarize_across_tables(raw, args.seed))


if __name__ == "__main__":
    main()
