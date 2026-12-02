"""Compare training against fixed call hybrids with training against fixed rules."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path
from random import Random

import numpy as np

from cambio_arena import STYLES
from cambio_az_episode import eval_episode
from cambio_az_network import PolicyValue
from cambio_az_search import CALL, DirectPlayer
from cambio_neural_league import load_league_policy
from run_cambio_az import TABLES_TO_PLAY, collect_round, make_fixtures, write


ARMS = ("rules-trained", "hybrid-trained")
LEARNER_SEATS = tuple(combinations(range(4), 2))


def setup(checkpoint, champion, weights, paths):
    global models, players, arenas
    models = {name: PolicyValue.load(path) for name, path in paths.items()}
    start = PolicyValue.load(checkpoint)
    teacher = STYLES["evolved"]
    hybrid = DirectPlayer(start, heads=(CALL,))
    league = load_league_policy(champion, weights)
    scoreboard = STYLES["scoreboard"]
    players = {"rules": teacher, "hybrid": hybrid, "start": DirectPlayer(start),
               **{name: DirectPlayer(model) for name, model in models.items()}}
    arenas = {"standard": (league, teacher, scoreboard), "hybrid": (league, hybrid, scoreboard)}


def collect(task):
    arm, seed, table, budget, seats = task
    opponent = players["hybrid" if arm == "hybrid-trained" else "rules"]
    examples, stats = collect_round(seed, table, budget, models[arm],
                                    search_seats=seats, opponent=opponent)
    return arm, examples, {**stats, "learner_seats": " ".join(map(str, seats))}


def evaluate(task):
    arena, mode, (index, seed, table, seat) = task
    rivals = arenas[arena]
    offset = index % len(rivals)
    rivals = rivals[offset:] + rivals[:offset]
    return {"arena": arena, "policy": mode, "fixture": index,
            **eval_episode(seed, table, seat, players[mode], opponents=rivals)}


def paired_summary(rows, seed):
    rng = np.random.default_rng(seed)
    summary = []
    for arena in ("standard", "hybrid"):
        for table in ("all", *TABLES_TO_PLAY):
            group = {}
            for row in rows:
                if row["arena"] == arena and table in ("all", row["table"]):
                    group.setdefault(row["policy"], {})[row["fixture"]] = row
            for mode, baseline in (("hybrid", "rules"), ("start", "rules"),
                                   ("rules-trained", "start"), ("hybrid-trained", "start"),
                                   ("hybrid-trained", "rules-trained"), ("hybrid-trained", "hybrid")):
                fixtures = sorted(group[mode])
                current = [group[mode][i] for i in fixtures]
                reference = [group[baseline][i] for i in fixtures]
                diff = np.array([a["win"] - b["win"] for a, b in zip(current, reference)])
                sample = rng.integers(0, len(diff), size=(4000, len(diff)), dtype=np.int32)
                lo, hi = np.quantile(diff[sample].mean(axis=1), (.025, .975))
                summary.append({
                    "arena": arena, "table": table, "policy": mode, "baseline": baseline,
                    "games": len(diff), "wins": sum(r["win"] for r in current),
                    "baseline_wins": sum(r["win"] for r in reference),
                    "delta": diff.mean(), "lo": lo, "hi": hi,
                })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--champion", type=Path, default=Path("cambio_az_results/reference_champion.json"))
    parser.add_argument("--base-weights", type=Path, default=Path("cambio_neural_results/models.npz"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=192)
    parser.add_argument("--simulations", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--games", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=66179421)
    args = parser.parse_args()
    if (min(args.iterations, args.epochs, args.workers) < 1 or args.rounds < 12
            or args.rounds % 12 or args.games < 8 or args.games % 8 or args.simulations < 2):
        parser.error("Use positive counts, rounds in multiples of 12, games in multiples of 8, and at least two simulations")

    args.output.mkdir(parents=True, exist_ok=False)
    paths = dict.fromkeys(ARMS, args.checkpoint)
    models = {arm: PolicyValue.load(args.checkpoint) for arm in ARMS}
    replay = {arm: [] for arm in ARMS}
    progress = []
    rng = Random(args.seed)
    for step in range(1, args.iterations + 1):
        fixtures = [(rng.getrandbits(63), TABLES_TO_PLAY[i % 2], args.simulations,
                     LEARNER_SEATS[(i // 2) % len(LEARNER_SEATS)]) for i in range(args.rounds)]
        tasks = [(arm, *fixture) for fixture in fixtures for arm in ARMS]
        collected = {arm: [] for arm in ARMS}
        round_stats = {arm: [] for arm in ARMS}
        with ProcessPoolExecutor(max_workers=args.workers, initializer=setup,
                                 initargs=(args.checkpoint, args.champion, args.base_weights, paths)) as pool:
            for arm, examples, stats in pool.map(collect, tasks, chunksize=2):
                collected[arm].extend(examples)
                round_stats[arm].append(stats)
        for arm in ARMS:
            examples = collected[arm]
            x, heads, pi, outcome = map(np.asarray, zip(*examples))
            np.savez_compressed(args.output / f"{arm}_{step}.npz", x=x, heads=heads, pi=pi, outcomes=outcome)
            write(args.output / f"{arm}_rounds_{step}.csv", round_stats[arm])
            replay[arm].extend(examples)
            fit = models[arm].fit(*map(np.asarray, zip(*replay[arm])), epochs=args.epochs,
                                  seed=args.seed + step, learning_rate=.035)
            paths[arm] = args.output / f"{arm}_{step}.json"
            models[arm].save(paths[arm])
            progress.append({"iteration": step, "arm": arm, "rounds": args.rounds,
                             "decisions": len(examples), "simulations": len(examples) * args.simulations,
                             "fit": fit})
        (args.output / "manifest.json").write_text(
            json.dumps({"config": vars(args), "training": progress}, default=str, indent=2) + "\n",
            encoding="utf-8")
        print(f"Iteration {step}/{args.iterations}: " + ", ".join(
            f"{arm} {len(collected[arm])} decisions" for arm in ARMS), flush=True)

    fixtures = make_fixtures(args.seed ^ 0x4FFACA01, args.games)
    modes = ("rules", "hybrid", "start", *ARMS)
    games = [(arena, mode, fixture) for fixture in fixtures
             for arena in ("standard", "hybrid") for mode in modes]
    print(f"Evaluating {len(games)} fresh games across two lineups.", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup,
                             initargs=(args.checkpoint, args.champion, args.base_weights, paths)) as pool:
        records = list(pool.map(evaluate, games, chunksize=12))
    write(args.output / "games.csv", records)
    summary = paired_summary(records, args.seed + 1)
    write(args.output / "summary.csv", summary)
    for row in summary:
        if row["table"] == "all":
            print(f"{row['arena']}: {row['policy']} {row['wins']} vs {row['baseline']} "
                  f"{row['baseline_wins']} in {row['games']} games", flush=True)


if __name__ == "__main__":
    main()
