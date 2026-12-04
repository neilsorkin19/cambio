"""Evaluate a trained Cambio checkpoint against a balanced CUDA league."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from math import comb, sqrt
import os
from pathlib import Path
from random import Random
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from run_cambio_cuda_selfplay import ALL_HEADS, CALL_ONLY, ROOT, PolicyValue, save_json, save_weights

NAMES = (
    "Starting hybrid", "Pre-run champion", "Trained champion", "Previous champion",
    "Tight caller", "Late red King", "Standard rules", "Greedy card values",
    "Random binary decisions", "Call immediately", "Wait to call", "Protect match lead",
)
CANDIDATE = 2
MEMORY = ("light forgetting", "higher forgetting")
BINARY = "cambio_cuda_league.exe" if os.name == "nt" else "cambio_cuda_league"
_TIMED_AGENTS = None
_TIMED_OPPONENTS = None


def wilson(wins, games):
    p = wins / games
    z = 1.96
    denominator = 1 + z * z / games
    middle = (p + z * z / (2 * games)) / denominator
    half = z * sqrt(p * (1 - p) / games + z * z / (4 * games * games)) / denominator
    return [middle - half, middle + half]


def rate(wins, games):
    return {"wins": wins, "games": games, "rate": wins / games, "interval_95": wilson(wins, games)}


def summarize(path, pair_games, mixed_games, names=NAMES):
    pairs = defaultdict(dict)
    standings = [[0, 0] for _ in names]
    mixed_count = 0
    mixed_rows = 0
    mixed_matchups = defaultdict(lambda: [0, 0, 0])
    with path.open(newline="", encoding="utf-8") as source:
        for raw in csv.DictReader(source):
            mode = raw.pop("mode")
            row = {key: int(value) for key, value in raw.items()}
            seats = [row[key] for key in "abcd"]
            wins = [row["win_" + key] for key in "abcd"]
            games = row["games"]
            if row["invalid"] or sum(wins) != games or row["memory"] not in (0, 1):
                raise RuntimeError("Invalid or missing CUDA league results")
            if mode == "pair":
                if seats[0] != CANDIDATE or row["memory"] in pairs[seats[1]] or games * 2 != pair_games:
                    raise RuntimeError("Invalid CUDA pair fixture")
                pairs[seats[1]][row["memory"]] = (wins[0], games)
            elif mode == "mixed":
                if len(set(seats)) != 4 or games * 2 != mixed_games:
                    raise RuntimeError("Invalid CUDA mixed table")
                mixed_count += games
                mixed_rows += 1
                for agent, count in zip(seats, wins):
                    standings[agent][0] += count
                    standings[agent][1] += games
                if CANDIDATE in seats:
                    trained_wins = wins[seats.index(CANDIDATE)]
                    for agent, count in zip(seats, wins):
                        if agent == CANDIDATE:
                            continue
                        matchup = mixed_matchups[agent]
                        matchup[0] += trained_wins
                        matchup[1] += count
                        matchup[2] += games
            else:
                raise RuntimeError(f"Unknown league mode {mode}")
    if len(pairs) != len(names) or mixed_rows != comb(len(names), 4) * 12:
        raise RuntimeError("CUDA league output was incomplete")

    head_to_head = []
    for i, name in enumerate(names):
        wins = sum(count for count, _ in pairs[i].values())
        if len(pairs[i]) != 2:
            raise RuntimeError("Missing memory setting")
        head_to_head.append({
            "opponent": "Self mirror" if i == CANDIDATE else name,
            **rate(wins, pair_games),
            "by_memory": {label: rate(*pairs[i][m]) for m, label in enumerate(MEMORY)},
        })
    ranking = sorted(({"agent": name, **rate(*totals)} for name, totals in zip(names, standings)),
                     key=lambda row: row["rate"], reverse=True)
    return {"head_to_head": head_to_head, "standings": ranking, "mixed_games": mixed_count,
            "shared_tables": [{"opponent": names[i], "champion_wins": w, "opponent_wins": l,
                               "games": n} for i, (w, l, n) in sorted(mixed_matchups.items())]}


def setup_timed_workers(checkpoint_paths, heads):
    from cambio_arena import STYLES
    from cambio_az_network import PolicyValue as TimedPolicyValue
    from cambio_az_search import DirectPlayer

    global _TIMED_AGENTS, _TIMED_OPPONENTS
    _TIMED_AGENTS = tuple(DirectPlayer(TimedPolicyValue.load(path),
                                     heads=tuple(i for i in range(3) if mask & (1 << i)))
                          for path, mask in zip(checkpoint_paths, heads))
    _TIMED_OPPONENTS = tuple(STYLES[name] for name in ("pass_only", "repeat_evolved", "scoreboard"))


def timed_fixture(task):
    from cambio_az_episode import eval_episode

    index, seed = task
    table = "forgetful" if index & 4 else "physical"
    shift = (index // 8) % 3
    opponents = _TIMED_OPPONENTS[shift:] + _TIMED_OPPONENTS[:shift]
    wins = [eval_episode(seed, table, index & 3, agent, opponents=opponents)["win"]
            for agent in _TIMED_AGENTS]
    labels = ("starting_hybrid", "before", "trained", "guarded")
    return dict(fixture=index, seed=seed, table=table, seat=index & 3, **dict(zip(labels, wins)))


def timed_crosscheck(output, games, workers, seed, checkpoint_paths, heads):
    rng = Random(seed ^ 0x710ed3)
    fixtures = [(i, rng.getrandbits(63)) for i in range(games)]
    print(f"Original timed engine: {games} paired deals, {len(heads)} focal agents", flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=setup_timed_workers,
                             initargs=(checkpoint_paths, heads)) as executor:
        rows = list(executor.map(timed_fixture, fixtures, chunksize=8))
    with (output / "timed_matches.csv").open("w", newline="", encoding="utf-8") as dest:
        writer = csv.DictWriter(dest, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    estimates = {name: {} for name in ("trained", "guarded") if name in rows[0]}
    for candidate, results in estimates.items():
        for reference in ("starting_hybrid", "before"):
            deltas = [row[candidate] - row[reference] for row in rows]
            mean = sum(deltas) / games
            half = 1.96 * sqrt(sum((d - mean) ** 2 for d in deltas) / (games * (games - 1)))
            results[reference] = {"reference_wins": sum(row[reference] for row in rows),
                                  "candidate_wins": sum(row[candidate] for row in rows),
                                  "delta": mean, "interval_95": [mean - half, mean + half], "games": games}
    return estimates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Training run containing manifest.json.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--before", required=True, help="Checkpoint to compare from before the continuation.")
    parser.add_argument("--candidate", help="Defaults to the champion named in the manifest.")
    parser.add_argument("--alternate-run", type=Path,
                        help="Seat a promoted champion from another run in place of the previous champion.")
    parser.add_argument("--executable", type=Path, default=ROOT / BINARY)
    parser.add_argument("--pair-games", type=int, default=12288)
    parser.add_argument("--mixed-games", type=int, default=32, help="Games per ordering of each four-agent table.")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--timed-games", type=int, default=0,
                        help="Also test this many paired deals in the original Python engine.")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args()
    total = args.pair_games * len(NAMES) + args.mixed_games * comb(len(NAMES), 4) * 6
    if (args.pair_games < 48 or args.pair_games % 48 or args.mixed_games < 8 or args.mixed_games % 8
            or not 0 <= args.seed <= (1 << 32) - total):
        parser.error("Use positive game counts that are multiples of 48 and 8, and a valid seed range.")
    if not args.executable.is_file():
        parser.error(f"Build the CUDA league executable first: {args.executable}")
    if args.timed_games < 0 or args.timed_games % 24 or args.workers < 1:
        parser.error("Use a nonnegative multiple of 24 for timed games and a positive worker count.")
    manifest = json.loads((args.run / "manifest.json").read_text(encoding="utf-8"))
    start = "model_0000.json"
    candidate = args.candidate or manifest["champion"]
    previous = next((row["checkpoint"] for row in reversed(manifest["epochs"])
                     if row["promoted"] and row["checkpoint"] not in (args.before, candidate)), start)
    config = manifest["config"]
    learned = {"all": ALL_HEADS, "call": CALL_ONLY}
    checkpoints = [start, args.before, candidate, previous]
    entries = [(PolicyValue.load(args.run / name), learned[
        config.get("bootstrap_heads", "call") if name == start else config["train_heads"]])
        for name in checkpoints]
    names = list(NAMES)
    timed_paths = [args.run / name for name in checkpoints[:3]]
    if args.alternate_run:
        alternate = json.loads((args.alternate_run / "manifest.json").read_text(encoding="utf-8"))
        if alternate["champion"] != start:
            weights = PolicyValue.load(args.alternate_run / alternate["champion"])
            entries[3] = (weights, learned[alternate["config"]["train_heads"]])
            checkpoints[3] = alternate["champion"]
            names[3] = "Guarded league champion"
            timed_paths.append(args.alternate_run / alternate["champion"])

    begun = perf_counter()
    if args.timed_games and any(network.w1[48:].any() for network, _ in entries[:len(timed_paths)]):
        parser.error("The original timed Python engine does not encode the new CUDA history inputs.")
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=args.output) as temp:
        weights = Path(temp) / "weights.bin"
        save_weights(weights, entries)
        full = args.output / "matches.csv"
        subprocess.run([str(args.executable.resolve()), str(args.pair_games), str(args.mixed_games),
                        str(args.seed), str(weights), str(full)], check=True)
    stats = summarize(full, args.pair_games, args.mixed_games, names)
    summary = {"checkpoint": candidate, "checkpoints": dict(zip(names[:4], checkpoints)),
               "seed": args.seed, "pair_games_per_opponent": args.pair_games, "seconds": perf_counter() - begun,
               **stats}
    save_json(args.output / "summary.json", summary)
    for result in stats["head_to_head"]:
        print(f"{result['opponent']:<25} {result['wins']:>6}/{result['games']:<6} {result['rate']:6.2%}")
    print()
    for result in stats["standings"]:
        print(f"{result['agent']:<25} {result['wins']:>6}/{result['games']:<6} {result['rate']:6.2%}")
    if args.timed_games:
        summary["timed_crosscheck"] = timed_crosscheck(
            args.output, args.timed_games, args.workers, args.seed,
            timed_paths, [mask for _, mask in entries[:len(timed_paths)]])
        save_json(args.output / "summary.json", summary)
        print(json.dumps(summary["timed_crosscheck"], indent=2))


if __name__ == "__main__":
    main()
