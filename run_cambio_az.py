"""Train successive Cambio search/self-play checkpoints with paired evaluations."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from random import Random
from shutil import copyfile

import numpy as np

from cambio_arena import STYLES
from cambio_az_episode import eval_episode, train_episode
from cambio_az_network import PolicyValue
from cambio_az_search import CALL, DRAW, PLAY, DirectPlayer, SearchPlayer
from cambio_engine import play_game
from cambio_neural import TABLES, round_factory
from cambio_neural_league import load_league_policy
from run_cambio_neural import write


TABLES_TO_PLAY = ("physical", "forgetful")
SINGLE_HEADS = {"draw-only": DRAW, "play-only": PLAY, "call-only": CALL}
_MODEL = None
_OPPONENTS = None


def setup_worker(checkpoint, champion, base_weights):
    global _MODEL, _OPPONENTS
    _MODEL = PolicyValue.load(checkpoint) if checkpoint is not None else None
    league = load_league_policy(champion, base_weights) if champion is not None else STYLES["evolved"]
    _OPPONENTS = (league, STYLES["evolved"], STYLES["scoreboard"])


def collect(task):
    seed, table, budget = task
    return collect_round(seed, table, budget, _MODEL)


def collect_round(seed, table, budget, model, search_seats=None, opponent=None):
    context_seed = seed ^ 0x51C0
    context = play_game([STYLES["evolved"]] * 4, context_seed,
                        round_factory=round_factory(context_seed, TABLES[table]))
    round_index = Random(context_seed).randrange(len(context["rounds"]))
    totals = [0] * 4
    for prior in context["rounds"][:round_index]:
        totals = [a + b for a, b in zip(totals, prior["scores"])]
    examples, result = train_episode(seed, table, model, simulations=budget, cumulative=totals,
                                     search_seats=search_seats, opponent=opponent)
    return examples, {
        "seed": seed, "table": table, "turns": result["turns"],
        "decisions": len(examples), "simulations": budget * len(examples),
        "round_index": round_index, "lowest_score": min(result["scores"]),
    }


def evaluate(task):
    index, seed, table, seat, mode, budget = task
    opponents = _OPPONENTS[index % 3:] + _OPPONENTS[:index % 3]
    if mode == "teacher":
        candidate = STYLES["evolved"]
    elif mode == "policy" or mode in SINGLE_HEADS:
        heads = (DRAW, PLAY, CALL) if mode == "policy" else (SINGLE_HEADS[mode],)
        candidate = DirectPlayer(_MODEL, heads=heads)
    else:
        search_model = None if mode == "teacher-search" else _MODEL
        candidate = SearchPlayer(search_model, Random(seed ^ (seat << 4) ^ 0x5EA2C), budget)
    return {"fixture": index, "mode": mode,
            **eval_episode(seed, table, seat, candidate, opponents=opponents)}


def evaluate_stage(pool, fixtures, search_games, budget, baseline=False, diagnose=False):
    tasks = []
    for fixture in fixtures:
        modes = ["policy"]
        if baseline:
            modes += ["teacher"]
        if diagnose:
            modes.extend(SINGLE_HEADS)
        if fixture[0] < search_games:
            modes += ["search"]
            if baseline:
                modes += ["teacher-search"]
        tasks.extend((*fixture, mode, budget) for mode in modes)
    return list(pool.map(evaluate, tasks, chunksize=2))


def make_fixtures(seed, games):
    rng = Random(seed)
    return [(i, rng.getrandbits(63), TABLES_TO_PLAY[i % 2], (i // 2) % 4)
            for i in range(games)]


def load_games(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("fixture", "seed", "seat", "win", "score", "rounds", "calls", "fails"):
            row[key] = int(row[key])
    return rows


def read_examples(path):
    with np.load(path, allow_pickle=False) as data:
        return list(zip(data["x"], data["heads"], data["pi"], data["outcomes"]))


def save_manifest(output, manifest):
    path = output / "manifest.json"
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(manifest, default=str, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def publish_curve(output, finished):
    curve = []
    for iteration in range(1, finished + 1):
        path = output / f"evaluation_summary_{iteration}.csv"
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            curve.extend({"iteration": iteration, **row} for row in csv.DictReader(handle)
                         if row["mode"] in ("policy", "search"))
    write(output / "learning_curve.csv", curve)


def fresh_test(args, checkpoints):
    final_seed = args.final_seed if args.final_seed is not None else args.seed ^ 0xB17BA55
    fixtures = make_fixtures(final_seed, args.final_games)
    rows = []
    reference = []
    for iteration in checkpoints:
        checkpoint = args.output / f"model_{iteration}.json"
        with ProcessPoolExecutor(max_workers=args.workers, initializer=setup_worker,
                                 initargs=(checkpoint, args.champion, args.base_weights)) as pool:
            records = evaluate_stage(pool, fixtures, args.final_search_games,
                                     args.eval_simulations, baseline=not reference)
            if iteration == args.iterations:
                tasks = [(*fixture, "call-only", args.eval_simulations) for fixture in fixtures]
                records.extend(pool.map(evaluate, tasks, chunksize=8))
        if not reference:
            reference = [record for record in records if record["mode"] == "teacher"]
        else:
            records.extend(reference)
        write(args.output / f"fresh_games_{iteration}.csv", records)
        rows.extend({"iteration": iteration, **row}
                    for row in summarize(records, args.seed + 1000 + iteration))
    write(args.output / "fresh_summary.csv", rows)


def summarize(rows, seed):
    rng = np.random.default_rng(seed)
    summary = []
    for condition in ("all", *TABLES_TO_PLAY):
        selected = [row for row in rows if condition == "all" or row["table"] == condition]
        refs = {row["fixture"]: row for row in selected if row["mode"] == "teacher"}
        for mode in dict.fromkeys(row["mode"] for row in selected):
            games = [row for row in selected if row["mode"] == mode]
            wins = np.array([row["win"] for row in games])
            ref = np.array([refs[row["fixture"]]["win"] for row in games])
            diffs = wins - ref
            bootstrap = rng.integers(0, len(games), (4000, len(games)))
            lo, hi = np.quantile(diffs[bootstrap].mean(axis=1), [.025, .975])
            summary.append({
                "table": condition, "mode": mode, "games": len(games),
                "wins": int(wins.sum()), "teacher_wins_on_same_fixtures": int(ref.sum()),
                "win_rate": float(wins.mean()), "delta": float(diffs.mean()), "lo": float(lo),
                "hi": float(hi), "score": float(np.mean([row["score"] for row in games])),
                "calls": sum(row["calls"] for row in games), "failed_calls": sum(row["fails"] for row in games),
            })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--champion", type=Path)
    parser.add_argument("--base-weights", type=Path, default=Path("cambio_neural_results/models.npz"))
    parser.add_argument("--seed", type=int, default=731108)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--rounds", nargs=2, type=int, default=(48, 96))
    parser.add_argument("--simulations", nargs=2, type=int, default=(6, 8))
    parser.add_argument("--eval-games", type=int, default=512)
    parser.add_argument("--search-games", type=int, default=48)
    parser.add_argument("--eval-simulations", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--bootstrap", type=Path, help="Copy completed iterations from another run.")
    parser.add_argument("--resume", action="store_true", help="Resume this output directory.")
    parser.add_argument("--final-games", type=int, default=0)
    parser.add_argument("--final-search-games", type=int, default=96)
    parser.add_argument("--final-reference", type=int, default=2)
    parser.add_argument("--final-seed", type=int)
    args = parser.parse_args()
    if (args.eval_games % 8 or args.search_games % 8
            or not 8 <= args.search_games <= args.eval_games):
        parser.error("Require positive multiples of eight, with search games no larger than eval games")
    if min(args.rounds) < 1 or min(*args.simulations, args.eval_simulations) < 2:
        parser.error("Require at least one training round and two simulations")
    if min(args.iterations, args.epochs, args.workers, args.eval_every, args.final_reference) < 1:
        parser.error("Require positive iterations, epochs, workers and evaluation intervals")
    if args.final_games and (args.final_games % 8 or args.final_search_games % 8
                             or not 8 <= args.final_search_games <= args.final_games):
        parser.error("Final evaluations also require positive multiples of eight")

    fixtures = make_fixtures(args.seed ^ 0xFEFE51, args.eval_games)
    training_rng = Random(args.seed ^ 0xE53E11)
    checkpoint = None
    model = PolicyValue(args.seed)
    replay = []
    baseline_rows = []
    manifest = {"config": vars(args), "iterations": []}
    if args.bootstrap or args.resume:
        if args.bootstrap and args.resume:
            parser.error("Use either --bootstrap or --resume")
        source = args.output if args.resume else args.bootstrap
        existing = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        for field in ("seed", "rounds", "simulations", "eval_games", "search_games",
                      "eval_simulations", "epochs"):
            new, old = vars(args)[field], existing["config"][field]
            if new != old and not (isinstance(new, tuple) and list(new) == old):
                parser.error(f"The existing run uses a different {field}")
        manifest["iterations"] = existing["iterations"]
        finished = len(manifest["iterations"])
        if not 0 < finished <= args.iterations:
            parser.error("The existing run has no completed iterations or exceeds the target")
        if args.resume:
            manifest["bootstrap"] = existing.get("bootstrap")
        else:
            manifest["bootstrap"] = str(source)
            args.output.mkdir(parents=True, exist_ok=False)
            for iteration in range(1, finished + 1):
                for prefix, suffix in (("model", "json"), ("selfplay", "npz"),
                                       ("training_rounds", "csv"), ("evaluation_games", "csv"),
                                       ("evaluation_summary", "csv")):
                    name = f"{prefix}_{iteration}.{suffix}"
                    if prefix.startswith("evaluation") and not existing["iterations"][iteration - 1]["eval_fixtures"]:
                        continue
                    copyfile(source / name, args.output / name)
        for item in manifest["iterations"]:
            iteration = item["iteration"]
            replay.extend(read_examples(args.output / f"selfplay_{iteration}.npz"))
            for _ in range(item["self_play_rounds"]):
                training_rng.getrandbits(63)
        checkpoint = args.output / f"model_{finished}.json"
        model = PolicyValue.load(checkpoint)
        baseline_rows = [row for row in load_games(args.output / "evaluation_games_1.csv")
                         if row["mode"].startswith("teacher")]
        publish_curve(args.output, finished)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    save_manifest(args.output, manifest)

    for iteration in range(len(manifest["iterations"]) + 1, args.iterations + 1):
        rounds = args.rounds[min(iteration - 1, len(args.rounds) - 1)]
        budget = args.simulations[min(iteration - 1, len(args.simulations) - 1)]
        tasks = [(training_rng.getrandbits(63), TABLES_TO_PLAY[i % 2], budget)
                 for i in range(rounds)]
        with ProcessPoolExecutor(max_workers=args.workers, initializer=setup_worker,
                                 initargs=(checkpoint, args.champion, args.base_weights)) as pool:
            collected = list(pool.map(collect, tasks, chunksize=1))
        new_examples = [example for examples, _ in collected for example in examples]
        stats = [row for _, row in collected]
        write(args.output / f"training_rounds_{iteration}.csv", stats)
        x, heads, pi, outcomes = map(np.asarray, zip(*new_examples))
        np.savez_compressed(args.output / f"selfplay_{iteration}.npz",
                            x=x, heads=heads, pi=pi, outcomes=outcomes)
        replay.extend(new_examples)
        x, heads, pi, outcomes = map(np.asarray, zip(*replay))
        fit = model.fit(x, heads, pi, outcomes, epochs=args.epochs,
                        seed=args.seed + iteration, learning_rate=.035)
        checkpoint = args.output / f"model_{iteration}.json"
        model.save(checkpoint)
        rollouts = sum(row["simulations"] for row in stats)
        print(f"Iteration {iteration}: {rounds} rounds, {len(new_examples)} new decisions, "
              f"{rollouts} simulated continuations. Evaluating.", flush=True)
        games, summary = [], []
        if iteration in (1, args.iterations) or iteration % args.eval_every == 0:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=setup_worker,
                                     initargs=(checkpoint, args.champion, args.base_weights)) as pool:
                games = evaluate_stage(pool, fixtures, args.search_games,
                                       args.eval_simulations, baseline=iteration == 1,
                                       diagnose=iteration == args.iterations)
            if iteration == 1:
                baseline_rows = [row for row in games if row["mode"].startswith("teacher")]
            else:
                games.extend(baseline_rows)
            summary = summarize(games, args.seed + iteration)
            write(args.output / f"evaluation_games_{iteration}.csv", games)
            write(args.output / f"evaluation_summary_{iteration}.csv", summary)
        counts = Counter(row["mode"] for row in games)
        manifest["iterations"].append({
            "iteration": iteration, "self_play_rounds": rounds, "root_budget": budget,
            "decisions": len(new_examples), "simulated_continuations": rollouts,
            "fit": fit, "eval_fixtures": dict(counts),
        })
        save_manifest(args.output, manifest)
        publish_curve(args.output, iteration)
        for row in summary:
            if row["table"] == "all":
                print(f"  {row['mode']}: {row['wins']}/{row['games']} wins, "
                      f"teacher {row['teacher_wins_on_same_fixtures']}", flush=True)
    if args.final_games:
        print("Evaluating on fresh deals.", flush=True)
        fresh_test(args, sorted({min(args.final_reference, args.iterations), args.iterations}))


if __name__ == "__main__":
    main()
