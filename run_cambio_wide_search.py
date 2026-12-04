"""Paired full-match tournament for Cambio search budgets and reaction slots.

Each fixture is a common-random-number scenario (seed, table, focal seat).
Every treatment is played against the same three established styles, with the
same seed, seat, table, and timed-reaction slot count. Results are emitted as
per-game CSV, paired summaries, and a reproducibility manifest.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

import numpy as np

from cambio_arena import STYLES
from cambio_engine import play_game
from cambio_neural import TABLES, round_factory


DEFAULT_CONDITIONS = ("rules", "narrow", "slots", "wide", "wide-no-wrong", "wide-known-only")
TABLES_TO_PLAY = ("physical", "forgetful")
OPPONENTS = ("evolved", "repeat_evolved", "cautious")
_CONFIG = None


def _load_search():
    import cambio_wide_search
    return cambio_wide_search


def _policy_for(condition, seed, seat, slots):
    """Build one candidate and attach timed reactions when the engine is active."""
    if condition == "rules":
        from copy import deepcopy
        player = deepcopy(STYLES["evolved"])
    else:
        module = _load_search()
        cls = getattr(module, "WideSearchPolicy", None)
        if cls is None:
            raise RuntimeError("cambio_wide_search must export WideSearchPolicy")
        mode = "narrow" if condition == "narrow" else "wide"
        intentional_wrong = _CONFIG["intentional_wrong"] and condition != "wide-no-wrong"
        player = cls(budget=_CONFIG["budget"], mode=mode, seed=seed,
                     intentional_wrong=intentional_wrong,
                     search_draw=condition != "slots",
                     search_replacements=True,
                     search_powers=condition != "slots",
                     search_reactions=condition != "slots",
                     known_matches_only=condition == "wide-known-only")
    return player


class MeteredPolicy:
    """Count candidate decision calls and their wall time without changing policy behavior."""
    _METHODS = ("draw", "play", "discard_swap", "call", "grab", "power", "king_keep", "gift", "react")

    def __init__(self, policy):
        self.policy = policy
        self.calls = defaultdict(int)
        self.seconds = defaultdict(float)

    def __getattr__(self, name):
        if name == "bind":
            return self._bind
        attr = getattr(self.policy, name)
        if name not in self._METHODS or not callable(attr):
            return attr
        def timed(*args, **kwargs):
            start = perf_counter()
            try:
                return attr(*args, **kwargs)
            finally:
                self.calls[name] += 1
                self.seconds[name] += perf_counter() - start
        return timed

    def _bind(self, state, seat):
        bind = getattr(self.policy, "bind", None)
        if bind is not None:
            bind(state, seat)


def _init_worker(config):
    global _CONFIG
    _CONFIG = config


def _play(task):
    fixture, seed, table_name, seat, condition, slots = task
    candidate = MeteredPolicy(_policy_for(condition, seed, seat, slots))
    opponents = [STYLES[name] for name in OPPONENTS]
    lineup, rest = [], iter(opponents)
    for index in range(4):
        lineup.append(candidate if index == seat else next(rest))

    if slots > 0:
        from cambio_timed_reactions import timed_round_factory
        factory = timed_round_factory(seed, slots=slots, table=TABLES[table_name])
    else:
        legacy_factory = round_factory(seed, TABLES[table_name])

        def factory(*args):
            state = legacy_factory(*args)
            candidate._bind(state, seat)
            return state

    started = perf_counter()
    result = play_game(lineup, seed, round_factory=factory)
    elapsed = perf_counter() - started
    calls = sum(candidate.calls.values())
    policy_seconds = sum(candidate.seconds.values())
    rounds = result["rounds"]
    event_counts = defaultdict(int)
    turns = 0
    for rnd in rounds:
        turns += rnd["turns"]
        for key, value in rnd["counts"].items():
            event_counts[key] += value
    raw_search = getattr(candidate.policy, "stats", {})
    if not isinstance(raw_search, dict):
        raw_search = vars(raw_search) if hasattr(raw_search, "__dict__") else {}
    decisions = sum(candidate.calls[name] for name in ("draw", "play", "call"))
    search_nodes = raw_search.get("evaluations", "")
    phase = raw_search.get("phase_evaluations", {})
    return {
        "fixture": fixture, "seed": seed, "table": table_name, "seat": seat,
        "condition": condition, "slots": slots,
        "win": int(result["winner"] == seat), "score": result["totals"][seat],
        "rounds": len(rounds), "turns": turns, "runtime_seconds": elapsed,
        "policy_seconds": policy_seconds, "policy_calls": calls,
        "decisions": decisions, "search_nodes": search_nodes,
        "search_evaluations": search_nodes,
        "search_decisions": raw_search.get("decisions", 0),
        "search_actions": raw_search.get("actions", 0),
        "search_power_decisions": raw_search.get("power_decisions", 0),
        "search_reaction_decisions": raw_search.get("reaction_decisions", 0),
        "search_draw_evaluations": phase.get("draw", 0),
        "search_replace_evaluations": phase.get("replace", 0) + phase.get("discard_swap", 0),
        "search_power_evaluations": phase.get("power", 0) + phase.get("king_keep", 0),
        "search_reaction_evaluations": phase.get("reaction", 0),
        "nodes_per_second": (float(search_nodes) / policy_seconds
                              if search_nodes != "" and policy_seconds > 0 else ""),
        "evaluations_per_second": (float(search_nodes) / policy_seconds
                                   if search_nodes != "" and policy_seconds > 0 else ""),
        "reactions": event_counts["reaction"], "reaction_passes": event_counts["reaction_pass"],
        "reaction_invalid": event_counts["reaction_invalid"],
        "matches": event_counts["match"], "wrong_grabs": event_counts["wrong_grab"],
        "deliberate_wrong_grabs": event_counts["deliberate_wrong_grab"],
        "timed_contests": event_counts["timed_contest"],
        "calls": sum(len(rnd["calls"]) for rnd in rounds),
        "failed_calls": sum(call["status"] == "fail" for rnd in rounds for call in rnd["calls"]),
    }


def make_fixtures(seed, games):
    rng = Random(seed)
    return [(i, rng.getrandbits(63), TABLES_TO_PLAY[(i // 4) % len(TABLES_TO_PLAY)], i % 4)
            for i in range(games)]


def _paired_summary(rows, seed):
    by = defaultdict(dict)
    for row in rows:
        by[(row["fixture"], row["slots"])][row["condition"]] = row
    groups = defaultdict(list)
    for (fixture, slots), conditions in by.items():
        for condition, row in conditions.items():
            groups[slots, row["table"], condition].append(row)
    output = []
    rng = np.random.default_rng(seed)
    for (slots, table, condition), records in sorted(groups.items()):
        records.sort(key=lambda row: row["fixture"])
        wins = np.array([int(row["win"]) for row in records])
        baselines = ["rules", "narrow"]
        if condition == "wide":
            baselines.append("wide-no-wrong")
        for baseline in baselines:
            if baseline not in by[(records[0]["fixture"], slots)]:
                continue
            if condition == baseline:
                delta = np.zeros(len(records), dtype=int)
            else:
                reference = [by[(row["fixture"], slots)][baseline] for row in records]
                if [(row["seed"], row["seat"]) for row in reference] != [
                        (row["seed"], row["seat"]) for row in records]:
                    raise ValueError("Paired conditions did not share exact scenarios")
                delta = wins - np.array([int(row["win"]) for row in reference])
            n = len(delta)
            # Resampling paired outcomes is equivalent to drawing counts of
            # losses, ties and wins from the observed fixture proportions.
            outcomes = np.bincount(delta + 1, minlength=3) / n
            bootstrap = rng.multinomial(n, outcomes, size=8000)
            lo, hi = np.quantile((bootstrap[:, 2] - bootstrap[:, 0]) / n, [.025, .975])
            output.append({
                "slots": slots, "table": table, "condition": condition,
                "baseline": baseline, "games": n, "wins": int(wins.sum()),
                "win_rate": float(wins.mean()), "delta": float(delta.mean()),
                "delta_ci_low": float(lo), "delta_ci_high": float(hi),
                "interval": "fixture bootstrap percentile 95%",
                "mean_score": mean(float(row["score"]) for row in records),
                "mean_rounds": mean(float(row["rounds"]) for row in records),
                "mean_turns": mean(float(row["turns"]) for row in records),
                "mean_runtime_seconds": mean(float(row["runtime_seconds"]) for row in records),
                "mean_policy_seconds": mean(float(row["policy_seconds"]) for row in records),
                "total_decisions": sum(int(row["decisions"]) for row in records),
                "total_search_nodes": sum(int(row["search_nodes"] or 0) for row in records),
                "total_search_evaluations": sum(int(row["search_evaluations"] or 0) for row in records),
                "search_evaluations_per_second": (
                    sum(int(row["search_evaluations"] or 0) for row in records)
                    / max(1e-12, sum(float(row["policy_seconds"]) for row in records))),
                "search_decisions": sum(int(row["search_decisions"]) for row in records),
                "search_actions": sum(int(row["search_actions"]) for row in records),
                "search_power_decisions": sum(int(row["search_power_decisions"]) for row in records),
                "search_reaction_decisions": sum(int(row["search_reaction_decisions"]) for row in records),
                "search_draw_evaluations": sum(int(row["search_draw_evaluations"]) for row in records),
                "search_replace_evaluations": sum(int(row["search_replace_evaluations"]) for row in records),
                "search_power_evaluations": sum(int(row["search_power_evaluations"]) for row in records),
                "search_reaction_evaluations": sum(int(row["search_reaction_evaluations"]) for row in records),
                "reactions": sum(int(row["reactions"]) for row in records),
                "reaction_passes": sum(int(row["reaction_passes"]) for row in records),
                "reaction_invalid": sum(int(row["reaction_invalid"]) for row in records),
                "matches": sum(int(row["matches"]) for row in records),
                "wrong_grabs": sum(int(row["wrong_grabs"]) for row in records),
                "deliberate_wrong_grabs": sum(int(row["deliberate_wrong_grabs"]) for row in records),
                "timed_contests": sum(int(row["timed_contests"]) for row in records),
            })
    return output


def _write(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=128,
                        help="Number of unique fixtures; each is repeated for all selected conditions.")
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS),
                        help="Comma-separated subset of " + ",".join(DEFAULT_CONDITIONS) + ".")
    parser.add_argument("--slot-counts", default="2,4",
                        help="Comma-separated fixed reaction-slot counts; zero uses legacy rules.")
    parser.add_argument("--budget", type=int, default=32,
                        help="Candidate-world evaluations per decision for both search widths.")
    parser.add_argument("--intentional-wrong", action=argparse.BooleanOptionalAction, default=True,
                        help="Allow the experimental policy to attempt a deliberate wrong grab.")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--rule-only", action="store_true",
                        help="Run only the rules policy to measure engine/runtime baselines.")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    conditions = tuple(dict.fromkeys(args.conditions.split(",")))
    slots = tuple(dict.fromkeys(int(value.strip()) for value in args.slot_counts.split(",")))
    if args.rule_only:
        conditions = ("rules",)
    allowed = set(DEFAULT_CONDITIONS)
    if not conditions or any(name not in allowed for name in conditions):
        parser.error("--conditions must be a subset of " + ",".join(DEFAULT_CONDITIONS))
    if min(args.games, args.workers, args.batch) < 1 or args.budget < 2:
        parser.error("games, workers, and batch must be positive and search budget must be at least two")
    if not slots or any(slot < 0 for slot in slots):
        parser.error("--slot-counts must contain nonnegative integers")
    if "rules" not in conditions and not (Path("cambio_wide_search.py").exists()):
        parser.error("cambio_wide_search.py is not available in the current directory")
    config = {"games": args.games, "seed": args.seed, "conditions": list(conditions),
              "slot_counts": list(slots), "budget": args.budget,
              "workers": args.workers, "batch": args.batch,
              "tables": list(TABLES_TO_PLAY), "opponents": list(OPPONENTS),
              "rule_only": args.rule_only, "intentional_wrong": args.intentional_wrong}
    manifest = args.output / "manifest.json"
    if args.resume:
        if json.loads(manifest.read_text(encoding="utf-8"))["config"] != config:
            parser.error("Resume must use the original tournament settings")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        manifest.write_text(json.dumps({"config": config, "status": "running"}, indent=2) + "\n",
                            encoding="utf-8")
    fixtures = make_fixtures(args.seed, args.games)
    tasks = [(fixture, seed, table, seat, condition, slot)
             for fixture, seed, table, seat in fixtures
             for slot in slots for condition in conditions]
    completed = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                             initargs=(config,)) as pool:
        for start in range(0, len(tasks), args.batch):
            batch = tasks[start:start + args.batch]
            path = args.output / f"games_{start:06d}.csv"
            if path.exists() and args.resume:
                with path.open(newline="", encoding="utf-8") as handle:
                    for row in csv.DictReader(handle):
                        for key in ("fixture", "seed", "seat", "slots", "win", "score", "rounds", "turns",
                                    "policy_calls", "decisions", "search_decisions", "search_actions",
                                    "search_power_decisions", "search_reaction_decisions", "search_nodes",
                                    "search_evaluations",
                                    "search_draw_evaluations", "search_replace_evaluations",
                                    "search_power_evaluations", "search_reaction_evaluations", "reactions",
                                    "reaction_passes", "reaction_invalid", "matches", "wrong_grabs",
                                    "deliberate_wrong_grabs", "timed_contests", "calls",
                                    "failed_calls"):
                            if row[key] != "":
                                row[key] = int(row[key])
                        for key in ("runtime_seconds", "policy_seconds", "nodes_per_second", "evaluations_per_second"):
                            if row[key] != "":
                                row[key] = float(row[key])
                        completed.append(row)
            else:
                rows = list(pool.map(_play, batch, chunksize=1))
                pending = path.with_suffix(".tmp")
                _write(pending, rows)
                pending.replace(path)
                completed.extend(rows)
            print(f"Games complete: {min(start + len(batch), len(tasks)):,}/{len(tasks):,}", flush=True)
    _write(args.output / "games.csv", completed)
    summary = _paired_summary(completed, args.seed + 1)
    _write(args.output / "summary.csv", summary)
    manifest.write_text(json.dumps({"config": config, "status": "complete",
                                    "game_rows": len(completed),
                                    "interval": "fixture bootstrap percentile 95%"}, indent=2) + "\n",
                        encoding="utf-8")


if __name__ == "__main__":
    main()
