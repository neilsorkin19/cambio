"""Run the four-player Cambio experiment, write analysis CSVs, and keep sample games."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
import random
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from cambio_engine import card_name, play_game, rank, value
from cambio_policy import make_policy, call_estimates


class Matchup(NamedTuple):
    game_id: int
    seed: int
    focal: int


def simulate(matchup):
    policies = {}
    for name in POLICY_NAMES:
        players = [make_policy("baseline") for _ in range(4)]
        players[matchup.focal] = make_policy(name)
        policies[name] = play_game(players, matchup.seed, trace=False)
    return matchup, policies


def summarize_scores(values):
    array = np.asarray(values)
    return {
        "n": len(array),
        "mean": float(np.mean(array)),
        "sd": float(np.std(array, ddof=1)),
        "percentiles": [float(x) for x in np.percentile(array, (5, 25, 50, 75, 95))],
        "min": int(min(array)),
        "max": int(max(array)),
    }


def write_csv(path, records, fields=None):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def table_rows(matchups):
    games, rounds, calls = [], [], []
    action_counts = Counter()
    for matchup, variants in matchups:
        game = variants["baseline"]
        ranking = sorted(game["totals"])
        games.append({
            "game_id": matchup.game_id,
            "seed": matchup.seed,
            "focal": matchup.focal,
            "rounds": len(game["rounds"]),
            "winner": game["winner"],
            "winning_total": ranking[0],
            "runner_up_total": ranking[1],
            "highest_total": ranking[-1],
            "margin": ranking[1] - ranking[0],
            "tiebreak_rounds": sum(r["tiebreak"] for r in game["rounds"]),
            **{f"seat{i}": score for i, score in enumerate(game["totals"])},
        })
        for turn_round, data in enumerate(game["rounds"], start=1):
            action_counts.update(data["counts"])
            lowest = min(data["scores"])
            for seat, (opening, cards, raw, score) in enumerate(zip(
                data["opening"], data["opening_hands"], data["raw_scores"], data["scores"]
            )):
                rounds.append({
                    "game_id": matchup.game_id,
                    "round": turn_round,
                    "seat": seat,
                    "starter": data["starter"],
                    "opening_a": card_name(opening[0]),
                    "opening_b": card_name(opening[1]),
                    "opening_points": sum(map(value, opening)),
                    "pair": int(rank(opening[0]) == rank(opening[1])),
                    "red_king": int(any(value(card) == -1 for card in opening)),
                    "black_king": int(any(value(card) == 20 for card in opening)),
                    "opening_actual": sum(map(value, cards)),
                    "raw_score": raw,
                    "score": score,
                    "round_lowest": int(score == lowest),
                    "game_win": int(seat == game["winner"]),
                    "turns": data["turns"],
                    "zero_out": int(seat in data["go_out"]),
                })
            for call in data["calls"]:
                seat = call["player"]
                own, rival, own_count = call_estimates(SimpleNamespace(
                    player=seat, hands=call["hands"], seen=frozenset(call["seen"])
                ))
                calls.append({
                    "game_id": matchup.game_id,
                    "round": turn_round,
                    "seat": seat,
                    "turn": call["turn"],
                    "own_estimate": own,
                    "rival_estimate": rival,
                    "lead": rival - own,
                    "own_count": own_count,
                    "status": call["status"],
                    "raw_score": data["raw_scores"][seat],
                    "score": data["scores"][seat],
                })
    return games, rounds, calls, action_counts


def compare_policies(matchups):
    n = len(matchups)
    sampler = np.random.default_rng(92401)
    bootstrap_samples = sampler.integers(0, n, size=(3000, n))
    baseline = np.array([m.focal == variants["baseline"]["winner"] for m, variants in matchups], dtype=int)
    comparisons, samples = [], []
    for name in POLICY_NAMES:
        data = []
        for m, outcomes in matchups:
            game = outcomes[name]
            statuses = Counter(
                call["status"]
                for rnd in game["rounds"]
                for call in rnd["calls"]
                if call["player"] == m.focal
            )
            data.append({
                "game_id": m.game_id,
                "policy": name,
                "seat": m.focal,
                "win": int(game["winner"] == m.focal),
                "score": game["totals"][m.focal],
                "calls": sum(statuses.values()),
                "failed": statuses["fail"],
                "canceled": statuses["canceled"],
            })
        samples.extend(data)
        wins = np.asarray([line["win"] for line in data])
        wins_boot = wins[bootstrap_samples].mean(axis=1)
        delta_boot = (wins - baseline)[bootstrap_samples].mean(axis=1)
        low, high = np.quantile(wins_boot, [.025, .975])
        delta_low, delta_high = np.quantile(delta_boot, [.025, .975])
        comparisons.append({
            "policy": name,
            "games": n,
            "wins": int(wins.sum()),
            "win_rate": float(wins.mean()),
            "low": float(low),
            "high": float(high),
            "delta_pp": 100 * float((wins - baseline).mean()),
            "delta_low": 100 * float(delta_low),
            "delta_high": 100 * float(delta_high),
            "mean_score": mean(line["score"] for line in data),
            "calls": sum(line["calls"] for line in data),
            "failed": sum(line["failed"] for line in data),
            "canceled": sum(line["canceled"] for line in data),
        })
    return comparisons, samples


def feature_group(first_round, predicate):
    chosen = [row for row in first_round if predicate(row)]
    if not chosen:
        return {"n": 0}
    return {
        "n": len(chosen),
        "win_rate": mean(row["game_win"] for row in chosen),
        "round_lowest_rate": mean(row["round_lowest"] for row in chosen),
        "mean_round_score": mean(row["score"] for row in chosen),
        "mean_actual_opening": mean(row["opening_actual"] for row in chosen),
    }


def build_summary(games, rounds, calls, actions, policies):
    first = [row for row in rounds if row["round"] == 1]
    unique_rounds = [row for row in rounds if row["seat"] == 0]
    groups = ((-2, 4), (5, 9), (10, 14), (15, 19), (20, 40))
    return {
        "games": len(games),
        "rounds": len(unique_rounds),
        "game_length_rounds": summarize_scores([g["rounds"] for g in games]),
        "round_turns": summarize_scores([r["turns"] for r in unique_rounds]),
        "round_raw_scores": summarize_scores([r["raw_score"] for r in rounds]),
        "round_scores": summarize_scores([r["score"] for r in rounds]),
        "final_scores": summarize_scores([g[f"seat{s}"] for g in games for s in range(4)]),
        "winner_totals": summarize_scores([g["winning_total"] for g in games]),
        "highest_totals": summarize_scores([g["highest_total"] for g in games]),
        "winner_margins": summarize_scores([g["margin"] for g in games]),
        "games_with_tiebreak_rounds": sum(g["tiebreak_rounds"] > 0 for g in games),
        "round_zero_outs": sum(r["zero_out"] for r in rounds),
        "calls": dict(Counter(c["status"] for c in calls)),
        "call_by_count": {
            str(count): dict(Counter(c["status"] for c in calls if c["own_count"] == count))
            for count in sorted({c["own_count"] for c in calls})
        },
        "call_by_estimate": {
            str(upper): dict(Counter(c["status"] for c in calls if lower < c["own_estimate"] <= upper))
            for lower, upper in [(-math.inf, 0), (0, 3), (3, 6), (6, 9), (9, 12), (12, math.inf)]
        },
        "call_by_lead": {
            label: dict(Counter(c["status"] for c in calls if lo <= c["lead"] < hi))
            for label, lo, hi in [("<0", -math.inf, 0), ("0–2", 0, 2), ("2–5", 2, 5), ("5+", 5, math.inf)]
        },
        "opening_score_bands": {
            f"{lo} to {hi}": feature_group(first, lambda r: lo <= r["opening_points"] <= hi)
            for lo, hi in groups
        },
        "opening_red_king": feature_group(first, lambda r: r["red_king"]),
        "opening_no_red_king": feature_group(first, lambda r: not r["red_king"]),
        "opening_black_king": feature_group(first, lambda r: r["black_king"]),
        "opening_pair": feature_group(first, lambda r: r["pair"]),
        "opening_pair_without_kings": feature_group(first, lambda r: r["pair"] and not (r["red_king"] or r["black_king"])),
        "opening_nonpair_without_kings": feature_group(first, lambda r: not (r["pair"] or r["red_king"] or r["black_king"])),
        "opening_rank_in_turn_order": {
            offset: feature_group(first, lambda r: (r["seat"] - r["starter"]) % 4 == offset)
            for offset in range(4)
        },
        "action_counts": dict(actions),
        "policies": policies,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("cambio_results"))
    options = parser.parse_args()
    if options.games < 2:
        parser.error("At least two games are needed for variance estimates.")
    options.output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(options.seed)
    plan = [Matchup(i, rng.getrandbits(63), rng.randrange(4)) for i in range(1, options.games + 1)]
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        results = list(pool.map(simulate, plan, chunksize=4))
    games, rounds, calls, actions = table_rows(results)
    comparisons, policy_samples = compare_policies(results)
    for name, rows in [("games", games), ("rounds", rounds), ("calls", calls),
                       ("policies", comparisons), ("policy_games", policy_samples)]:
        write_csv(options.output / f"{name}.csv", rows)
    summary = build_summary(games, rounds, calls, actions, comparisons)
    (options.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    samples = {}
    sample_matchups = [results[0][0], results[1][0]]
    for matchup in sample_matchups:
        game = play_game([make_policy("baseline") for _ in range(4)], matchup.seed, trace=True)
        samples[matchup.game_id] = game
    (options.output / "gameplay_traces.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


POLICY_NAMES = ("baseline", "early", "cautious", "score-only")

if __name__ == "__main__":
    main()
