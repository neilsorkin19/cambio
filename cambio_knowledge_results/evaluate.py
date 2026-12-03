"""Matched physical-table evaluation of public-knowledge Cambio policies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from random import Random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cambio_arena import STYLES, play, record  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026120301)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    fixed = ("evolved", "repeat_evolved", "cautious")
    candidates = ("evolved", "opening_aware", "pass_only", "pass_aware")
    rng = Random(args.seed)
    fixtures = [(rng.getrandbits(63), i % 4) for i in range(args.games)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for candidate in candidates:
            tasks = []
            for seed, focal in fixtures:
                lineup = list(fixed)
                lineup.insert(focal, candidate)
                tasks.append((seed, tuple(lineup), True))
            for i, result in enumerate(pool.map(play, tasks, chunksize=7)):
                seed, focal = fixtures[i]
                lineup = list(fixed)
                lineup.insert(focal, candidate)
                rows.extend(record("physical strong table", seed, i, lineup, result, focal))
            print(f"physical strong table: {candidate} completed {args.games}", flush=True)

    by_policy = {name: sorted((r for r in rows if r["style"] == name),
                              key=lambda r: (r["seed"], r["seat"]))
                 for name in candidates}
    baseline = by_policy["evolved"]
    keys = lambda group: [(row["seed"], row["seat"]) for row in group]
    if any(keys(group) != keys(baseline) for group in by_policy.values()):
        raise RuntimeError("The policies did not use identical fixtures")

    bootstrap_rng = np.random.default_rng(args.seed)
    samples = bootstrap_rng.integers(0, args.games, size=(10000, args.games))
    summary = {
        "games_per_policy": args.games,
        "paired_fixtures": args.games,
        "focal_seat_balanced": True,
        "table": "physical",
        "opponents": list(fixed),
        "seed_stream": args.seed,
        "policies": {},
    }
    for name, group in by_policy.items():
        wins = np.array([r["win"] for r in group], dtype=float)
        scores = np.array([r["score"] for r in group], dtype=float)
        delta_wins = wins - np.array([r["win"] for r in baseline], dtype=float)
        delta_scores = scores - np.array([r["score"] for r in baseline], dtype=float)
        total_calls = sum(r["calls"] for r in group)
        summary["policies"][name] = {
            "wins": int(wins.sum()),
            "win_rate": float(wins.mean()),
            "win_rate_95_bootstrap_ci": [
                float(x) for x in np.quantile(wins[samples].mean(axis=1), [0.025, 0.975])
            ],
            "paired_win_delta_vs_evolved": float(delta_wins.mean()),
            "paired_win_delta_95_bootstrap_ci": [
                float(x) for x in np.quantile(delta_wins[samples].mean(axis=1), [0.025, 0.975])
            ],
            "mean_total_score": float(scores.mean()),
            "mean_paired_score_change_vs_evolved": float(delta_scores.mean()),
            "mean_paired_score_change_95_bootstrap_ci": [
                float(x) for x in np.quantile(delta_scores[samples].mean(axis=1), [0.025, 0.975])
            ],
            "mean_rounds_per_match": float(np.mean([r["rounds"] for r in group])),
            "mean_turns_per_match": float(np.mean([r["turns"] for r in group])),
            "failed_calls": int(sum(r["failed"] for r in group)),
            "calls": int(total_calls),
            "failed_call_rate": float(sum(r["failed"] for r in group) / total_calls) if total_calls else 0.0,
        }
    pass_only_wins = np.array([r["win"] for r in by_policy["pass_only"]], dtype=float)
    combined_wins = np.array([r["win"] for r in by_policy["pass_aware"]], dtype=float)
    pass_only_scores = np.array([r["score"] for r in by_policy["pass_only"]], dtype=float)
    combined_scores = np.array([r["score"] for r in by_policy["pass_aware"]], dtype=float)
    win_delta = combined_wins - pass_only_wins
    score_delta = combined_scores - pass_only_scores
    summary["paired_combined_minus_pass_only"] = {
        "win_delta": float(win_delta.mean()),
        "win_delta_95_bootstrap_ci": [
            float(x) for x in np.quantile(win_delta[samples].mean(axis=1), [0.025, 0.975])
        ],
        "mean_score_change": float(score_delta.mean()),
        "mean_score_change_95_bootstrap_ci": [
            float(x) for x in np.quantile(score_delta[samples].mean(axis=1), [0.025, 0.975])
        ],
    }

    with (args.output / "matched_games.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "seed", "focal_seat", "policy", "win", "total_score", "rounds",
            "turns", "calls", "failed_calls",
        ])
        for name, group in by_policy.items():
            writer.writerows([r["seed"], r["seat"], name, r["win"], r["score"], r["rounds"],
                              r["turns"], r["calls"], r["failed"]]
                             for r in group)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
