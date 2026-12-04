"""Summarize a paired CUDA match search-width evaluation."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=88177)
    args = parser.parse_args()
    rows = list(csv.DictReader(args.input.open(newline="", encoding="utf-8")))
    if not rows:
        raise SystemExit("No CUDA match results found")
    fixtures = [int(row["fixture"]) for row in rows]
    if len(set(fixtures)) != len(fixtures) or sorted(fixtures) != list(range(len(rows))):
        raise SystemExit("Fixtures are missing or repeated")
    if any(int(row["binary_invalid"]) or int(row["wide_invalid"]) for row in rows):
        raise SystemExit("CUDA produced an invalid match")

    binary = np.asarray([int(row["binary_win"]) for row in rows], dtype=np.int8)
    wide = np.asarray([int(row["wide_win"]) for row in rows], dtype=np.int8)
    delta = wide - binary
    n = len(delta)
    counts = np.bincount(delta + 1, minlength=3) / n
    samples = np.random.default_rng(args.seed).multinomial(n, counts, size=10000)
    ci = np.quantile((samples[:, 2] - samples[:, 0]) / n, [.025, .975])
    searches = np.asarray([int(row["wide_keep_decisions"]) for row in rows], dtype=np.int64)
    actions = np.asarray([int(row["wide_keep_actions"]) for row in rows], dtype=np.int64)
    evaluations = np.asarray([int(row["wide_keep_evaluations"]) for row in rows], dtype=np.int64)

    result = {
        "fixtures": n,
        "reaction_slots": int(rows[0]["slots"]),
        "binary": {"wins": int(binary.sum()), "rate": float(binary.mean())},
        "all_slot_search": {"wins": int(wide.sum()), "rate": float(wide.mean())},
        "paired": {
            "gains": int(np.count_nonzero(delta == 1)),
            "losses": int(np.count_nonzero(delta == -1)),
            "win_rate_delta": float(delta.mean()),
            "bootstrap_95": [float(x) for x in ci],
        },
        "average_per_match": {
            "wide_decisions": float(searches.mean()),
            "candidate_actions": float(actions.sum() / max(1, searches.sum())),
            "full_match_evaluations": float(evaluations.sum() / max(1, searches.sum())),
        },
        "by_seat_and_memory": [],
        "method": "paired percentile bootstrap over fixtures; all-slot PUCT uses eight full-match evaluations per decision or one per legal option when the menu is larger",
    }
    for memory in (0, 1):
        for seat in range(4):
            ids = np.asarray([(int(row["seat"]) == seat and int(row["forgetting"]) == memory)
                              for row in rows], dtype=np.bool_)
            result["by_seat_and_memory"].append({
                "seat": seat, "forgetting": memory, "fixtures": int(ids.sum()),
                "binary_wins": int(binary[ids].sum()), "wide_wins": int(wide[ids].sum()),
                "paired_delta": float(delta[ids].mean()),
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["paired"], indent=2))
    print(json.dumps(result["average_per_match"], indent=2))


if __name__ == "__main__":
    main()
