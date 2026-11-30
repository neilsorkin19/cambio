"""Check which traits recur after starting the evolutionary tournament from a new seed."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from dataclasses import asdict
from pathlib import Path
from random import Random

import numpy as np

from cambio_evolve import CONTROL, CONTROL_CAUTIOUS, evolve, record_game, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=392631)
    parser.add_argument("--output", type=Path, default=Path("cambio_style_results"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--games", type=int, default=300)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        finalists, history = evolve(Random(args.seed), pool, 5, 80)
        write_csv(args.output / "repeat_training.csv", history)
        (args.output / "repeat_finalists.json").write_text(
            json.dumps([asdict(p) for p in finalists[:4]], indent=2) + "\n", encoding="utf-8"
        )
        random = Random(args.seed ^ 0x541)
        fixtures = [(random.getrandbits(63), random.randrange(4)) for _ in range(args.games)]
        bootstrap = np.random.default_rng(args.seed).integers(0, args.games, size=(3000, args.games))
        results = []
        for label, rival in [("baseline table", CONTROL), ("cautious table", CONTROL_CAUTIOUS)]:
            comparisons = []
            for focal_policy in (CONTROL, finalists[0]):
                tasks = []
                for seed, seat in fixtures:
                    lobby = [rival] * 4
                    lobby[seat] = focal_policy
                    tasks.append((seed, lobby))
                wins = np.array([int(record[0] == seat) for record, (_, seat) in
                                 zip(pool.map(record_game, tasks, chunksize=7), fixtures)])
                comparisons.append(wins)
            ref, repeat = comparisons
            difference = repeat - ref
            lo, hi = np.quantile(difference[bootstrap].mean(axis=1), [.025, .975])
            results.append({
                "opponents": label, "n": args.games, "baseline": ref.mean(),
                "repeat_champion": repeat.mean(), "delta": difference.mean(),
                "delta_lo": lo, "delta_hi": hi,
            })
        write_csv(args.output / "repeat_holdout.csv", results)


if __name__ == "__main__":
    main()
