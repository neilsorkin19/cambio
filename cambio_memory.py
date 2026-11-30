"""Replay Cambio game seeds with independent per-card, per-turn memory retention."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from cambio_engine import play_game, value
from cambio_policy import BASELINE


LEVELS = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.00)
CONDITIONS = (
    *[("equal", p) for p in LEVELS],
    *[("one_weaker", p) for p in LEVELS[:-1]],
    ("one_perfect", 0.90),
)


def run_condition(task):
    game_id, seed, focal, condition, p = task
    if condition == "equal":
        retention = (p,) * 4
    elif condition == "one_weaker":
        retention = tuple(p if seat == focal else 1.0 for seat in range(4))
    else:
        retention = tuple(1.0 if seat == focal else p for seat in range(4))
    game = play_game((BASELINE,) * 4, seed, retention=retention)
    rounds = game["rounds"]
    sample = []
    for seat in range(4):
        observed = Counter()
        for rnd in rounds:
            observed.update(rnd["memory"][seat])
        calls = [call for rnd in rounds for call in rnd["calls"] if call["player"] == seat]
        scores = [rnd["scores"][seat] for rnd in rounds]
        sample.append({
            "game_id": game_id, "condition": condition, "p": p, "seat_p": retention[seat],
            "seat": seat, "focal": int(seat == focal), "win": int(seat == game["winner"]),
            "total": game["totals"][seat], "rounds": len(rounds),
            "round_turns": sum(rnd["turns"] for rnd in rounds),
            "score_squared_sum": sum(s * s for s in scores),
            "low_first": int(scores[0] == min(rounds[0]["scores"])), "first_score": scores[0],
            "opening_points": sum(value(card) for card in rounds[0]["opening"][seat]),
            "calls": len(calls), "failed": sum(c["status"] == "fail" for c in calls),
            "canceled": sum(c["status"] == "canceled" for c in calls),
            "forced": sum(c["turn"] >= BASELINE.force_call_turn for c in calls),
            "peeks": sum(rnd["counts"].get("own_peek", 0) for rnd in rounds),
            "turns": observed["turns"], "known_own": observed["known_own"],
            "occupied_own": observed["occupied_own"], "matches": observed["matches"],
            "forgotten_slots": observed["forgotten_slots"],
        })
    return sample


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(samples, bootstrap):
    summary = []
    baseline = [r for r in samples if r["condition"] == "equal" and r["p"] == 1 and r["focal"]]
    base_win = np.asarray([r["win"] for r in baseline])
    for condition, p in CONDITIONS:
        selected = [r for r in samples if r["condition"] == condition and r["p"] == p]
        focal = [r for r in selected if r["focal"]]
        rival = [r for r in selected if not r["focal"]]
        rows = selected if condition == "equal" else focal
        win = np.asarray([r["win"] for r in focal])
        delta = win - base_win
        low, high = np.quantile(win[bootstrap].mean(axis=1), [0.025, 0.975])
        dlow, dhigh = np.quantile(delta[bootstrap].mean(axis=1), [0.025, 0.975])
        n_rounds = sum(r["rounds"] for r in rows)
        score_sum = sum(r["total"] for r in rows)
        mean_score = score_sum / n_rounds
        squared_sum = sum(r["score_squared_sum"] for r in rows)
        round_score_sd = ((squared_sum - score_sum**2 / n_rounds) / (n_rounds - 1)) ** 0.5
        small_open = [r for r in rows if r["opening_points"] <= 4]
        large_open = [r for r in rows if r["opening_points"] >= 20]
        summary.append({
            "condition": condition, "p": p, "games": len(focal), "win_rate": win.mean(),
            "win_low": low, "win_high": high, "win_delta": delta.mean(),
            "delta_low": dlow, "delta_high": dhigh,
            "game_rounds": mean(r["rounds"] for r in focal),
            "round_turns": sum(r["round_turns"] for r in focal) / sum(r["rounds"] for r in focal),
            "mean_round_score": mean_score, "round_score_sd": round_score_sd,
            "final_total": mean(r["total"] for r in rows),
            "final_total_sd": stdev(r["total"] for r in rows),
            "focal_minus_rival": mean(r["total"] for r in focal) - mean(r["total"] for r in rival),
            "known_own_share": sum(r["known_own"] for r in rows) / sum(r["occupied_own"] for r in rows),
            "match_per_100_turns": 100 * sum(r["matches"] for r in rows) / sum(r["turns"] for r in rows),
            "mean_own_peeks_per_round": sum(r["peeks"] for r in focal) / sum(r["rounds"] for r in focal),
            "failed_call_rate": sum(r["failed"] for r in rows) / max(1, sum(r["calls"] - r["canceled"] for r in rows)),
            "forced_call_rate": sum(r["forced"] for r in rows) / max(1, sum(r["calls"] for r in rows)),
            "focal_call_share": sum(r["calls"] for r in focal) / sum(r["calls"] for r in selected),
            "small_openings": len(small_open), "large_openings": len(large_open),
            "small_open_round_low": mean(r["low_first"] for r in small_open) if small_open else None,
            "large_open_round_low": mean(r["low_first"] for r in large_open) if large_open else None,
        })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=Path, default=Path("cambio_results/games.csv"))
    parser.add_argument("--output", type=Path, default=Path("cambio_memory_results"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int)
    options = parser.parse_args()
    with options.seeds.open(newline="", encoding="utf-8") as handle:
        source = list(csv.DictReader(handle))[:options.limit]
    options.output.mkdir(parents=True, exist_ok=True)
    tasks = [
        (int(row["game_id"]), int(row["seed"]), int(row["focal"]), condition, p)
        for condition, p in CONDITIONS
        for row in source
    ]
    samples = []
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        for index, result in enumerate(pool.map(run_condition, tasks, chunksize=8), start=1):
            samples.extend(result)
            if index % len(source) == 0:
                c, p = CONDITIONS[index // len(source) - 1]
                print(f"{c:12s} p={p:.2f}: {index:,}/{len(tasks):,} games", flush=True)
    expected = {(int(row["game_id"]), i): int(row[f"seat{i}"]) for row in source for i in range(4)}
    for row in samples:
        if row["condition"] == "equal" and row["p"] == 1:
            assert row["total"] == expected[row["game_id"], row["seat"]], "Perfect recall baseline drift"
    bootstrap = np.random.default_rng(100903).integers(0, len(source), size=(4000, len(source)))
    write_rows(options.output / "memory_games.csv", samples)
    write_rows(options.output / "memory_summary.csv", summarize(samples, bootstrap))


if __name__ == "__main__":
    main()
