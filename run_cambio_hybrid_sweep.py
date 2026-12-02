"""Paired tournament for ten ways of mixing rules and a learned Cambio policy."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np

from cambio_arena import STYLES
from cambio_az_episode import eval_episode
from cambio_az_network import PolicyValue
from cambio_az_search import CALL, DRAW, PLAY, DirectPlayer
from cambio_neural_league import load_league_policy
from run_cambio_az import TABLES_TO_PLAY, make_fixtures, write


GATES = {
    "call-agree": "Call only when both the rules and the network agree.",
    "call-either": "Call when either the rules or the network says to.",
    "call-net-ahead": "Use the network when at least 10 cumulative points ahead of every rival.",
    "call-net-late-match": "Use the network when any player has reached 80 cumulative points.",
    "call-net-unknown": "Use the network when at least one own card is unknown.",
}
ARENAS = ("standard", "with-hybrid")


class GatedCaller(DirectPlayer):
    def __init__(self, model, gate):
        super().__init__(model, heads=(CALL,))
        self.gate = gate

    def choose(self, view, head, teacher_action, card=None):
        if head != CALL:
            return teacher_action
        if self.gate == "call-agree" and not teacher_action:
            return False
        if self.gate == "call-either" and teacher_action:
            return True
        if self.gate == "call-net-ahead":
            own = view.cumulative[view.player]
            if any(total - own < 10 for seat, total in enumerate(view.cumulative) if seat != view.player):
                return teacher_action
        elif self.gate == "call-net-late-match" and max(view.cumulative) < 80:
            return teacher_action
        elif self.gate == "call-net-unknown" and None not in view.hands[view.player]:
            return teacher_action
        return super().choose(view, head, teacher_action, card)


def setup(checkpoint, champion, weights):
    global players, arenas
    model = PolicyValue.load(checkpoint)
    teacher = STYLES["evolved"]
    hybrid = DirectPlayer(model, heads=(CALL,))
    league = load_league_policy(champion, weights)
    scoreboard = STYLES["scoreboard"]
    players = {"rules": teacher, "network": DirectPlayer(model),
               "draw-net": DirectPlayer(model, heads=(DRAW,)),
               "keep-net": DirectPlayer(model, heads=(PLAY,)), "call-net": hybrid,
               **{name: GatedCaller(model, name) for name in GATES}}
    arenas = {"standard": (league, teacher, scoreboard),
              "with-hybrid": (league, hybrid, scoreboard)}


def evaluate(task):
    arena, (index, seed, table, seat) = task
    rivals = arenas[arena]
    shift = index % len(rivals)
    rivals = rivals[shift:] + rivals[:shift]
    return [{"arena": arena, "policy": name, "fixture": index,
             **eval_episode(seed, table, seat, player, opponents=rivals)}
            for name, player in players.items()]


def summarize(files, seed):
    groups = defaultdict(lambda: defaultdict(list))
    for path in files:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                groups[row["arena"], row["table"]][row["policy"]].append(row)
                groups[row["arena"], "all"][row["policy"]].append(row)
    rng = np.random.default_rng(seed)
    output = []
    for arena in ARENAS:
        for table in ("all", *TABLES_TO_PLAY):
            variants = groups[arena, table]
            for name, rows in variants.items():
                win = np.array([int(row["win"]) for row in rows])
                ids = [row["fixture"] for row in rows]
                for baseline in ("rules", "call-net"):
                    ref = variants[baseline]
                    if [row["fixture"] for row in ref] != ids:
                        raise ValueError("Mismatched benchmark deals")
                    ref_win = np.array([int(row["win"]) for row in ref])
                    diff = win - ref_win
                    # Resampling the three possible paired outcomes is equivalent
                    # to resampling the individual per-deal differences.
                    frequencies = np.bincount(diff + 1, minlength=3) / len(win)
                    draws = rng.multinomial(len(win), frequencies, size=20_000)
                    lo, hi = np.quantile((draws[:, 2] - draws[:, 0]) / len(win), [.025, .975])
                    output.append({"arena": arena, "table": table, "policy": name, "baseline": baseline,
                                   "games": len(rows), "wins": win.sum(), "baseline_wins": ref_win.sum(),
                                   "win_rate": win.mean(), "delta": diff.mean(), "lo": lo, "hi": hi,
                                   "score": np.mean([int(row["score"]) for row in rows]),
                                   "rounds": sum(int(row["rounds"]) for row in rows),
                                   "calls": sum(int(row["calls"]) for row in rows),
                                   "failed_calls": sum(int(row["fails"]) for row in rows)})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("cambio_az_results/model_100.json"))
    parser.add_argument("--champion", type=Path, default=Path("cambio_az_results/reference_champion.json"))
    parser.add_argument("--weights", type=Path, default=Path("cambio_neural_results/models.npz"))
    parser.add_argument("--fixtures", type=int, default=10_240)
    parser.add_argument("--batch", type=int, default=320)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--seed", type=int, default=477105683)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.fixtures, args.batch, args.workers) < 1 or args.fixtures % 8:
        parser.error("Use positive batch and worker counts and fixtures in multiples of eight")
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
              if k not in ("resume", "workers")}
    manifest = args.output / "manifest.json"
    if args.resume:
        if json.loads(manifest.read_text(encoding="utf-8"))["config"] != config:
            parser.error("Resume with the original tournament settings")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        manifest.write_text(json.dumps({"config": config, "gates": GATES,
                                        "games": args.fixtures * 20}, indent=2) + "\n", encoding="utf-8")
    fixtures = make_fixtures(args.seed, args.fixtures)
    files = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup,
                             initargs=(args.checkpoint, args.champion, args.weights)) as pool:
        for start in range(0, len(fixtures), args.batch):
            deals = fixtures[start:start + args.batch]
            path = args.output / f"games_{start:05d}.csv"
            files.append(path)
            if not path.exists():
                tasks = [(arena, fixture) for fixture in deals for arena in ARENAS]
                rows = [row for group in pool.map(evaluate, tasks, chunksize=2) for row in group]
                pending = path.with_suffix(".tmp")
                write(pending, rows)
                pending.replace(path)
            print(f"Games complete: {(start + len(deals)) * 20:,} / {args.fixtures * 20:,}", flush=True)
    summary = summarize(files, args.seed + 1)
    write(args.output / "summary.csv", summary)


if __name__ == "__main__":
    main()
