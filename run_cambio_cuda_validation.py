"""Recheck selected CUDA findings using the original timed Python engine."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from cambio_arena import STYLES
from cambio_az_episode import eval_episode
from cambio_engine import rank, value
from cambio_policy import VACANT, unknown_mean
from run_cambio_az import make_fixtures, summarize, write


RULES = STYLES["evolved"]
OPPONENTS = (RULES, STYLES["scoreboard"],
             replace(RULES, call_max=7, call_gap=3, call_min_turn=8))
MODES = ("teacher", "peek-over-face", "keep-over-peek", "rush-lead", "grab-late-match")


class Variant:
    def __init__(self, mode):
        self.mode = mode

    def __getattr__(self, name):
        return getattr(RULES, name)

    def play(self, view, card):
        slot = RULES.play(view, card)
        if self.mode not in ("peek-over-face", "keep-over-peek") or not 7 <= rank(card) <= 9:
            return slot
        hand = view.hands[view.player]
        if None not in hand or any(
            held is not None and held != VACANT and rank(held) == rank(card) for held in hand
        ):
            return slot
        worst = RULES._worst(view, view.player, unknown_mean(view.seen))
        if worst is not None and worst[1] is not None and value(worst[1]) >= 12:
            return worst[0] if self.mode == "keep-over-peek" else None
        return slot

    def call(self, view):
        if self.mode == "rush-lead" and view.caller is None and not view.out[view.player]:
            own = view.cumulative[view.player]
            if min(total - own for seat, total in enumerate(view.cumulative) if seat != view.player) >= 12:
                return True
        return RULES.call(view)

    def grab(self, view):
        if (self.mode == "grab-late-match" and view.top is not None and view.stack_count >= 2
                and view.stack_owner is not None and view.stack_owner != view.player):
            matches = [(value(card), slot) for slot, card in RULES._slots(view, view.player)
                       if card is not None and rank(card) == rank(view.top) and value(card) > 0]
            if matches:
                return view.player, max(matches, key=lambda pair: pair[0])[1]
        return RULES.grab(view)


def evaluate(fixture):
    index, seed, table, seat = fixture
    return [{"fixture": index, "mode": mode, **eval_episode(
        seed, table, seat, RULES if mode == "teacher" else Variant(mode), opponents=OPPONENTS)}
            for mode in MODES]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixtures", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=448272195)
    args = parser.parse_args()
    if args.fixtures < 8 or args.fixtures % 8 or args.workers < 1:
        parser.error("Use positive worker counts and a multiple of eight fixtures")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        groups = list(pool.map(evaluate, make_fixtures(args.seed, args.fixtures), chunksize=4))
    games = [row for game in groups for row in game]
    write(args.output / "cpu_games.csv", games)
    rows = summarize(games, args.seed + 1)
    write(args.output / "cpu_summary.csv", rows)
    for row in rows:
        if row["table"] == "all":
            print(f"{row['mode']}: {row['wins']}/{row['games']} wins", flush=True)


if __name__ == "__main__":
    main()
