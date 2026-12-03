"""Compare twelve Cambio decision styles with placement memory."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
import json
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from cambio_engine import play_game, rank, value
from cambio_evolve import CONTROL, CONTROL_CAUTIOUS, CONTROL_EARLY, Strategy
from cambio_policy import VACANT, unknown_mean
from cambio_positions import placement_round_factory


class EarlyPeek(Strategy):
    def play(self, view, card):
        hand = view.hands[view.player]
        if (view.turn <= 8 and 7 <= rank(card) <= 9 and None in hand
                and any(c is not None and c != VACANT and value(c) >= 12 for c in hand)):
            return None
        return super().play(view, card)


class MarginMatcher(Strategy):
    def grab(self, view):
        action = super().grab(view)
        if action is None or view.stack_count < 2 or view.stack_owner == view.player:
            return action
        target, slot = action
        if view.player != target:
            return action
        cost = unknown_mean(view.seen)
        owner_hand = self._slots(view, view.stack_owner)
        highest = max(self._slot_value(card, cost) for _, card in owner_hand)
        if any(card is None for _, card in owner_hand):
            highest = max(highest, min(20, cost + self.penalty_buffer))
        return action if value(view.hands[target][slot]) > 2 * highest else None


class RedKingPickup(Strategy):
    def draw(self, view):
        if view.top is not None and value(view.top) == -1:
            mean_value = unknown_mean(view.seen)
            worst = self._worst(view, view.player, mean_value)
            if worst is not None and self._slot_value(worst[1], mean_value) >= 4:
                return "discard"
        return super().draw(view)


class Scoreboard(Strategy):
    def call(self, view):
        if view.caller is not None or view.out[view.player]:
            return False
        estimate = [self.estimate(view, p) for p in range(4)]
        projected = [base + now for base, now in zip(view.cumulative, estimate)]
        score = estimate[view.player]
        rivals = [p for p in range(4) if p != view.player]
        margin = min(projected[p] for p in rivals) - projected[view.player]
        if max(projected[p] for p in rivals) >= 100:
            # A large game lead can absorb the failed-call penalty.
            if margin >= 16 and score <= 15 and view.turn >= 3:
                return True
            # Extend play when ending the game would likely lock in a loss.
            if margin < -8 and view.turn < self.force_call_turn:
                return False
        return super().call(view)


class ClueReader(Strategy):
    def _resolve_singletons(self, view):
        clues = getattr(view, "unlocated", ())
        if not any(len(positions) == 1 for _, positions in clues):
            return view
        hands = [list(hand) for hand in view.hands]
        seen = set(view.seen)
        for card, places in clues:
            if len(places) == 1:
                player, slot = places[0]
                hands[player][slot] = card
                seen.add(card)
        return replace(view, hands=tuple(map(tuple, hands)), seen=frozenset(seen))

    def grab(self, view):
        return super().grab(self._resolve_singletons(view))

    def power(self, view, card):
        return super().power(self._resolve_singletons(view), card)

    def call(self, view):
        view = self._resolve_singletons(view)
        if view.caller is not None or view.out[view.player]:
            return False
        if view.turn >= self.force_call_turn:
            return True
        if view.turn < self.call_min_turn:
            return False
        clues = [(card, slots) for card, slots in getattr(view, "unlocated", ()) if card not in view.seen]
        remaining = unknown_mean(view.seen.union(card for card, _ in clues))
        scores = [self._score(view, p, remaining) for p in range(4)]
        for card, positions in clues:
            for owner, _ in positions:
                scores[owner] += (value(card) - remaining) / len(positions)
        own = scores[view.player] + self.unknown_call_cost * view.hands[view.player].count(None)
        floor = min(scores[p] for p in range(4) if p != view.player)
        return own <= self.call_max and floor - own >= self.call_gap


def load_prior(name, location):
    fields = json.loads(Path(location).read_text(encoding="utf-8"))[0]
    return Strategy(**(fields | {"name": name}))


def build_styles(include_opening_aware=False):
    evolved = load_prior("evolved", "cambio_evolution/finalists.json")
    repeat = load_prior("repeat_evolved", "cambio_style_results/repeat_finalists.json")
    calls = dict(call_max=4, call_gap=4, call_min_turn=1, unknown_call_cost=3.0)
    policies = [
        CONTROL, CONTROL_CAUTIOUS, CONTROL_EARLY, evolved, repeat,
        Strategy(name="calls_only", **calls),
        Strategy(name="low_score_only", call_max=4, call_gap=0, call_min_turn=1),
        EarlyPeek(name="early_peek", **calls),
        MarginMatcher(name="margin_match", **calls),
        RedKingPickup(name="red_king_pickup", **calls),
        Scoreboard(name="scoreboard", **calls),
        ClueReader(name="clue_reader", **calls),
    ]
    if include_opening_aware:
        policies.extend((
            replace(evolved, name="opening_aware", avoid_exposed_swaps=True),
            replace(evolved, name="pass_only", use_pass_evidence=True),
            replace(evolved, name="pass_aware", avoid_exposed_swaps=True, use_pass_evidence=True),
        ))
    return {policy.name: policy for policy in policies}


STYLES = build_styles(include_opening_aware=True)
DEFAULT_STYLES = tuple(name for name in STYLES if name not in {"opening_aware", "pass_only", "pass_aware"})


def read_records(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_records(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def play(task):
    seed, lineup, memory = task
    kwargs = {"round_factory": placement_round_factory(seed)} if memory else {}
    game = play_game([STYLES[name] for name in lineup], seed, **kwargs)
    calls, failures, forced, unknown_calls = [Counter() for _ in range(4)]
    placement = Counter()
    for rnd in game["rounds"]:
        placement.update(rnd.get("placements", {}))
        for call in rnd["calls"]:
            p = call["player"]
            if call["status"] != "canceled":
                calls[p] += 1
                failures[p] += int(call["status"] == "fail")
            forced[p] += int(call["turn"] >= 60)
            unknown_calls[p] += int(None in call["hands"][p] and call["turn"] < 60)
    return {
        "winner": game["winner"], "totals": game["totals"], "rounds": len(game["rounds"]),
        "turns": sum(rnd["turns"] for rnd in game["rounds"]),
        "calls": calls, "failures": failures, "forced": forced,
        "unknown_calls": unknown_calls, "placements": placement,
    }


def tasks_for_pool(rng, blocks, memory, styles=DEFAULT_STYLES):
    for block in range(blocks):
        lineup = list(styles)
        rng.shuffle(lineup)
        for start in range(0, len(lineup), 4):
            yield block, rng.getrandbits(63), tuple(lineup[start:start + 4]), memory


def record(name, seed, block, lineup, result, focal=None):
    for seat, style in enumerate(lineup):
        if focal is not None and seat != focal:
            continue
        yield {
            "condition": name, "block": block, "seed": seed,
            "seat": seat, "style": style, "win": int(seat == result["winner"]),
            "score": result["totals"][seat], "rounds": result["rounds"], "turns": result["turns"],
            "calls": result["calls"][seat], "failed": result["failures"][seat],
            "forced": result["forced"][seat], "unknown_calls": result["unknown_calls"][seat],
            **{k: result["placements"][k] for k in
               ("own_forgotten", "rival_forgotten", "known_own", "occupied_own", "known_rival")},
        }


def run_mixed(pool, blocks, rng, styles=DEFAULT_STYLES):
    games = list(tasks_for_pool(rng, blocks, True, styles))
    tasks = [(seed, lineup, memory) for _, seed, lineup, memory in games]
    rows, pairs = [], defaultdict(Counter)
    for (block, seed, lineup, _), result in zip(games, pool.map(play, tasks, chunksize=7)):
        rows.extend(record("mixed tournament", seed, block, lineup, result))
        totals = result["totals"]
        for a, first in enumerate(lineup):
            for b, second in enumerate(lineup):
                if a == b:
                    continue
                stats = pairs[first, second]
                stats["n"] += 1
                stats["beat"] += int(totals[a] < totals[b])
                stats["tie"] += int(totals[a] == totals[b])
    pair_rows = [{"style": a, "opponent": b, "n": counts["n"],
                  "ahead_share": (counts["beat"] + counts["tie"] / 2) / counts["n"]}
                 for (a, b), counts in pairs.items()]
    print(f"Mixed tournament finished: {len(games)} tables", flush=True)
    return rows, pair_rows


def run_fixed(pool, games, rng, candidates, fixed, name, memory=True):
    fixtures = [(rng.getrandbits(63), rng.randrange(4)) for _ in range(games)]
    rows = []
    for candidate in candidates:
        tasks = []
        for seed, focal in fixtures:
            lineup = list(fixed)
            lineup.insert(focal, candidate)
            tasks.append((seed, tuple(lineup), memory))
        for i, (result, (seed, lineup, _), (_, focal)) in enumerate(
            zip(pool.map(play, tasks, chunksize=7), tasks, fixtures)
        ):
            rows.extend(record(name, seed, i, lineup, result, focal))
        print(f"{name}: {candidate} {sum(r['win'] for r in rows[-games:])}/{games}", flush=True)
    return rows


def summaries(rows, seed):
    groups = defaultdict(list)
    baselines = {}
    for row in rows:
        groups[row["condition"], row["style"]].append(row)
    for condition, style in groups:
        if style == "baseline":
            baselines[condition] = groups[condition, style]
    result = []
    for (condition, style), data in groups.items():
        n = len(data)
        wins = np.array([r["win"] for r in data])
        boot = np.random.default_rng(seed + n).integers(0, n, size=(2500, n))
        lo, hi = np.quantile(wins[boot].mean(axis=1), (.025, .975))
        paired = condition != "mixed tournament"
        comparison = baselines[condition]
        if paired:
            assert [r["seed"] for r in data] == [r["seed"] for r in comparison]
        diff = wins - np.array([r["win"] for r in comparison]) if paired else None
        delta_lo, delta_hi = np.quantile(diff[boot].mean(axis=1), (.025, .975)) if paired else ("", "")
        calls = sum(r["calls"] for r in data)
        result.append({
            "condition": condition, "style": style, "n": n, "wins": int(wins.sum()),
            "win_rate": wins.mean(), "lo": lo, "hi": hi,
            "delta": diff.mean() if paired else "", "delta_lo": delta_lo, "delta_hi": delta_hi,
            "mean_score": mean(r["score"] for r in data),
            "mean_round_score": sum(r["score"] for r in data) / sum(r["rounds"] for r in data),
            "mean_turns": mean(r["turns"] for r in data),
            "calls": calls, "failure_rate": sum(r["failed"] for r in data) / max(1, calls),
            "forced": sum(r["forced"] for r in data),
            "unknown_calls": sum(r["unknown_calls"] for r in data),
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=600)
    parser.add_argument("--games", type=int, default=500)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=202611301)
    parser.add_argument("--output", type=Path, default=Path("cambio_arena_results"))
    parser.add_argument("--include-opening-aware", action="store_true",
                        help="Add public-knowledge variants to paired baseline and strong tables")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = Random(args.seed)
    styles = tuple(STYLES) if args.include_opening_aware else DEFAULT_STYLES
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        mixed, pairs = run_mixed(pool, args.blocks, rng)
        write_records(args.output / "mixed_games.csv", mixed)
        write_records(args.output / "matchups.csv", pairs)
        ranked = sorted(DEFAULT_STYLES,
                        key=lambda name: -sum(r["win"] for r in mixed if r["style"] == name))
        opt_in = ("opening_aware", "pass_only", "pass_aware") if args.include_opening_aware else ()
        selected = tuple(dict.fromkeys([*ranked[:5], *opt_in, "baseline", "evolved", "cautious"]))
        saved_seed = rng.getrandbits(63)
        from_baseline = run_fixed(pool, args.games, Random(saved_seed), styles,
                                  ("baseline",) * 3, "baseline table")
        write_records(args.output / "baseline_table_games.csv", from_baseline)
        strong = run_fixed(pool, args.games, Random(saved_seed), selected,
                           ("evolved", "repeat_evolved", "cautious"), "strong table")
        write_records(args.output / "strong_table_games.csv", strong)
        # Same play policies and fixtures with perfect placement, for a sensitivity check.
        perfect = run_fixed(pool, args.games, Random(saved_seed), selected,
                            ("evolved", "repeat_evolved", "cautious"), "perfect strong table", memory=False)
        write_records(args.output / "perfect_table_games.csv", perfect)
    write_records(args.output / "summary.csv", summaries(mixed + from_baseline + strong + perfect, args.seed))


if __name__ == "__main__":
    main()
