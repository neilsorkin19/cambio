"""Counterfactual round replays for three table-visible Cambio decisions."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from pathlib import Path
from random import Random
import statistics

import numpy as np

from cambio_engine import Round, card_name, rank, value
from cambio_policy import BASELINE, VACANT, unknown_mean

TACTICS = {
    "red_king_pickup": ("Take the public red King", "Draw from the deck"),
    "peek_or_dump": ("Play 7–9 for the peek", "Replace the known high card"),
    "late_match": ("Attempt the match", "Pass on this match"),
}


@dataclass
class Opportunity:
    tactic: str
    player: int
    turn: int
    card: int
    slot: int = -1
    other: int = -1
    stack_count: int = 0
    estimate: float = 0.0
    seen_gift: bool = False
    another_king: bool = False


class StudyPolicy:
    """Delegate every choice to baseline except one prescribed tactic."""

    def __init__(self, discovery=None, opportunity=None, action=None):
        self.discovery = discovery
        self.opportunity = opportunity
        self.action = action
        self.triggered = False

    def __getattr__(self, name):
        return getattr(BASELINE, name)

    def at(self, name, view):
        op = self.opportunity
        return op is not None and op.tactic == name and op.turn == view.turn and op.player == view.player

    def draw(self, view):
        if self.at("red_king_pickup", view):
            self.triggered = True
            return "discard" if self.action == "a" else "deck"
        if self.discovery is not None and view.top is not None and value(view.top) == -1:
            mean = unknown_mean(view.seen)
            worst = BASELINE._worst(view, view.player, mean)
            if worst is not None and BASELINE._slot_value(worst[1], mean) >= 4:
                other_king = any(
                    card is not None and card != VACANT and rank(card) == 13
                    for card in view.hands[view.player]
                )
                self.discovery.setdefault("red_king_pickup", Opportunity(
                    "red_king_pickup", view.player, view.turn, view.top, slot=worst[0],
                    estimate=BASELINE._slot_value(worst[1], mean), another_king=other_king,
                ))
        return BASELINE.draw(view)

    def play(self, view, card):
        if self.at("peek_or_dump", view):
            self.triggered = True
            return None if self.action == "a" else self.opportunity.slot
        if self.discovery is not None and 7 <= rank(card) <= 9:
            slots = BASELINE._slots(view, view.player)
            high = [(s, value(c)) for s, c in slots if c is not None and value(c) >= 12]
            own_match = any(c is not None and rank(c) == rank(card) for _, c in slots)
            if high and any(c is None for _, c in slots) and not own_match:
                slot, high_score = max(high, key=lambda pair: pair[1])
                self.discovery.setdefault("peek_or_dump", Opportunity(
                    "peek_or_dump", view.player, view.turn, card,
                    slot=slot, estimate=high_score,
                ))
        return BASELINE.play(view, card)

    def grab(self, view):
        op = self.opportunity
        if self.at("late_match", view) and view.stack_count >= 2:
            slots = BASELINE._slots(view, view.player)
            eligible = any(s == op.slot and c == op.card for s, c in slots)
            if eligible:
                self.triggered = True
                if self.action == "a":
                    return view.player, op.slot
                current = BASELINE.grab(view)
                return None if current == (view.player, op.slot) else current
        if self.discovery is not None and view.stack_count >= 2 and view.stack_owner != view.player:
            owner = BASELINE._slots(view, view.stack_owner)
            matching = [(s, c) for s, c in BASELINE._slots(view, view.player)
                        if c is not None and value(c) > 0 and rank(c) == rank(view.top)]
            if owner and matching:
                slot, card = max(matching, key=lambda pair: value(pair[1]))
                mean = unknown_mean(view.seen)
                gift_seen = all(c is not None for _, c in owner)
                estimate = max(BASELINE._slot_value(c, mean) for _, c in owner)
                if not gift_seen:
                    estimate = max(estimate, min(15.0, mean + 2.5))
                self.discovery.setdefault("late_match", Opportunity(
                    "late_match", view.player, view.turn, card, slot=slot,
                    other=view.stack_owner, stack_count=view.stack_count,
                    estimate=estimate, seen_gift=gift_seen,
                ))
        return BASELINE.grab(view)


def simulate(seed, policy, trace=False):
    decks = Random(seed)
    starter = decks.randrange(4)
    return Round([policy]*4, decks, Random(seed ^ 0xCA6B10), (0,)*4,
                 starter, False, trace).run(400)


def round_outcome(result, op):
    score = result["scores"][op.player]
    raw = result["raw_scores"][op.player]
    rival = min(s for i, s in enumerate(result["scores"]) if i != op.player)
    used = False
    lost_red_king = False
    actual_gift = None
    for i, event in enumerate(result["trace"]):
        if op.tactic == "red_king_pickup" and event["turn"] >= op.turn:
            if event["event"] == "draw" and event["turn"] == op.turn and event["source"] == "discard":
                used = True
            if event["event"] == "match" and event["target"] == op.player and event["card"] == op.card:
                lost_red_king = True
        elif op.tactic == "peek_or_dump" and event["turn"] == op.turn and event["event"] == "own_peek":
            used = True
        elif op.tactic == "late_match" and event["turn"] == op.turn and event["event"] == "match":
            if event["player"] == op.player and event["card"] == op.card:
                used = True
                following = result["trace"][i+1:i+2]
                if following and following[0]["event"] == "stack_penalty":
                    actual_gift = value(following[0]["card"])
    return {
        "score": score, "raw": raw, "margin": score-rival, "lowest": int(score <= rival),
        "action_executed": int(used), "lost_red_king": int(lost_red_king),
        "gift_value": actual_gift,
    }


def work(seed):
    prospects = {}
    simulate(seed, StudyPolicy(discovery=prospects))
    rows = []
    for op in prospects.values():
        results = []
        for branch in ("a", "b"):
            replay = StudyPolicy(opportunity=op, action=branch)
            result = simulate(seed, replay, trace=True)
            if not replay.triggered:
                raise RuntimeError(f"Could not replay opportunity {op}")
            results.append(round_outcome(result, op))
        rows.append({
            "tactic": op.tactic, "seed": seed, "turn": op.turn, "player": op.player,
            "card": card_name(op.card), "value": value(op.card), "slot": op.slot,
            "stack_owner": op.other, "observed_stack_count": op.stack_count,
            "pre_action_estimate": op.estimate, "gift_seen": int(op.seen_gift),
            "another_king": int(op.another_king),
            **{f"{key}_{branch}": item for branch, result in zip(("a", "b"), results)
               for key, item in result.items()},
        })
    return rows


def add_summary(output, rows, subset, n_total, rng):
    n = len(rows)
    if n == 0:
        return
    tactic = rows[0]["tactic"]
    line = {
        "tactic": tactic, "subset": subset, "n": n, "opportunity_rate": n/n_total,
        "option_a": TACTICS[tactic][0], "option_b": TACTICS[tactic][1],
    }
    indices = rng.integers(0, n, size=(2000,n))
    for key in ("score", "raw", "margin", "lowest"):
        a = np.array([row[f"{key}_a"] for row in rows], dtype=float)
        b = np.array([row[f"{key}_b"] for row in rows], dtype=float)
        delta = a - b
        low, high = np.quantile(delta[indices].mean(axis=1), (0.025, 0.975))
        line.update({
            f"{key}_a": a.mean(), f"{key}_b": b.mean(), f"{key}_delta": delta.mean(),
            f"{key}_low": low, f"{key}_high": high,
        })
    for key in ("action_executed", "lost_red_king"):
        for branch in ("a", "b"):
            line[f"{key}_{branch}"] = statistics.mean(r[f"{key}_{branch}"] for r in rows)
    gifts = [r["gift_value_a"] for r in rows if r["gift_value_a"] is not None]
    line["mean_realized_gift"] = statistics.mean(gifts) if gifts else ""
    output.append(line)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize_peek_timing(rows, n_total, rng):
    output = []
    for first, last in ((1, 4), (5, 8), (9, 400)):
        group = [r for r in rows if first <= r["turn"] <= last]
        add_summary(output, group, f"turns_{first}_{last}", n_total, rng)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7901281)
    parser.add_argument("--output", type=Path, default=Path("cambio_tactics_results"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    random = Random(args.seed)
    rng = np.random.default_rng(args.seed)
    seeds = [random.getrandbits(63) for _ in range(args.rounds)]
    grouped = defaultdict(list)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for trials in pool.map(work, seeds, chunksize=60):
            for trial in trials:
                grouped[trial["tactic"]].append(trial)
    overall = []
    final = [row for tactic in TACTICS for row in grouped[tactic]]
    for tactic in TACTICS:
        rows = grouped[tactic]
        add_summary(overall, rows, "all", args.rounds, rng)
        if tactic == "red_king_pickup":
            add_summary(overall, [r for r in rows if r["pre_action_estimate"] >= 12], "replace_12_plus", args.rounds, rng)
            add_summary(overall, [r for r in rows if r["pre_action_estimate"] < 12], "replace_under_12", args.rounds, rng)
        elif tactic == "peek_or_dump":
            add_summary(overall, [r for r in rows if r["pre_action_estimate"] == 20], "replace_black_king", args.rounds, rng)
            add_summary(overall, [r for r in rows if r["pre_action_estimate"] < 20], "replace_jack_or_queen", args.rounds, rng)
        else:
            for label, condition in [
                ("estimated_gift_less_than_half", lambda v,g: 2*g < v),
                ("estimated_gift_half_to_less_than_card", lambda v,g: g < v <= 2*g),
                ("estimated_gift_no_personal_gain", lambda v,g: v <= g),
            ]:
                group = [r for r in rows if condition(r["value"], r["pre_action_estimate"])]
                add_summary(overall, group, label, args.rounds, rng)
            add_summary(overall, [r for r in rows if r["gift_seen"]], "all_owner_cards_known", args.rounds, rng)
    write_csv(args.output/"results.csv", final)
    write_csv(args.output/"summary.csv", overall)
    timing = summarize_peek_timing(grouped["peek_or_dump"], args.rounds,
                                   np.random.default_rng(args.seed ^ 0x9E37))
    write_csv(args.output/"peek_by_turn.csv", timing)
    for r in overall:
        print(r["tactic"],r["subset"],r["n"],
              "score delta",round(r["score_delta"],3),
              "margin delta",round(r["margin_delta"],3),
              "lowest delta",round(r["lowest_delta"],4))


if __name__ == "__main__":
    main()
