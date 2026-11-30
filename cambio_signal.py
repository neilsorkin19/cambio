"""Paired opener-Cambio counterfactuals given two peeked red Kings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass, replace
import json
from pathlib import Path
from random import Random

import numpy as np

from cambio_engine import Round, View, card_name, rank, value
from cambio_policy import BASELINE, Policy, VACANT, unknown_mean

RED_KINGS = (48, 49)
SCENARIOS = ("wait", "call_baseline", "call_strong_hand", "call_known_rule")


class ConditionedDeck:
    """Shuffle uniformly conditional on both starter peeked cards being red Kings."""

    def __init__(self, rng, starter):
        self.rng = rng
        self.starter = starter
        self.first_shuffle = True

    def shuffle(self, cards):
        self.rng.shuffle(cards)
        if not self.first_shuffle:
            return
        self.first_shuffle = False
        reds = [card for card in cards if card in RED_KINGS]
        cards[:] = [card for card in cards if card not in RED_KINGS]
        position = 50 - 4 * self.starter
        cards[position:position] = reds


@dataclass(frozen=True)
class SignalView(View):
    suspected: frozenset = frozenset()


class SignalRound(Round):
    """Track the inferred positions through publicly visible physical moves."""

    def __init__(self, *args, **kwargs):
        self.suspected = set()
        self.removed_suspect = False
        super().__init__(*args, **kwargs)

    def declare(self, player):
        super().declare(player)
        if self.turn == 1:
            # This is a publicly inferred type, independent of the true cards.
            self.suspected.update(((player, 0), (player, 1)))

    def view(self, player):
        return SignalView(**vars(super().view(player)), suspected=frozenset(self.suspected))

    def log(self, event, **data):
        if event == "replace":
            self.suspected.discard((data["player"], data["slot"]))
        super().log(event, **data)

    def swap(self, player, own_slot, target, target_slot):
        source, destination = (player, own_slot), (target, target_slot)
        old = self.suspected.copy()
        self.suspected.difference_update((source, destination))
        if source in old:
            self.suspected.add(destination)
        if destination in old:
            self.suspected.add(source)
        super().swap(player, own_slot, target, target_slot)

    def grabbing(self, player, target, slot, cue):
        self.removed_suspect = False
        return super().grabbing(player, target, slot, cue)

    def remove(self, owner, slot):
        position = (owner, slot)
        self.removed_suspect = position in self.suspected
        self.suspected.discard(position)
        return super().remove(owner, slot)

    def add_penalty(self, owner, card, observers=()):
        slot = super().add_penalty(owner, card, observers)
        if self.removed_suspect:
            self.suspected.add((owner, slot))
        self.removed_suspect = False
        return slot

    def take_turn(self, player):
        super().take_turn(player)
        if self.turn == 1:
            self.opening_actual = sum(value(card) for card in self.hands[player] if card != VACANT)
            self.opening_estimate = BASELINE.estimate(self.view(player), player)
            self.opening_count = sum(card != VACANT for card in self.hands[player])
            self.kings_kept = sum(card in RED_KINGS for card in self.hands[player])


@dataclass(frozen=True)
class EarlyCaller(Policy):
    def call(self, view):
        if view.turn == 1 and view.dealer == view.player:
            return all(card in RED_KINGS for card in view.hands[view.player][:2])
        return super().call(view)


@dataclass(frozen=True)
class Inference(Policy):
    knows_slots: bool = False

    @staticmethod
    def _signal(view):
        return bool(view.suspected) and view.caller is not None and view.caller != view.player

    def _read(self, view):
        if not self.knows_slots or not self._signal(view):
            return view
        hands = tuple(
            tuple(
                RED_KINGS[0] if held is None and (player, slot) in view.suspected else held
                for slot, held in enumerate(hand)
            )
            for player, hand in enumerate(view.hands)
        )
        # Value and rank are inferred. The suit and unseen-set accounting are unchanged.
        return replace(view, hands=hands)

    def _generic_slot_value(self, view, owner, held, mean):
        if held is None and owner == view.caller and self._signal(view) and not self.knows_slots:
            return min(3.5, mean)
        return self._slot_value(held, mean)

    def draw(self, view):
        return super().draw(self._read(view))

    def discard_swap(self, view):
        return super().discard_swap(self._read(view))

    def play(self, view, card):
        return super().play(self._read(view), card)

    def _swap_power_benefit(self, view, discard_rank, mean, worst_points, drawn):
        if discard_rank not in (10, 11) or self.knows_slots or not self._signal(view):
            return super()._swap_power_benefit(view, discard_rank, mean, worst_points, drawn)
        action = self.power(view, drawn)
        if action is None:
            return 0.0
        _, target, slot = action
        held = view.hands[target][slot]
        return max(0.0, worst_points - self._generic_slot_value(view, target, held, mean))

    def power(self, view, card):
        inferred = self._read(view)
        if rank(card) not in (10, 11) or self.knows_slots or not self._signal(view):
            return super().power(inferred, card)
        mean = unknown_mean(view.seen)
        worst = self._worst(view, view.player, mean)
        options = [
            (self._generic_slot_value(view, opponent, held, mean), opponent, slot)
            for opponent in self._opponents(view, mean)
            for slot, held in self._slots(view, opponent)
        ]
        if not options or worst is None:
            return None
        target_value, target, slot = min(options, key=lambda row: row[0])
        return (worst[0], target, slot) if self._slot_value(worst[1], mean) > target_value else None

    def king_keep(self, view, card, target, slot):
        return super().king_keep(self._read(view), card, target, slot)

    def grab(self, view):
        return super().grab(self._read(view))

    def gift(self, view, recipient):
        return super().gift(self._read(view), recipient)


def run_game(seed, scenario, trace=False):
    rng = Random(seed)
    focal = rng.randrange(4)
    decks = ConditionedDeck(rng, focal)
    races = Random(seed ^ 0xCA6B10)
    policies = [BASELINE] * 4
    if scenario == "call_strong_hand":
        policies = [Inference()] * 4
    elif scenario == "call_known_rule":
        policies = [Inference(knows_slots=True)] * 4
    policies[focal] = BASELINE if scenario == "wait" else EarlyCaller()
    totals = [0] * 4
    first = SignalRound(policies, decks, races, totals, focal, False, trace)
    result = first.run(400)
    assert set(result["opening"][focal]) == set(RED_KINGS)
    calls = [call for call in result["calls"] if call["player"] == focal]
    immediate_status = next((call["status"] for call in calls if call["turn"] == 1), "wait")
    lowest_rival = min(score for seat, score in enumerate(result["scores"]) if seat != focal)
    totals = result["scores"].copy()
    next_starter = (focal + 1) % 4
    tiebreak = False
    rounds = 1
    for _ in range(100):
        if tiebreak or max(totals) >= 100:
            if totals.count(min(totals)) == 1:
                break
            tiebreak = True
        later = Round([BASELINE] * 4, decks, races, totals, next_starter, tiebreak, False).run(400)
        totals = [before + score for before, score in zip(totals, later["scores"])]
        next_starter = (next_starter + 1) % 4
        rounds += 1
    else:
        raise RuntimeError(f"Game {seed} did not finish")
    info = {
        "seed": seed, "scenario": scenario, "seat": focal,
        "initial_actual": sum(map(value, result["opening_hands"][focal])),
        "opening_actual": first.opening_actual, "opening_estimate": first.opening_estimate,
        "opening_slots": first.opening_count, "opening_red_kings": first.kings_kept,
        "raw_score": result["raw_scores"][focal], "score": result["scores"][focal],
        "rival_min": lowest_rival, "margin": lowest_rival - result["scores"][focal],
        "rival_mean": sum(score for seat, score in enumerate(result["scores"]) if seat != focal) / 3,
        "lowest": int(result["scores"][focal] == min(result["scores"])),
        "sole_lowest": int(result["scores"][focal] < lowest_rival),
        "first_call": immediate_status, "caller": result["caller"], "turns": result["turns"],
        "game_win": int(totals[focal] == min(totals)), "game_total": totals[focal], "rounds": rounds,
        "blind_swaps": result["counts"].get("blind_swap", 0),
        "king_swaps": result["counts"].get("king_exchange", 0),
        "stack_penalties": result["counts"].get("stack_penalty", 0),
        "wrong_grabs": result["counts"].get("wrong_grab", 0),
    }
    return (info, result) if trace else info


def run_seed(seed):
    samples = [run_game(seed, scenario) for scenario in SCENARIOS]
    assert len({(r["initial_actual"], r["opening_actual"], r["opening_estimate"], r["opening_slots"]) for r in samples}) == 1
    return samples


def interval(values, rng):
    indices = rng.integers(0, len(values), size=(2500, len(values)))
    lo, hi = np.quantile(values[indices].mean(axis=1), (0.025, 0.975))
    return [round(float(lo), 5), round(float(hi), 5)]


def grouped_summary(results):
    data = {name: [entry for entry in results if entry["scenario"] == name] for name in SCENARIOS}
    groups = {
        "all": lambda row: True,
        "estimated_6_or_lower": lambda row: row["opening_estimate"] <= 6,
        "estimated_over_6_through_9": lambda row: 6 < row["opening_estimate"] <= 9,
        "estimated_over_9": lambda row: row["opening_estimate"] > 9,
    }
    summary = {}
    for group, criterion in groups.items():
        rng = np.random.default_rng(5522)
        filtered = {name: [row for row in rows if criterion(row)] for name, rows in data.items()}
        summary[group] = {}
        if not filtered["wait"]:
            continue
        for name, rows in filtered.items():
            metrics = {
                k: round(float(np.mean([row[k] for row in rows])), 5)
                for k in (
                    "initial_actual", "opening_actual", "opening_estimate", "opening_red_kings",
                    "raw_score", "score", "lowest", "sole_lowest", "margin", "rival_mean",
                    "game_win", "game_total", "turns", "blind_swaps", "king_swaps", "stack_penalties", "wrong_grabs"
                )
            }
            metrics["n"] = len(rows)
            metrics["opening_actual_sd"] = round(float(np.std([r["opening_actual"] for r in rows])), 5)
            for status in ("success", "fail", "canceled"):
                metrics["immediate_" + status] = sum(r["first_call"] == status for r in rows)
            if name != "wait":
                delta = {
                    column: np.array([row[column] - base[column] for row, base in zip(rows, filtered["wait"])])
                    for column in ("score", "margin", "game_win", "game_total")
                }
                for column, pairs in delta.items():
                    metrics[column + "_vs_wait"] = round(float(pairs.mean()), 5)
                    metrics[column + "_vs_wait_ci"] = interval(pairs, rng)
            summary[group][name] = metrics
        for name in SCENARIOS[2:]:
            for column in ("score", "margin", "game_win", "game_total"):
                pairs = np.array([row[column] - ref[column] for row, ref in zip(filtered[name], filtered["call_baseline"])])
                summary[group][name][column + "_vs_call_baseline"] = round(float(pairs.mean()), 5)
                summary[group][name][column + "_vs_call_baseline_ci"] = interval(pairs, rng)
    return summary


def trace_examples(results):
    by_seed = {}
    for line in results:
        by_seed.setdefault(line["seed"], {})[line["scenario"]] = line
    both = list(by_seed.values())
    cases = {
        "ordinary_success_smart_failure": lambda rows: rows["call_baseline"]["first_call"] == "success"
        and rows["call_known_rule"]["first_call"] == "fail",
        "call_helps_even_with_signal": lambda rows: rows["call_known_rule"]["first_call"] == "success"
        and rows["call_known_rule"]["margin"] - rows["wait"]["margin"] >= 12,
        "opening_estimate_low": lambda rows: rows["wait"]["opening_estimate"] <= 6,
    }
    traces = {}
    for name, criterion in cases.items():
        case = next((item for item in both if criterion(item)), None)
        if case:
            seed = case["wait"]["seed"]
            traces[name] = {
                scenario: run_game(seed, scenario, trace=True)
                for scenario in ("wait", "call_baseline", "call_known_rule")
            }
    return traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=15333)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("cambio_signal_results"))
    options = parser.parse_args()
    if options.samples < 1:
        parser.error("sample count must be positive")
    options.output.mkdir(parents=True, exist_ok=True)
    rng = Random(options.seed)
    seeds = [rng.getrandbits(63) for _ in range(options.samples)]
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        results = []
        for index, sample in enumerate(pool.map(run_seed, seeds, chunksize=8), start=1):
            results.extend(sample)
            if index % 300 == 0:
                print(f"Completed {index}/{len(seeds)} conditional deals", flush=True)
    with (options.output / "signal_games.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    summaries = grouped_summary(results)
    (options.output / "signal_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    examples = trace_examples(results)
    (options.output / "signal_traces.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")
    for group, chunk in summaries.items():
        print(group, {name: {k: row[k] for k in ("n", "score", "margin", "game_win", "immediate_fail")}
                      for name, row in chunk.items()})


if __name__ == "__main__":
    main()
