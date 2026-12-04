"""Budgeted common-world action search for Cambio's local decisions.

The policy evaluates observable alternatives on determinized copies produced
by ``sample_round``. Candidate actions for a given decision use identical
sample seeds, reducing noise in their comparison. This is a one-step
match-win approximation: after applying the candidate, it scores the current
hands plus cumulative totals with a soft lowest-total forecast. It does not
roll out the remainder of the match, so tournament evaluation remains the
measure of playing strength.
"""

from __future__ import annotations

from math import exp
from random import Random

from cambio_az_belief import sample_round
from cambio_engine import N_PLAYERS, VACANT, rank, value
from cambio_neural import TEACHER


def _active_slots(view, player):
    return [(i, card) for i, card in enumerate(view.hands[player]) if card != VACANT]


def _forecast(state, seat):
    """Soft probability of finishing lowest, reflecting match-level totals."""
    hands = [sum(value(card) for card in hand if card != VACANT) for hand in state.hands]
    if state.caller is not None and hands[state.caller] > min(hands):
        hands[state.caller] += 10
    totals = [a + b for a, b in zip(state.cumulative, hands)]
    if (state.tiebreak or max(totals) >= 100) and totals.count(min(totals)) == 1:
        return float(totals[seat] == min(totals))
    spread = 6.0 * max(1.0, (100 - max(totals)) / 15.0) ** 0.5
    weights = [exp(-min(80.0, (score-min(totals))/spread)) for score in totals]
    return weights[seat] / sum(weights)


class _RolloutPolicy:
    """Existing play policy used for side effects during candidate evaluation."""

    def __getattr__(self, name):
        return getattr(TEACHER, name)


_ROLLOUT = _RolloutPolicy()


class WideSearchPolicy:
    """Search replacements, powers, and reactions under an evaluation cap.

    Args:
        budget: Maximum candidate-world evaluations per decision.
        mode: ``"wide"`` considers more candidates, up to the budget.
            ``"narrow"`` compares at most two choices and spends more of the
            budget on repeated samples of each.
        seed: Per-policy seed for deterministic common-world sampling.
        intentional_wrong: Include wrong-rank grabs among reaction candidates.
        known_matches_only: Restrict grabs to cards remembered to match.
    """

    def __init__(self, budget=32, mode="wide", seed=0, intentional_wrong=True,
                 search_draw=True, search_replacements=True, search_powers=True,
                 search_reactions=True, known_matches_only=False):
        if budget < 2:
            raise ValueError("budget must be at least 2 to compare alternatives")
        if mode not in ("wide", "narrow"):
            raise ValueError("mode must be 'wide' or 'narrow'")
        self.budget = int(budget)
        self.mode = mode
        self.rng = Random(seed)
        self.intentional_wrong = bool(intentional_wrong)
        self.known_matches_only = bool(known_matches_only)
        self.search_draw = bool(search_draw)
        self.search_replacements = bool(search_replacements)
        self.search_powers = bool(search_powers)
        self.search_reactions = bool(search_reactions)
        self.state = None
        self.seat = None
        self.stats = {"decisions": 0, "evaluations": 0, "actions": 0,
                      "reaction_decisions": 0, "power_decisions": 0,
                      "phase_evaluations": {}, "phase_decisions": {}}

    def bind(self, state, seat):
        """Bind to the current round; called by a round factory when supported."""
        self.state, self.seat = state, seat

    def __getattr__(self, name):
        return getattr(TEACHER, name)

    def _seat(self, view):
        return view.player if self.seat is None else self.seat

    def _candidate_set(self, candidates, teacher_action):
        candidates = list(dict.fromkeys(candidates))
        if not candidates:
            return [teacher_action]
        if self.mode == "narrow":
            # Narrow controls retain the conventional binary choice where one
            # exists; they are budget-matched by spending all evaluations on
            # these one or two actions.
            if candidates[0] == "deck" or "discard" in candidates:
                return candidates
            if teacher_action is None and None in candidates:
                preferred = [None]
            elif None in candidates:
                preferred = [None, teacher_action]
            else:
                preferred = [teacher_action]
            return list(dict.fromkeys(action for action in preferred if action in candidates)) or [candidates[0]]
        if len(candidates) > self.budget:
            # Keep the baseline and pass/no-op choices, then take an evenly
            # spaced subset so the requested budget is a hard upper bound.
            pinned = [x for x in (None, teacher_action) if x in candidates]
            remaining = [x for x in candidates if x not in pinned]
            slots = max(0, self.budget - len(pinned))
            if slots:
                picks = [remaining[min(len(remaining)-1, (i * len(remaining)) // slots)]
                         for i in range(slots)]
            else:
                picks = []
            candidates = list(dict.fromkeys(pinned + picks))[:self.budget]
        return candidates

    def _search(self, view, candidates, teacher_action, *, drawn=None, apply_kind,
                context=None):
        if self.state is None:
            return (0, [teacher_action])
        seat = self._seat(view)
        actions = self._candidate_set(candidates, teacher_action)
        worlds_per_action = max(1, self.budget // len(actions))
        samples = [self.rng.getrandbits(64) for _ in range(worlds_per_action)]
        totals = [0.0] * len(actions)
        for sample_seed in samples:
            for index, action in enumerate(actions):
                world = sample_round(self.state, seat, Random(sample_seed), drawn=drawn)
                world.policies = [_ROLLOUT] * N_PLAYERS
                self._apply(world, seat, action, apply_kind, drawn, context)
                score = _forecast(world, seat)
                if getattr(world, "_wide_information_bonus", 0.0):
                    score = min(1.0, score + world._wide_information_bonus)
                totals[index] += score
                self.stats["evaluations"] += 1
        self.stats["decisions"] += 1
        self.stats["actions"] += len(actions)
        self.stats["phase_evaluations"][apply_kind] = (
            self.stats["phase_evaluations"].get(apply_kind, 0) + len(actions) * worlds_per_action
        )
        self.stats["phase_decisions"][apply_kind] = (
            self.stats["phase_decisions"].get(apply_kind, 0) + 1
        )
        return max(range(len(actions)), key=lambda i: totals[i] / worlds_per_action), actions

    @staticmethod
    def _apply(world, seat, action, kind, drawn, context):
        if kind == "draw":
            card, take_discard = world.draw_card(seat, action)
            view = world.view(seat)
            slot = TEACHER.discard_swap(view) if take_discard else TEACHER.play(view, card)
            world.finish_turn(seat, card, take_discard, slot)
        elif kind == "replace":
            world.finish_turn(seat, drawn, False, action)
        elif kind == "discard_swap":
            world.finish_turn(seat, drawn, True, action)
        elif kind == "power":
            card = context["card"]
            world.policies[seat] = _ForcedPower(action)
            world.use_power(seat, card)
            if (action is not None and 7 <= rank(card) <= 9
                    and action in context["unknown_own_slots"]):
                target_card = world.hands[seat][action]
                unseen = [value(c) for c in range(52) if c not in world.view(seat).seen]
                mean = sum(unseen) / len(unseen) if unseen else 0.0
                # A private reveal is valuable when it separates this slot
                # from the unknown-card estimate and can guide later swaps.
                world._wide_information_bonus = min(0.04, abs(value(target_card)-mean) / 1000)
            elif (action is not None and rank(card) == 12
                  and action[1] in context["unknown_target_slots"].get(action[0], ())):
                target, slot = action
                target_card = world.hands[target][slot]
                if rank(target_card) == 12:
                    # Timed reaction tables expose the successful Queen peek
                    # on the following tick; model that immediate match here.
                    world.grabbing(seat, target, slot, cue="wide_queen_peek")
                else:
                    world._wide_information_bonus = min(0.02, value(target_card) / 1000)
        elif kind == "king_keep":
            if action is not None:
                target, slot = context["target"], context["slot"]
                world.swap(seat, action, target, slot)
        elif kind == "reaction":
            if action is not None:
                target, slot = action
                world.grabbing(seat, target, slot, cue="wide_search")

    def draw(self, view):
        if view.top is None:
            return "deck"
        teacher = TEACHER.draw(view)
        if not self.search_draw:
            return teacher
        result = self._search(view, ("deck", "discard"), teacher, apply_kind="draw")
        return result[1][result[0]]

    def play(self, view, card):
        rows = _active_slots(view, view.player)
        if not rows:
            return None
        teacher = TEACHER.play(view, card)
        if not self.search_replacements:
            return teacher
        actions = [None] + [slot for slot, _ in rows]
        if self.mode == "narrow" and teacher is None:
            # Control arm compares discarding the draw with replacing the
            # teacher's worst current slot.
            teacher = TEACHER.discard_swap(view)
        drawn = card
        result = self._search(view, actions, teacher, drawn=drawn, apply_kind="replace")
        return result[1][result[0]]

    def discard_swap(self, view):
        rows = _active_slots(view, view.player)
        if not rows:
            return None
        teacher = TEACHER.discard_swap(view)
        if not self.search_replacements:
            return teacher
        drawn = getattr(self.state, "current_drawn", None)
        if drawn is None:
            return teacher
        result = self._search(view, [slot for slot, _ in rows], teacher,
                              drawn=drawn, apply_kind="discard_swap")
        return result[1][result[0]]

    def power(self, view, card):
        number = rank(card)
        if 7 <= number <= 9:
            candidates = [slot for slot, _ in _active_slots(view, view.player)]
        elif number in (10, 11):
            candidates = [(own, target, slot)
                          for own, _ in _active_slots(view, view.player)
                          for target in range(N_PLAYERS) if target != view.player and not view.out[target]
                          for slot, _ in _active_slots(view, target)]
        elif number in (12, 13) and value(card) != -1:
            candidates = [(target, slot) for target in range(N_PLAYERS)
                          if target != view.player and not view.out[target]
                          for slot, _ in _active_slots(view, target)]
        else:
            return None
        candidates = [None] + candidates
        teacher = TEACHER.power(view, card)
        if not self.search_powers:
            return teacher
        context = {
            "card": card,
            "unknown_own_slots": {slot for slot, held in _active_slots(view, view.player)
                                  if held is None},
            "unknown_target_slots": {
                target: {slot for slot, held in _active_slots(view, target) if held is None}
                for target in range(N_PLAYERS)
            },
        }
        result = self._search(view, candidates, teacher, apply_kind="power", context=context)
        self.stats["power_decisions"] += 1
        return result[1][result[0]]

    def react(self, view, context):
        legal = list(context.get("legal_targets", ()))
        candidates = [None] + legal
        teacher = TEACHER.grab(view)
        if not self.search_reactions:
            return teacher if teacher in legal else None
        if self.known_matches_only or not self.intentional_wrong:
            top_rank = context.get("top_rank")
            candidates = [None]
            for action in legal:
                target, slot = action
                held = view.hands[target][slot]
                if (held is None and not self.known_matches_only
                        or held is not None and rank(held) == top_rank):
                    candidates.append(action)
        if teacher not in candidates:
            teacher = None
        self.stats["reaction_decisions"] += 1
        result = self._search(view, candidates, teacher, apply_kind="reaction", context=context)
        return result[1][result[0]]

    def king_keep(self, view, card, target, slot):
        teacher = TEACHER.king_keep(view, card, target, slot)
        if not self.search_powers:
            return teacher
        # The target slot is already revealed in view, so sample_round fixes
        # that identity while varying all remaining hidden cards.
        candidates = [None] + [s for s, _ in _active_slots(view, view.player)]
        context = {"target": target, "slot": slot}
        result = self._search(view, candidates, teacher, apply_kind="king_keep", context=context)
        return result[1][result[0]]


class _ForcedPower:
    def __init__(self, action):
        self.action = action

    def power(self, view, card):
        return self.action

    def __getattr__(self, name):
        return getattr(TEACHER, name)
