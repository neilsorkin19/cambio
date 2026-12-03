"""Information-set heuristics for four-player Cambio simulations."""

from dataclasses import dataclass, field
from functools import lru_cache

from cambio_engine import rank, value


VACANT = -1


@lru_cache(maxsize=16384)
def unknown_mean(seen):
    """Expected point value for a still-unidentified physical card."""
    remaining = 52 - len(seen)
    return (366 - sum(value(card) for card in seen)) / remaining if remaining else 366 / 52


@lru_cache(maxsize=16384)
def _pass_weighted_mean(seen, unmatched_ranks):
    """Expected value after softly down-weighting ranks passed on by a target."""
    unseen = (card for card in range(52) if card not in seen)
    weighted_value = 0.0
    total_weight = 0.0
    for card in unseen:
        weight = 0.35 if unmatched_ranks & (1 << rank(card)) else 1.0
        weighted_value += value(card) * weight
        total_weight += weight
    return weighted_value / total_weight if total_weight else unknown_mean(seen)


@dataclass(frozen=True)
class Policy:
    """A shared play policy with independently adjustable call criteria."""

    call_max: float = 9.0
    call_gap: float = 2.0
    call_min_turn: int = 6
    force_call_turn: int = 60
    name: str = "baseline"
    avoid_exposed_swaps: bool = field(default=False, kw_only=True)
    use_pass_evidence: bool = field(default=False, kw_only=True)

    def estimate(self, view, player):
        """Predict own or opponent score from public and privately observed slots."""
        return self._score(view, player, unknown_mean(view.seen))

    @staticmethod
    def _score(view, player, mean):
        return sum(
            mean if card is None else value(card)
            for card in view.hands[player]
            if card != VACANT
        )

    @staticmethod
    def _slots(view, player):
        return [
            (slot, card)
            for slot, card in enumerate(view.hands[player])
            if card != VACANT
        ]

    @staticmethod
    def _slot_value(card, mean):
        return mean if card is None else value(card)

    def _swap_target_exposure(self, view, owner, slot):
        """Prefer a card its owner has not seen, then fewer other observers."""
        if not self.avoid_exposed_swaps:
            return False, 0
        observers = getattr(view, "public_seen_by", ())
        try:
            rivals = observers[owner][slot] & ~(1 << view.player)
        except (IndexError, TypeError):
            return False, 0
        return bool(rivals & (1 << owner)), rivals.bit_count()

    def _swap_target_value(self, view, owner, slot, card, mean):
        """Estimate an unknown blind-swap target, optionally using pass evidence."""
        if card is not None or not self.use_pass_evidence:
            return self._slot_value(card, mean)

        evidence = getattr(view, "no_match_ranks", ())
        try:
            unmatched = evidence[owner][slot]
        except (IndexError, TypeError):
            return mean
        if not unmatched:
            return mean
        return _pass_weighted_mean(view.seen, unmatched)

    def _worst(self, view, player, mean):
        return max(
            self._slots(view, player),
            key=lambda item: (self._slot_value(item[1], mean), item[1] is None),
            default=None,
        )

    def _threat(self, view, player, mean):
        """Prefer targeting a caller and opponents with a low estimated total."""
        return (
            player != view.caller,
            view.cumulative[player] + self._score(view, player, mean),
            (player - view.player) % len(view.hands),
        )

    def _opponents(self, view, mean):
        return sorted(
            (player for player, out in enumerate(view.out) if not out and player != view.player),
            key=lambda player: self._threat(view, player, mean),
        )

    def draw(self, view):
        if view.top is None:
            return "deck"
        mean = unknown_mean(view.seen)
        worst = self._worst(view, view.player, mean)
        if worst is None:
            return "deck"
        gain = self._slot_value(worst[1], mean) - value(view.top)
        # Public replacements sacrifice surprise and make the known card grabbable.
        cutoff = 4.5 + (1.25 if worst[1] is None else 0)
        return "discard" if gain >= cutoff and value(view.top) <= 6 else "deck"

    def play(self, view, card):
        mean = unknown_mean(view.seen)
        worst = self._worst(view, view.player, mean)
        if worst is None:
            return None
        gain = self._slot_value(worst[1], mean) - value(card)
        if worst[1] is None:
            gain += 0.75  # Reduces the uncertainty in this player's set.
        discard_benefit = self._discard_benefit(view, card, mean, worst)
        return worst[0] if gain > max(0.0, discard_benefit) else None

    def discard_swap(self, view):
        """Choose a replacement slot after taking the public discard."""
        worst = self._worst(view, view.player, unknown_mean(view.seen))
        return worst[0] if worst is not None else None

    def _discard_benefit(self, view, drawn, mean, worst):
        player = view.player
        discard_rank = rank(drawn)
        matches = [
            value(card)
            for _, card in self._slots(view, player)
            if card is not None and rank(card) == discard_rank and value(card) > 0
        ]
        benefit = sum(matches)
        worst_points = self._slot_value(worst[1], mean)
        if any(
            card is not None and rank(card) == discard_rank
            for other in self._opponents(view, mean)
            for _, card in self._slots(view, other)
        ):
            # Can convert an opponent's known match into a high card transfer.
            benefit = max(benefit, max(0.0, worst_points) * 0.9)
        power = 0.0
        if 7 <= discard_rank <= 9 and any(card is None for _, card in self._slots(view, player)):
            power = 1.8
        elif discard_rank == 12 and self.power(view, drawn) is not None:
            power = 1.25
        elif discard_rank in (10, 11) or (discard_rank == 13 and value(drawn) > 0):
            power = self._swap_power_benefit(view, discard_rank, mean, worst_points, drawn)
        return benefit + power

    def _swap_power_benefit(self, view, discard_rank, mean, worst_points, drawn):
        action = self.power(view, drawn)
        if action is None:
            return 0.0
        if discard_rank in (10, 11):
            _, target, slot = action
            target_points = self._swap_target_value(
                view, target, slot, view.hands[target][slot], mean,
            )
            return max(0.0, worst_points - target_points)
        target, slot = action
        target_card = view.hands[target][slot]
        if target_card is not None:
            return max(0.0, worst_points - value(target_card))
        gains = [max(0.0, worst_points - value(card)) for card in range(52) if card not in view.seen]
        return (sum(gains) / len(gains) if gains else 0.0) + 1.25

    def power(self, view, card):
        card_rank = rank(card)
        mean = unknown_mean(view.seen)
        if 7 <= card_rank <= 9:
            return next((slot for slot, held in self._slots(view, view.player) if held is None), None)

        opponents = self._opponents(view, mean)
        if card_rank == 12:
            return next(
                ((player, slot) for player in opponents for slot, held in self._slots(view, player)
                 if held is None),
                None,
            )
        if card_rank not in (10, 11, 13) or (card_rank == 13 and value(card) < 0):
            return None

        worst = self._worst(view, view.player, mean)
        targets = [(player, slot, held) for player in opponents for slot, held in self._slots(view, player)]
        if not targets or worst is None:
            return None
        worst_points = self._slot_value(worst[1], mean)
        if card_rank in (10, 11):
            target, slot, held = min(
                targets,
                key=lambda row: (
                    self._swap_target_value(view, row[0], row[1], row[2], mean),
                    self._swap_target_exposure(view, row[0], row[1]),
                ),
            )
            target_value = self._swap_target_value(view, target, slot, held, mean)
            if worst_points > target_value:
                return worst[0], target, slot
            return None

        # A King can decline the exchange, so peeking at an unknown can have option value.
        known = [row for row in targets if row[2] is not None]
        unknown = next((row for row in targets if row[2] is None), None)
        if known:
            target, slot, held = min(known, key=lambda row: value(row[2]))
            gain = worst_points - value(held)
            if unknown is None or (value(held) <= 2 and gain > 0):
                return target, slot
        if unknown is not None:
            return unknown[0], unknown[1]
        return None

    def king_keep(self, view, card, target, slot):
        mean = unknown_mean(view.seen)
        worst = self._worst(view, view.player, mean)
        if worst is not None and self._slot_value(worst[1], mean) > value(card):
            return worst[0]
        return None

    def grab(self, view):
        if view.top is None or view.stack_owner is None:
            return None
        player = view.player
        owner = view.stack_owner
        mean = unknown_mean(view.seen)
        owner_worst = self._worst(view, owner, mean)
        if owner_worst is None:
            return None
        transfer_value = self._slot_value(owner_worst[1], mean)
        if owner != player and any(card is None for _, card in self._slots(view, owner)):
            # Budget for their ability to dump a high privately known card.
            transfer_value = max(transfer_value, min(15.0, mean + 2.5))
        top_rank = rank(view.top)
        options = []
        for slot, held in self._slots(view, player):
            if held is None or rank(held) != top_rank:
                continue
            penalty = transfer_value if owner != player and view.stack_count >= 2 else 0.0
            gain = value(held) - penalty
            if gain > 0:
                options.append((gain, player, slot))

        if owner == player and transfer_value > 0:
            for target in self._opponents(view, mean):
                for slot, held in self._slots(view, target):
                    if held is None or rank(held) != top_rank:
                        continue
                    # Value transferring a bad card and widening the score gap.
                    gain = transfer_value + 0.55 * (transfer_value - value(held))
                    if target == view.caller:
                        gain += 1.0
                    if gain > 0:
                        options.append((gain, target, slot))
        return max(options, key=lambda option: option[0])[1:] if options else None

    def gift(self, view, recipient):
        worst = self._worst(view, view.player, unknown_mean(view.seen))
        return worst[0] if worst is not None else None

    def call(self, view):
        if view.caller is not None or view.out[view.player]:
            return False
        if view.turn >= self.force_call_turn:
            return True
        if view.turn < self.call_min_turn:
            return False
        mean = unknown_mean(view.seen)
        own = self._score(view, view.player, mean)
        opposition = [
            self._score(view, p, mean) for p in range(len(view.hands)) if p != view.player
        ]
        return own <= self.call_max and min(opposition, default=own) - own >= self.call_gap


BASELINE = Policy()
EARLY = Policy(call_max=15, call_gap=0, call_min_turn=3, name="early")
CAUTIOUS = Policy(call_max=6, call_gap=4, call_min_turn=9, name="cautious")
SCORE_ONLY = Policy(call_max=9, call_gap=float("-inf"), name="score-only")
POLICIES = {policy.name: policy for policy in (BASELINE, EARLY, CAUTIOUS, SCORE_ONLY)}


def make_policy(name="baseline"):
    return POLICIES[name]


def call_estimates(view):
    """Return estimated own score, best opponent score, and own card count."""
    player = view.player
    own = BASELINE.estimate(view, player)
    opponents = (BASELINE.estimate(view, p) for p in range(len(view.hands)) if p != player)
    return own, min(opponents, default=own), len(BASELINE._slots(view, player))
