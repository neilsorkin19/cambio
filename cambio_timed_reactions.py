"""Fixed-slot reaction windows for timed Cambio experiments.

Each reaction tick is a fresh contest: every live policy may pass or nominate
one occupied card, the earliest physical arrival resolves, then the table is
re-evaluated for the next tick. Passing never spends a player's later chance.
"""

from random import Random

from cambio_engine import N_PLAYERS, VACANT, rank, value
from cambio_neural import TABLES, TimedRound


class TimedReactionRound(TimedRound):
    """A physically timed round with a finite number of shared contests."""

    def configure(self, table=None, memory_rng=None, timing_rng=None, slots=4):
        self.slots = _validate_slots(slots)
        if memory_rng is None:
            memory_rng = [Random(0) for _ in range(N_PLAYERS)]
        return super().configure(table or TABLES["physical"], memory_rng, timing_rng or Random(0))

    def _gift_available(self, player, target):
        owner = self.stack_owner
        if owner is None:
            return True
        needs_gift = player != target or (target != owner and self.stack_count >= 2)
        if not needs_gift:
            return True
        owner_cards = sum(card != VACANT for card in self.hands[owner])
        return owner_cards > int(target == owner)

    def _legal_targets(self, player, suppressed):
        top_rank = rank(self.discards[-1]) if self.discards else None
        targets = []
        for owner, hand in enumerate(self.hands):
            if self.out[owner]:
                continue
            for slot, card in enumerate(hand):
                if card == VACANT or not self._gift_available(player, owner):
                    continue
                if (player, owner, slot, top_rank) not in suppressed:
                    targets.append((owner, slot))
        return tuple(targets)

    def _propose(self, player, active_player, slot_index, suppressed):
        policy = self.policies[player]
        legal = self._legal_targets(player, suppressed)
        context = {
            "phase": "reaction",
            "slot_index": slot_index,
            "slots_total": self.slots,
            "actor": player,
            "active_player": active_player,
            "top_rank": rank(self.discards[-1]) if self.discards else None,
            "stack_count": self.stack_count,
            "stack_owner": self.stack_owner,
            "legal_targets": legal,
            "suppressed_targets": tuple(
                (owner, target_slot) for actor, owner, target_slot, top in suppressed
                if actor == player and top == (rank(self.discards[-1]) if self.discards else None)
            ),
        }
        callback = getattr(policy, "react", None)
        is_callback = callable(callback)
        if is_callback:
            choice = callback(self.view(player), context)
        else:
            choice = policy.grab(self.view(player))
        if choice is None or choice == "pass":
            self.log("reaction_pass", player=player, slot_index=slot_index)
            return None
        try:
            target, target_slot = choice
        except (TypeError, ValueError):
            self.log("reaction_invalid", player=player, slot_index=slot_index, choice=repr(choice))
            return None
        if ((target, target_slot) not in legal or not self.occupied(target, target_slot)
                or self.out[target] or not self._gift_available(player, target)):
            if not is_callback:
                self.log("reaction_pass", player=player, slot_index=slot_index)
                return None
            self.log("reaction_invalid", player=player, target=target, target_slot=target_slot,
                     slot_index=slot_index)
            return None
        return (player, target, target_slot)

    def nomination(self, player):
        if getattr(self, "_suppress_power_nomination", False):
            return None
        return super().nomination(player)

    def use_power(self, player, card):
        # Queen's immediate legacy grab skips the fixed slots. Keep the peek
        # private, then expose the newly known match through the next tick.
        self._suppress_power_nomination = True
        try:
            return super().use_power(player, card)
        finally:
            self._suppress_power_nomination = False

    def resolve(self, player, power_card):
        if not self.table.physical:
            return super().resolve(player, power_card)
        has_power = (power_card is not None and 7 <= rank(power_card) <= 13
                     and value(power_card) != -1)
        # With one tick, power resolves before it. Otherwise it resolves
        # between ticks zero and one, before policies see the next view.
        power_slot = min(1, self.slots - 1)
        suppressed = set()
        for slot_index in range(self.slots):
            if has_power and slot_index == power_slot:
                self.log("power_event", player=player, card=power_card, slot_index=slot_index)
                self.use_power(player, power_card)

            proposals = []
            for seat in range(N_PLAYERS):
                if not self.out[seat]:
                    proposal = self._propose(seat, player, slot_index, suppressed)
                    if proposal is not None:
                        proposals.append(proposal)
            if not proposals:
                continue

            arrivals = {
                action: self.delay(action, action[0] == player and slot_index == 0)
                for action in proposals
            }
            earliest = min(arrivals.values())
            tied = [action for action, delay in arrivals.items() if delay == earliest]
            selected = self.races.choice(tied)
            if len(proposals) > 1:
                self.log("timed_contest", player=selected[0], target=selected[1],
                         target_slot=selected[2], ms=round(earliest),
                         contestants=[action[0] for action in proposals], slot_index=slot_index)
            actor, target, target_slot = selected
            if (target_slot in self.known[actor][target]
                    and rank(self.hands[target][target_slot]) != rank(self.discards[-1])):
                self.log("deliberate_wrong_grab", player=actor, target=target,
                         target_slot=target_slot, slot_index=slot_index)
            before = self.counts["wrong_grab"]
            self.grabbing(*selected, cue="timed_slot")
            self.log("reaction", player=selected[0], target=selected[1],
                     target_slot=selected[2], slot_index=slot_index)
            if self.counts["wrong_grab"] > before and self.discards:
                suppressed.add((selected[0], selected[1], selected[2], rank(self.discards[-1])))

    def play_draw(self, player, source):
        card, take_discard = self.draw_card(player, source)
        self.current_drawn = card
        try:
            policy = self.policies[player]
            view = self.view(player)
            slot = policy.discard_swap(view) if take_discard else policy.play(view, card)
            self.finish_turn(player, card, take_discard, slot)
        finally:
            self.current_drawn = None


def timed_round_factory(seed, slots=4, table=None):
    """Build a play_game round factory with independent memory and timing RNGs."""
    slots = _validate_slots(slots)
    generator = Random(seed ^ 1262457)
    memory = [Random(generator.getrandbits(64)) for _ in range(N_PLAYERS)]
    timing = Random(generator.getrandbits(64))

    def factory(*args):
        state = TimedReactionRound(*args).configure(
            table=table or TABLES["physical"], memory_rng=memory,
            timing_rng=timing, slots=slots)
        for seat, policy in enumerate(state.policies):
            bind = getattr(policy, "bind", None)
            if callable(bind):
                bind(state, seat)
        return state

    return factory


def _validate_slots(slots):
    if isinstance(slots, bool) or not isinstance(slots, int) or slots < 1:
        raise ValueError("slots must be a positive integer")
    return slots
