"""Remember card identities after losing their exact locations."""

from collections import Counter
from dataclasses import dataclass
from random import Random

from cambio_engine import Round, View, VACANT


def retention_per_rotation(is_own, count):
    """Chance of retaining a specific slot across four table draws."""
    return 0.99 if is_own else (97 - min(8, count)) / 100


# The fourth roots keep the requested survival after four draws.
PER_TURN = tuple(retention_per_rotation(False, n) ** 0.25 for n in range(9))
OWN_PER_TURN = retention_per_rotation(True, 0) ** 0.25


@dataclass(frozen=True)
class PositionView(View):
    unlocated: tuple = ()


class PositionMemoryRound(Round):
    """Public movement preserves location clues, including for face-down transfers."""
    own_retention = OWN_PER_TURN
    rival_retention = PER_TURN

    def __init__(self, policies, decks, races, cumulative, starter, tiebreak, trace,
                 retention=None, memory_rngs=None):
        self.unplaced = [{} for _ in range(4)]
        self.last_removed = None
        self.placement_stats = Counter()
        super().__init__(policies, decks, races, cumulative, starter, tiebreak, trace)

    def start_forgetting(self, rngs):
        self.position_rngs = rngs
        return self

    def log(self, event, **data):
        if event == "replace":
            replaced = (data["player"], data["slot"])
            for clues in self.unplaced:
                for candidates in clues.values():
                    candidates.discard(replaced)
        super().log(event, **data)

    def view(self, player):
        old = super().view(player)
        clues = self.unplaced[player]
        if not clues:
            return PositionView(**vars(old))
        unknown = {(p, s) for p, hand in enumerate(old.hands)
                   for s, held in enumerate(hand) if held is None}
        for card, candidates in list(clues.items()):
            if card in old.seen:
                del clues[card]
                continue
            candidates.intersection_update(unknown)
            if not candidates:
                del clues[card]
        return PositionView(
            **vars(old),
            unlocated=tuple((card, tuple(sorted(slots))) for card, slots in clues.items()),
        )

    def lose_locations(self):
        positions = [set(slot for slot, card in enumerate(hand) if card != VACANT) for hand in self.hands]
        for observer, knowledge in enumerate(self.known):
            rng = self.position_rngs[observer]
            for owner, known in enumerate(knowledge):
                count = len(positions[owner])
                is_own = observer == owner
                probability = self.own_retention if is_own else self.rival_retention[min(count, 8)]
                misses = [slot for slot in sorted(known) if rng.random() >= probability]
                if not misses:
                    continue
                known.difference_update(misses)
                possible = {(owner, slot) for slot in positions[owner] - known}
                for slot in misses:
                    # The card's identity was known before its slot was forgotten.
                    card = self.hands[owner][slot]
                    self.unplaced[observer][card] = possible.copy()
                self.placement_stats["own_forgotten" if is_own else "rival_forgotten"] += len(misses)
                if self.trace is not None:
                    self.log("forget_position", player=observer, target=owner, slots=misses)

    def take_turn(self, player):
        if self.turn > 0:
            self.lose_locations()
        self.placement_stats["known_own"] += len(self.known[player][player])
        self.placement_stats["occupied_own"] += sum(card != VACANT for card in self.hands[player])
        self.placement_stats["known_rival"] += sum(
            len(slots) for owner, slots in enumerate(self.known[player]) if owner != player
        )
        super().take_turn(player)

    def swap(self, player, own_slot, target, target_slot):
        first, second = (player, own_slot), (target, target_slot)
        movement = {first: second, second: first}
        for clues in self.unplaced:
            for card, candidates in clues.items():
                if first in candidates or second in candidates:
                    clues[card] = {movement.get(pos, pos) for pos in candidates}
        super().swap(player, own_slot, target, target_slot)

    def remove(self, owner, slot):
        self.last_removed = (owner, slot)
        return super().remove(owner, slot)

    def discard(self, card):
        for clues in self.unplaced:
            clues.pop(card, None)
        super().discard(card)

    def add_penalty(self, owner, card, observers=()):
        slot = super().add_penalty(owner, card, observers)
        if self.last_removed is not None:
            for clues in self.unplaced:
                for candidates in clues.values():
                    if self.last_removed in candidates:
                        candidates.remove(self.last_removed)
                        candidates.add((owner, slot))
        self.last_removed = None
        return slot

    def grabbing(self, player, target, slot, cue):
        self.last_removed = None
        return super().grabbing(player, target, slot, cue)

    def run(self, max_turns):
        result = super().run(max_turns)
        result["placements"] = dict(self.placement_stats)
        return result


def placement_round_factory(seed):
    """Separate forgetting from the RNGs for deals and reaction tie-breaks."""
    generator = Random(seed ^ 0x91059)
    rngs = [Random(generator.getrandbits(64)) for _ in range(4)]

    def factory(*args):
        return PositionMemoryRound(*args).start_forgetting(rngs)

    return factory
