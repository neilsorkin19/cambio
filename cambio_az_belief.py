"""Information-set determinization helpers for Cambio search.

The sampler treats the focal player's current observation as the complete set
of hard identity constraints.  Unknown cards are shuffled across every hidden
location (hands, deck, and forgotten discards); other players' knowledge is
retained as knowledge of the newly sampled identities, never as a constraint
on the actual identities from the source round.
"""

from __future__ import annotations

from copy import copy, deepcopy
from collections import Counter
from random import Random
from cambio_engine import N_PLAYERS, VACANT


def _clone_value(item, rng):
    """Deep-copy a field while independently reseeding embedded RNGs."""
    if isinstance(item, Random):
        return Random(rng.getrandbits(64))
    if isinstance(item, Counter):
        return deepcopy(item)
    if type(item) is list:
        return [_clone_value(value, rng) for value in item]
    if type(item) is tuple:
        return tuple(_clone_value(value, rng) for value in item)
    if type(item) is set:
        return {_clone_value(value, rng) for value in item}
    if type(item) is dict:
        return {_clone_value(key, rng): _clone_value(value, rng)
                for key, value in item.items()}
    return deepcopy(item)


def _clone_round(round_state, rng):
    """Copy mutable round state without copying policy objects/backreferences."""
    sampled = copy(round_state)
    for name, item in round_state.__dict__.items():
        if name == "policies":
            setattr(sampled, name, item)
        elif name == "trace":
            setattr(sampled, name, None)
        elif name in {"opening", "opening_hands"}:
            setattr(sampled, name, [[] for _ in range(N_PLAYERS)])
        elif name == "calls":
            setattr(sampled, name, [
                {key: deepcopy(value) for key, value in call.items()
                 if key in {"player", "turn", "status", "resolved_turn"}}
                for call in item
            ])
        else:
            setattr(sampled, name, _clone_value(item, rng))
    return sampled


def _random_matching(clues, candidates, rng):
    """Assign distinct cards to candidate slots, or raise for bad state data."""
    # Most constrained clues first; randomized tie breaks avoid a slot-order bias.
    rows = [(card, list(slots)) for card, slots in clues.items()]
    for _, slots in rows:
        rng.shuffle(slots)
    rows.sort(key=lambda row: len(row[1]))
    assignment = {}

    def visit(index, used):
        if index == len(rows):
            return True
        card, slots = rows[index]
        for location in slots:
            if location not in candidates or location in used:
                continue
            used.add(location)
            assignment[location] = card
            if visit(index + 1, used):
                return True
            used.remove(location)
            del assignment[location]
        return False

    if not visit(0, set()):
        raise ValueError("Observed unlocated-card clues cannot fit the current hands")
    return assignment


def sample_round(round_state, player, rng, drawn=None):
    """Return an independent sampled world compatible with ``player``'s view.

    ``drawn`` is the card currently held by the focal player between the draw
    and play callbacks.  It is reserved as a known card and is not placed in
    the sampled deck or hands.  Pass a ``random.Random``-compatible generator.

    The function supports the base ``Round`` and subclasses with ``known``,
    ``remembered_discards``, or physical-position ``unplaced`` state. Policies
    are deliberately shared by reference; search callers can replace them on
    the returned world without copying policy internals.
    """
    if not isinstance(player, int) or not 0 <= player < N_PLAYERS:
        raise ValueError("player must be one of the four Cambio seats")
    if not all(hasattr(rng, method) for method in ("shuffle", "sample", "choice", "getrandbits")):
        raise TypeError("rng must provide shuffle() and sample()")
    if drawn is not None and (not isinstance(drawn, int) or not 0 <= drawn < 52):
        raise ValueError("drawn must be a card identity from 0 through 51")

    sampled = _clone_round(round_state, rng)
    # Calling view on the clone also expires stale physical location clues.
    observed = sampled.view(player)
    hands = sampled.hands
    discards = sampled.discards
    deck = sampled.deck
    if len(hands) != N_PLAYERS:
        raise ValueError("round must have exactly four hands")

    # Current focal knowledge fixes identities in occupied hand slots.
    focal_known = sampled.known[player]
    fixed_locations = {}
    for owner, hand in enumerate(hands):
        for slot, card in enumerate(hand):
            if card == VACANT:
                continue
            if slot in focal_known[owner]:
                fixed_locations[("hand", owner, slot)] = card

    # The current top is visible to everyone. Under forgetful memory, the
    # focal player's remembered discard identities are visible facts too.
    known_discard_cards = set()
    if discards:
        known_discard_cards.add(discards[-1])
    if sampled.remembered_discards is not None:
        known_discard_cards.update(sampled.remembered_discards[player].intersection(discards))
    else:
        # Without forgetting, every discard identity remains observable.
        known_discard_cards.update(discards)

    for index, card in enumerate(discards):
        if card in known_discard_cards:
            fixed_locations[("discard", index)] = card

    occupied_unknown = {
        (owner, slot)
        for owner, hand in enumerate(hands)
        for slot, card in enumerate(hand)
        if card != VACANT and ("hand", owner, slot) not in fixed_locations
    }

    # In physical/position-memory play a forgotten identity may still be known
    # to the focal player but have several possible hand locations.
    clues = {}
    if hasattr(sampled, "unplaced"):
        clues = {
            card: {tuple(location) for location in locations}
            for card, locations in sampled.unplaced[player].items()
            if card not in observed.seen
        }
    clue_assignment = _random_matching(clues, occupied_unknown, rng) if clues else {}
    for (owner, slot), card in clue_assignment.items():
        fixed_locations[("hand", owner, slot)] = card
        occupied_unknown.discard((owner, slot))

    fixed_cards = list(fixed_locations.values())
    if drawn is not None:
        fixed_cards.append(drawn)
    if len(fixed_cards) != len(set(fixed_cards)):
        raise ValueError("Focal observations contain duplicate card identities")

    # Randomize every location not constrained by the focal observation.
    movable_locations = []
    for owner, hand in enumerate(hands):
        for slot, card in enumerate(hand):
            location = ("hand", owner, slot)
            if card != VACANT and location not in fixed_locations:
                movable_locations.append(location)
    for index in range(len(discards)):
        location = ("discard", index)
        if location not in fixed_locations:
            movable_locations.append(location)
    movable_locations.extend(("deck", index) for index in range(len(deck)))

    hidden_pool = [card for card in range(52) if card not in set(fixed_cards)]
    if len(hidden_pool) != len(movable_locations):
        raise ValueError(
            "round state card count is inconsistent with the focal view "
            "(include drawn only when it has already been removed from the deck)"
        )
    rng.shuffle(hidden_pool)
    assignments = dict(zip(movable_locations, hidden_pool))
    assignments.update(fixed_locations)

    for owner, hand in enumerate(hands):
        for slot, card in enumerate(hand):
            if card != VACANT:
                hand[slot] = assignments[("hand", owner, slot)]
    sampled.discards = [assignments[("discard", i)] for i in range(len(discards))]
    sampled.deck = [assignments[("deck", i)] for i in range(len(deck))]

    # Keep the physical top discard fixed and rewrite each player's retained
    # discard identities without carrying over identities they privately knew.
    if sampled.remembered_discards is not None:
        new_discards = set(sampled.discards)
        focal_memory = known_discard_cards.intersection(new_discards)
        memories = []
        for observer, old_memory in enumerate(sampled.remembered_discards):
            if observer == player:
                memories.append(set(focal_memory))
                continue
            count = min(len(old_memory.intersection(discards)), len(new_discards))
            memories.append(set(rng.sample(sorted(new_discards), count)) if count else set())
        sampled.remembered_discards = memories

    # Preserve opponents' observation structure (their private peeks and own
    # cards), but the identities they see now come from the sampled deal.
    # Physical forgotten-location clues are similarly remapped to sampled cards.
    if hasattr(sampled, "unplaced"):
        # A clue shared by multiple observers must still refer to one sampled
        # card. For hidden clues, choose a sampled identity whose location lies
        # in every observer's plausible set. Focal-known clue identities remain
        # exact and were already enforced above.
        groups = {}
        for observer, old_clues in enumerate(sampled.unplaced):
            for card, candidates in old_clues.items():
                valid = {tuple(loc) for loc in candidates
                         if isinstance(loc, tuple) and len(loc) == 2
                         and 0 <= loc[0] < N_PLAYERS
                         and 0 <= loc[1] < len(sampled.hands[loc[0]])
                         and sampled.hands[loc[0]][loc[1]] != VACANT}
                if valid:
                    groups.setdefault(card, {})[observer] = valid
        remapped = [dict() for _ in range(N_PLAYERS)]
        reserved = set(clues)
        for old_card, observer_sets in groups.items():
            common = set.intersection(*observer_sets.values())
            if old_card in clues:
                sampled_card = old_card
            elif common:
                choices = sorted({sampled.hands[p][s] for p, s in common} - reserved)
                if not choices:
                    continue
                sampled_card = rng.choice(choices)
            else:
                # Location clues with no shared possible position are stale;
                # dropping them avoids inventing inconsistent knowledge.
                continue
            reserved.add(sampled_card)
            for observer, candidates in observer_sets.items():
                remapped[observer][sampled_card] = set(candidates)
        sampled.unplaced = remapped

    # Historical result and diagnostic structures may contain actual hidden
    # identities or private actions. They do not affect continuation of a round.
    sampled.trace = None
    if hasattr(sampled, "opening_hands"):
        sampled.opening_hands = [[] for _ in range(N_PLAYERS)]
    if hasattr(sampled, "opening"):
        sampled.opening = [[] for _ in range(N_PLAYERS)]
    if hasattr(sampled, "calls"):
        sampled.calls = [
            {key: deepcopy(value) for key, value in call.items()
             if key in {"player", "turn", "status", "resolved_turn"}}
            for call in sampled.calls
        ]
    if hasattr(sampled, "counts"):
        sampled.counts = deepcopy(sampled.counts)
    if hasattr(sampled, "go_out"):
        sampled.go_out = list(sampled.go_out)
    return sampled

