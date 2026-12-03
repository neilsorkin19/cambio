"""Event-driven single-deck Cambio engine with player-specific observations."""

from collections import Counter
from dataclasses import dataclass, field
from random import Random

VACANT = -1
N_PLAYERS = 4


def rank(card):
    return card // 4 + 1


def value(card):
    number = rank(card)
    if number <= 10:
        return number
    if number == 11:
        return 12
    if number == 12:
        return 15
    return -1 if card % 4 < 2 else 20


def card_name(card):
    label = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")
    return label[rank(card) - 1] + "♥♦♣♠"[card % 4]


@dataclass(frozen=True)
class View:
    player: int
    hands: tuple
    top: int | None
    cumulative: tuple
    turn: int
    caller: int | None
    stack_count: int
    stack_owner: int | None
    seen: frozenset
    out: tuple
    dealer: int | None = None
    public_seen_by: tuple = field(default=(), kw_only=True)
    no_match_ranks: tuple = field(default=(), kw_only=True)


class Round:
    def __init__(self, policies, decks, races, cumulative, starter, tiebreak, trace,
                 retention=None, memory_rngs=None):
        self.policies = policies
        self.decks = decks
        self.races = races
        self.cumulative = tuple(cumulative)
        self.starter = starter
        self.tiebreak = tiebreak
        self.trace = [] if trace else None
        self.deck = list(range(52))
        self.decks.shuffle(self.deck)
        self.hands = [[self.deck.pop() for _ in range(4)] for _ in range(N_PLAYERS)]
        self.opening_hands = [hand.copy() for hand in self.hands]
        self.opening = [hand[:2] for hand in self.hands]
        # A view remembers all public movement of cards whose identities it knew.
        self.known = [[set() for _ in range(N_PLAYERS)] for _ in range(N_PLAYERS)]
        for player in range(N_PLAYERS):
            self.known[player][player].update((0, 1))
        # These positional marks remember who has had a chance to see each
        # occupying card. They intentionally survive private memory decay.
        self.public_seen_by = [[0 for _ in hand] for hand in self.hands]
        for owner in range(N_PLAYERS):
            for slot in (0, 1):
                self.public_seen_by[owner][slot] = 1 << owner
        # Missed-match evidence is public positional information and follows
        # a card when it moves. It remains a soft clue for policies to weigh.
        self.no_match_ranks = [[0 for _ in hand] for hand in self.hands]
        self.discards = []
        self.retention = retention
        self.memory_rngs = memory_rngs
        self.remembered_discards = [set() for _ in range(N_PLAYERS)] if retention is not None else None
        self.memory_stats = [Counter() for _ in range(N_PLAYERS)] if retention is not None else None
        self.out = [False] * N_PLAYERS
        self.go_out = []
        self.stack_count = 0
        self.stack_owner = None
        self.turn = 0
        self.caller = None
        self.final_queue = None
        self.calls = []
        self.counts = Counter()
        self.log("opening", starter=starter, cards=self.opening_hands)

    def log(self, event, **data):
        self.counts[event] += 1
        if self.trace is not None:
            self.trace.append({"turn": self.turn, "event": event, **data})

    def occupied(self, player, slot):
        return isinstance(slot, int) and 0 <= slot < len(self.hands[player]) and self.hands[player][slot] != VACANT

    def view(self, player):
        known = self.known[player]
        hands = tuple(tuple(card if (card == VACANT or slot in known[owner]) else None
                            for slot, card in enumerate(hand))
                      for owner, hand in enumerate(self.hands))
        discards = self.discards
        if self.retention is not None and self.retention[player] < 1:
            discards = self.remembered_discards[player].union(self.discards[-1:])
        seen = frozenset(discards).union(card for hand in hands for card in hand
                                        if card is not None and card != VACANT)
        return View(player, hands, self.discards[-1] if self.discards else None,
                    self.cumulative, self.turn, self.caller, self.stack_count,
                    self.stack_owner, seen, tuple(self.out), self.starter,
                    public_seen_by=tuple(tuple(row) for row in self.public_seen_by),
                    no_match_ranks=tuple(tuple(row) for row in self.no_match_ranks))

    def mark_seen(self, owner, slot, observers):
        """Record observers who saw the current card without exposing its rank."""
        for observer in observers:
            self.public_seen_by[owner][slot] |= 1 << observer

    def clear_slot_marks(self, owner, slot):
        self.public_seen_by[owner][slot] = 0
        self.no_match_ranks[owner][slot] = 0

    def observe(self, owner, slot, observers):
        for observer, places in enumerate(self.known):
            if observer in observers:
                places[owner].add(slot)
            else:
                places[owner].discard(slot)

    def observers(self, owner, slot):
        return {player for player, places in enumerate(self.known) if slot in places[owner]}

    def remove(self, owner, slot):
        card = self.hands[owner][slot]
        self.hands[owner][slot] = VACANT
        self.clear_slot_marks(owner, slot)
        self.observe(owner, slot, ())
        return card

    def add_penalty(self, owner, card, observers=()):
        slot = len(self.hands[owner])
        self.hands[owner].append(card)
        self.public_seen_by[owner].append(0)
        self.no_match_ranks[owner].append(0)
        self.observe(owner, slot, observers)
        return slot

    def swap(self, player, own_slot, target, target_slot):
        first = self.observers(player, own_slot)
        second = self.observers(target, target_slot)
        first_seen = self.public_seen_by[player][own_slot]
        second_seen = self.public_seen_by[target][target_slot]
        first_evidence = self.no_match_ranks[player][own_slot]
        second_evidence = self.no_match_ranks[target][target_slot]
        self.hands[player][own_slot], self.hands[target][target_slot] = (
            self.hands[target][target_slot], self.hands[player][own_slot])
        self.observe(player, own_slot, second)
        self.observe(target, target_slot, first)
        self.public_seen_by[player][own_slot], self.public_seen_by[target][target_slot] = (
            second_seen, first_seen)
        self.no_match_ranks[player][own_slot], self.no_match_ranks[target][target_slot] = (
            second_evidence, first_evidence)

    def decay_memory(self):
        """Forget independent card identities at a table-wide turn boundary."""
        for player, probability in enumerate(self.retention):
            if probability == 1:
                continue
            rng = self.memory_rngs[player]
            for owner, known_slots in enumerate(self.known[player]):
                forgotten = [slot for slot in sorted(known_slots) if rng.random() >= probability]
                known_slots.difference_update(forgotten)
                self.memory_stats[player]["forgotten_slots"] += len(forgotten)
                if self.trace is not None and forgotten:
                    self.log("forget", player=player, target=owner, slots=forgotten)
            top = self.discards[-1] if self.discards else None
            known_discards = self.remembered_discards[player]
            known_discards.difference_update([
                card for card in sorted(known_discards) if card != top and rng.random() >= probability
            ])

    def discard(self, card):
        self.discards.append(card)
        if self.remembered_discards is not None:
            for known in self.remembered_discards:
                known.add(card)

    def replenish(self):
        if not self.deck and len(self.discards) > 1:
            self.deck = self.discards[:-1]
            self.discards = self.discards[-1:]
            if self.remembered_discards is not None:
                for known in self.remembered_discards:
                    known.intersection_update(self.discards)
            self.decks.shuffle(self.deck)
            self.log("reshuffle")
        return bool(self.deck)

    def check_outs(self):
        for player, hand in enumerate(self.hands):
            if not self.out[player] and all(card == VACANT for card in hand):
                self.out[player] = True
                self.go_out.append(player)
                self.log("go_out", player=player)
                if player == self.caller:
                    self.calls[-1]["status"] = "canceled"
                    self.calls[-1]["resolved_turn"] = self.turn
                    self.caller = None
                    self.final_queue = None
                    self.log("call_canceled", player=player)

    def grabbing(self, player, target, slot, cue):
        self.observe(target, slot, range(N_PLAYERS))
        self.mark_seen(target, slot, range(N_PLAYERS))
        card = self.hands[target][slot]
        if rank(card) != rank(self.discards[-1]):
            self.log("wrong_grab", player=player, target=target, slot=slot, card=card, cue=cue)
            if self.replenish():
                punishment = self.deck.pop()
                new_slot = self.add_penalty(player, punishment)
                self.log("deck_penalty", player=player, slot=new_slot, card=punishment)
            else:
                self.log("unavailable_penalty", player=player)
            return
        self.discard(self.remove(target, slot))
        self.stack_count += 1
        if self.memory_stats is not None:
            self.memory_stats[player]["matches"] += 1
        self.log("match", player=player, target=target, slot=slot, card=card,
                 stack_count=self.stack_count, owner=self.stack_owner, cue=cue)
        if target != player or (target != self.stack_owner and self.stack_count >= 3):
            owner = self.stack_owner
            gift = self.policies[owner].gift(self.view(owner), target)
            if not self.occupied(owner, gift):
                gift = next(i for i, card in enumerate(self.hands[owner]) if card != VACANT)
            observers = self.observers(owner, gift)
            seen_mask = self.public_seen_by[owner][gift]
            gift_marks = self.no_match_ranks[owner][gift]
            card = self.remove(owner, gift)
            new_slot = self.add_penalty(target, card, observers)
            self.public_seen_by[target][new_slot] = seen_mask
            self.no_match_ranks[target][new_slot] = gift_marks
            self.log("stack_penalty", player=owner, target=target, slot=new_slot, card=card)
        self.check_outs()

    def nomination(self, player):
        if self.out[player]:
            return None
        action = self.policies[player].grab(self.view(player))
        if action is None:
            return None
        target, slot = action
        if not self.occupied(target, slot) or self.out[target]:
            return None
        needs_gift = player != target or (target != self.stack_owner and self.stack_count >= 2)
        if needs_gift:
            # The owner needs a card remaining after the match to make the transfer.
            owner_cards = sum(card != VACANT for card in self.hands[self.stack_owner])
            if owner_cards <= int(target == self.stack_owner):
                return None
        return player, target, slot

    def resolve(self, player, power_card):
        # Voluntary discards and outgoing-card peeks reveal rank to the active
        # player before anybody sees the discard. Their prepared grab is first.
        private = self.nomination(player)
        if private:
            self.grabbing(*private, cue="private_discard")
        # The power and already-reacting public players share the reveal instant.
        # A Queen peek can trigger an immediate grab during its winning event.
        has_power = power_card is not None and 7 <= rank(power_card) <= 13 and value(power_card) != -1
        while True:
            actions = [proposal for seat in range(N_PLAYERS)
                       if (proposal := self.nomination(seat)) is not None]
            if has_power:
                actions.append(None)
            if not actions:
                return
            if len(actions) > 1:
                self.log("reaction_tie", contestants=[a[0] if a else player for a in actions])
            action = self.races.choice(actions)
            if action is None:
                has_power = False
                self.use_power(player, power_card)
            else:
                self.grabbing(*action, cue="public")

    def record_no_match_evidence(self, card_rank, wrong_grabs_before):
        """Add a soft rank clue after a clean window with no matches."""
        if (self.stack_count != 1 or self.counts["wrong_grab"] != wrong_grabs_before
                or card_rank is None or not 1 <= card_rank <= 12):
            return
        bit = 1 << card_rank
        for owner, hand in enumerate(self.hands):
            for slot, card in enumerate(hand):
                if card != VACANT and self.public_seen_by[owner][slot] & (1 << owner):
                    # This public clue is visible to every observer. Private
                    # memory decay only changes exact identities in self.known.
                    self.no_match_ranks[owner][slot] |= bit

    def use_power(self, player, card):
        if self.out[player]:
            return
        number = rank(card)
        action = self.policies[player].power(self.view(player), card)
        if action is None:
            return
        if 7 <= number <= 9:
            slot = action
            if self.occupied(player, slot):
                self.known[player][player].add(slot)
                self.mark_seen(player, slot, (player,))
                self.log("own_peek", player=player, slot=slot, card=self.hands[player][slot])
        elif number in (10, 11):
            slot, target, target_slot = action
            if target != player and self.occupied(player, slot) and self.occupied(target, target_slot):
                self.swap(player, slot, target, target_slot)
                self.log("blind_swap", player=player, target=target, slot=slot, target_slot=target_slot)
        else:
            target, target_slot = action
            if target == player or not self.occupied(target, target_slot):
                return
            shown = self.hands[target][target_slot]
            self.known[player][target].add(target_slot)
            self.mark_seen(target, target_slot, (player,))
            self.log("opponent_peek", player=player, target=target, slot=target_slot, card=shown,
                     power=number)
            if number == 13:
                slot = self.policies[player].king_keep(self.view(player), shown, target, target_slot)
                if self.occupied(player, slot):
                    self.swap(player, slot, target, target_slot)
                    self.log("king_exchange", player=player, target=target, slot=slot,
                             target_slot=target_slot)
            elif rank(shown) == 12 and self.nomination(player) == (player, target, target_slot):
                self.grabbing(player, target, target_slot, cue="queen_peek")

    def take_turn(self, player):
        # Choosing the draw starts a new turn, with the previous stack closed.
        self.turn += 1
        if self.retention is not None:
            if self.turn > 1:
                self.decay_memory()
            stats = self.memory_stats[player]
            stats["turns"] += 1
            stats["known_own"] += len(self.known[player][player])
            stats["occupied_own"] += sum(card != VACANT for card in self.hands[player])
        self.stack_owner = None
        self.stack_count = 0
        source = self.policies[player].draw(self.view(player))
        self.play_draw(player, source)

    def draw_card(self, player, source):
        """Resolve a draw after the turn has started."""
        take_discard = bool(self.discards) and (source == "discard" or not self.deck and len(self.discards) == 1)
        if take_discard:
            card = self.discards.pop()
            if self.remembered_discards is not None:
                for known in self.remembered_discards:
                    known.discard(card)
                    known.update(self.discards[-1:])
        elif self.replenish():
            card = self.deck.pop()
        else:
            raise RuntimeError("No drawable card remains")
        self.log("draw", player=player, source="discard" if take_discard else "deck", card=card)
        return card, take_discard

    def play_draw(self, player, source):
        card, take_discard = self.draw_card(player, source)
        policy = self.policies[player]
        view = self.view(player)
        slot = policy.discard_swap(view) if take_discard else policy.play(view, card)
        self.finish_turn(player, card, take_discard, slot)

    def finish_turn(self, player, card, take_discard, slot):
        """Resolve the discard and reactions for a draw already in progress."""
        if take_discard and not self.occupied(player, slot):
            raise ValueError("Taking the top discard requires an occupied swap slot")
        if slot is None:
            outgoing = card
            power = card
        else:
            if not self.occupied(player, slot):
                raise ValueError("Invalid swap slot")
            outgoing = self.hands[player][slot]
            self.clear_slot_marks(player, slot)
            self.hands[player][slot] = card
            observers = range(N_PLAYERS) if take_discard else (player,)
            self.mark_seen(player, slot, observers)
            self.observe(player, slot, observers)
            self.log("replace", player=player, slot=slot, card=card, outgoing=outgoing)
            power = None
        self.discard(outgoing)
        self.stack_owner = player
        self.stack_count = 1
        self.log("discard", player=player, card=outgoing, from_draw=slot is None)
        wrong_grabs_before = self.counts["wrong_grab"]
        window_rank = rank(outgoing)
        self.resolve(player, power)
        self.record_no_match_evidence(window_rank, wrong_grabs_before)

    def declare(self, player):
        view = self.view(player)
        self.caller = player
        self.calls.append({"player": player, "turn": self.turn, "status": "pending",
                           "hands": view.hands, "seen": sorted(view.seen), "top": view.top,
                           "out": view.out, "totals": self.cumulative,
                           "stack_count": view.stack_count, "stack_owner": view.stack_owner})
        self.final_queue = [(player + step) % N_PLAYERS for step in range(1, N_PLAYERS + 1)]
        self.log("call", player=player)

    def run(self, max_turns):
        player = self.starter
        for _ in range(max_turns):
            if self.final_queue is not None:
                while self.final_queue and self.out[self.final_queue[0]]:
                    self.final_queue.pop(0)
                if not self.final_queue:
                    break
                player = self.final_queue.pop(0)
            else:
                if all(self.out):
                    break
                while self.out[player]:
                    player = (player + 1) % N_PLAYERS
            self.take_turn(player)
            if self.caller is None and not self.out[player] and self.policies[player].call(self.view(player)):
                self.declare(player)
            if self.final_queue == [] or all(self.out):
                break
            player = (player + 1) % N_PLAYERS
        else:
            raise RuntimeError(f"Round exceeded {max_turns} turns")
        in_play = [card for hand in self.hands for card in hand if card != VACANT]
        if sorted(self.deck + self.discards + in_play) != list(range(52)):
            raise RuntimeError("Card conservation failed at the end of a round")
        raw = [sum(value(card) for card in hand if card != VACANT) for hand in self.hands]
        scores = raw.copy()
        call = None
        if self.caller is not None:
            call = self.calls[-1]
            call["resolved_turn"] = self.turn
            call["raw_scores"] = raw
            call["status"] = "fail" if raw[self.caller] > min(raw) else "success"
            if call["status"] == "fail":
                scores[self.caller] += 10
            self.log("call_" + call["status"], player=self.caller)
        self.log("score", raw_scores=raw, scores=scores)
        return {"starter": self.starter, "opening": self.opening, "opening_hands": self.opening_hands,
                "raw_scores": raw, "scores": scores, "turns": self.turn, "caller": self.caller,
                "call": call, "calls": self.calls, "go_out": self.go_out, "counts": dict(self.counts),
                "tiebreak": self.tiebreak, "trace": self.trace,
                **({"memory": self.memory_stats} if self.memory_stats is not None else {})}


def play_game(policies, seed, trace=False, max_rounds=100, max_turns=400, *, retention=None,
              round_factory=Round, target_score=100):
    """Play until a sole lowest total exists after the threshold has been reached."""
    if len(policies) != N_PLAYERS:
        raise ValueError("This simulation supports exactly four players")
    if target_score <= 0:
        raise ValueError("Target score must be positive")
    memory_rngs = None
    if retention is not None:
        retention = tuple(retention)
        if len(retention) != N_PLAYERS or not all(0 <= p <= 1 for p in retention):
            raise ValueError("Provide one retention probability between zero and one per seat")
        memory_seeds = Random(seed ^ 0xDECA7)
        memory_rngs = [Random(memory_seeds.getrandbits(64)) for _ in range(N_PLAYERS)]
    decks = Random(seed)
    races = Random(seed ^ 0xCA6B10)
    starter = decks.randrange(N_PLAYERS)
    totals = [0] * N_PLAYERS
    tiebreak = False
    rounds = []
    for _ in range(max_rounds):
        result = round_factory(policies, decks, races, totals, starter, tiebreak, trace,
                               retention, memory_rngs).run(max_turns)
        rounds.append(result)
        totals = [total + score for total, score in zip(totals, result["scores"])]
        if tiebreak or max(totals) >= target_score:
            if totals.count(min(totals)) == 1:
                return {"seed": seed, "winner": totals.index(min(totals)), "totals": totals,
                        "rounds": rounds}
            tiebreak = True
        starter = (starter + 1) % N_PLAYERS
    raise RuntimeError(f"Game {seed} exceeded {max_rounds} rounds")
