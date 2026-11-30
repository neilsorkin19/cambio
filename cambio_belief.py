"""Opponent-weighted action values and sampled Cambio decisions."""

from dataclasses import dataclass
from functools import lru_cache
import math
from random import Random

from cambio_arena import STYLES
from cambio_engine import rank, value
from cambio_policy import VACANT, unknown_mean


TEACHER = STYLES["evolved"]


@lru_cache(maxsize=12000)
def remaining_values(seen):
    return tuple(value(c) for c in range(52) if c not in seen)


@lru_cache(maxsize=12000)
def expected_gift(seen, known_best, draws):
    """Expected maximum score of known best and draws unseen cards."""
    pool = sorted(remaining_values(seen))
    draws = min(draws, len(pool))
    if draws == 0:
        return known_best
    divisor = math.comb(len(pool), draws)
    return sum(
        max(known_best, points) * math.comb(index, draws - 1)
        for index, points in enumerate(pool)
        if index >= draws - 1
    ) / divisor


@dataclass(frozen=True)
class BeliefPlayer:
    """Inherit the teacher's core play and rank tactical effects on all seats."""

    name: str
    tactical: bool = True
    sampled_calls: bool = False
    allow_third_party: bool = True
    temperature: float = 22.
    call_probability: float = .86
    uses_scoreboard: bool = True
    uses_round_estimate: bool = True
    reshapes_power: bool = True
    reshapes_grab: bool = True
    reshapes_play: bool = False

    def __getattr__(self, name):
        return getattr(TEACHER, name)

    def _weights(self, view, mean):
        rivals = [i for i in range(4) if i != view.player]
        projected = {i: view.cumulative[i] + TEACHER._score(view, i, mean) for i in rivals}
        floor = min(projected.values())
        return {
            i: .2 + .8 * math.exp(-(projected[i] - floor) / self.temperature)
            + .18 * (i == view.caller)
            for i in rivals
        }

    def _transfer(self, view, owner, mean):
        own_slots = TEACHER._slots(view, owner)
        if not own_slots:
            return None
        if owner == view.player:
            return max(TEACHER._slot_value(card, mean) for _, card in own_slots)
        known = max((value(c) for _,c in own_slots if c is not None), default=-1)
        missing = sum(c is None for _,c in own_slots)
        # Opponents do not know every slot either; use their plausible
        # choice among the observed high card and up to two unseen slots.
        search = min(missing, 2 if view.turn >= 6 else 1)
        return expected_gift(view.seen, known, search)

    def grab(self, view):
        if not self.tactical or not self.reshapes_grab:
            return TEACHER.grab(view)
        player, owner = view.player, view.stack_owner
        if owner is None or view.top is None:
            return None
        wanted = rank(view.top)
        prospects = []
        for p, hand in enumerate(view.hands):
            if view.out[p] or (p not in (player, owner) and owner != player and not self.allow_third_party):
                continue
            if p == owner and p != player:
                # Passing a punishment card to the owner would help them.
                continue
            for slot, card in enumerate(hand):
                if card is not None and card != VACANT and rank(card) == wanted:
                    prospects.append((p,slot,value(card)))
        if not prospects:
            return None
        if owner != player and view.stack_count < 2 and not self.allow_third_party:
            options = [(points, (p,slot)) for p,slot,points in prospects if p == player and points > 0]
            return max(options, default=(0,None))[1]
        mean = unknown_mean(view.seen)
        transfer = self._transfer(view, owner, mean)
        if transfer is None:
            return None
        w = self._weights(view, mean)
        actions = []
        for p, slot, v in prospects:
            if p == player:
                score = v
                if owner != player and view.stack_count >= 2:
                    score -= transfer * (1 + w[owner])
            elif owner == player:
                score = transfer + w[p] * (transfer - v)
            else:
                score = w[p] * (transfer - v) - w[owner] * transfer - 1.
            if score > .05:
                actions.append((score, (p, slot)))
        return max(actions, default=(0,None), key=lambda row: row[0])[1]

    def _swap_choice(self, view):
        mean = unknown_mean(view.seen)
        worst = TEACHER._worst(view, view.player, mean)
        if worst is None:
            return None
        w = self._weights(view, mean)
        v = TEACHER._slot_value(worst[1],mean)
        actions = []
        for p in TEACHER._opponents(view, mean):
            for slot,c in TEACHER._slots(view,p):
                improvement = v - TEACHER._slot_value(c, mean)
                if improvement <= 0:
                    continue
                information = .25 if c is not None and worst[1] is None else 0.
                actions.append((improvement*(1+w[p]) + information, p, slot))
        if not actions:
            return None
        _, p, slot = max(actions, key=lambda row: row[0])
        return worst[0], p, slot

    def power(self, view, drawn):
        if not self.tactical or not self.reshapes_power:
            return TEACHER.power(view, drawn)
        number = rank(drawn)
        if number in (10, 11):
            return self._swap_choice(view)
        if number not in (12, 13) or value(drawn) == -1:
            return TEACHER.power(view, drawn)
        mean = unknown_mean(view.seen)
        worst = TEACHER._worst(view, view.player, mean)
        if worst is None:
            return None
        largest = TEACHER._slot_value(worst[1], mean)
        w = self._weights(view, mean)
        if number == 13:
            samples = remaining_values(view.seen)
            option = sum(max(0., largest-x) for x in samples) / max(1,len(samples))
        else:
            option = 0.
        actions = []
        for p in TEACHER._opponents(view, mean):
            for slot,c in TEACHER._slots(view,p):
                if number == 12:
                    if c is None:
                        actions.append((w[p],p,slot))
                else:
                    utility = (option+.85 if c is None else max(largest-value(c),0.)) * (1+w[p])
                    if utility > 0:
                        actions.append((utility,p,slot))
        if not actions:
            return None
        _, player, slot = max(actions,key=lambda row: row[0])
        return player,slot

    def play(self, view, card):
        slot = TEACHER.play(view, card)
        if not self.reshapes_play:
            return slot
        # Keep a known high card if a moderate replacement would give up early information.
        if view.turn <= 8 and 7 <= rank(card) <= 9 and None in view.hands[view.player]:
            return None
        if rank(card) in (10,11) and self._swap_choice(view) is not None:
            return None
        return slot

    def call(self, view):
        if not self.sampled_calls:
            return TEACHER.call(view)
        if view.caller is not None or view.out[view.player]:
            return False
        if view.turn >= TEACHER.force_call_turn:
            return True
        me = view.player
        known = [sum(value(c) for c in hand if c is not None and c != VACANT) for hand in view.hands]
        unknown = [hand.count(None) for hand in view.hands]
        mean = unknown_mean(view.seen)
        estimates = [s+n*mean for s,n in zip(known,unknown)]
        projected = [s+c for s,c in zip(estimates,view.cumulative)]
        nearing_finish = self.uses_scoreboard and max(projected) >= 96
        if not nearing_finish and not self.uses_round_estimate:
            return TEACHER.call(view)
        if estimates[me] > (12 if nearing_finish else 7.5):
            return False
        remaining = remaining_values(view.seen)
        if sum(unknown) > len(remaining):
            return TEACHER.call(view)
        seed = (view.turn << 8) + me
        for n in unknown:
            seed = seed*17+n
        for card in sorted(view.seen):
            seed = (seed*53+card) & ((1<<64)-1)
        rng = Random(seed)
        round_wins = 0
        good_endings = 0
        bad_endings = 0
        trials = 32
        for _ in range(trials):
            draw = iter(rng.sample(remaining,sum(unknown)))
            scores = [
                s+sum(next(draw) for i in range(n))
                - (min(2.5,n*.9) if p != me else 0.)
                for p,(s,n) in enumerate(zip(known,unknown))
            ]
            won = scores[me] <= min(scores)
            round_wins += won
            scores[me] += 0 if won else 10
            totals = [now+base for now,base in zip(scores,view.cumulative)]
            if max(totals) >= 100:
                good_endings += totals[me] < min(x for p,x in enumerate(totals) if p!=me)
                bad_endings += totals[me] > min(totals)
        if nearing_finish and good_endings >= 24 and bad_endings <= 3:
            return True
        if nearing_finish and bad_endings >= 20:
            return False
        if not self.uses_round_estimate:
            return TEACHER.call(view)
        return round_wins >= self.call_probability*trials


def make_belief(style="tactical"):
    """Construct a challenger while leaving the existing engine unchanged."""
    options = {
        "tactical": {},
        "full": {"reshapes_play": True},
        "matches": {"reshapes_power": False},
        "powers": {"reshapes_grab": False},
        "combined": {"sampled_calls": True},
        "calls": {"tactical": False, "sampled_calls": True},
        "calls_round": {"tactical": False, "sampled_calls": True, "uses_scoreboard": False},
        "calls_finish": {"tactical": False, "sampled_calls": True, "uses_round_estimate": False},
    }
    return BeliefPlayer(style, **options[style])
