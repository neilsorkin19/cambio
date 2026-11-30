"""Observation-only MLP players and configurable table mechanics for Cambio."""

from collections import Counter
from dataclasses import dataclass
from math import dist
from random import Random

import numpy as np

from cambio_arena import STYLES
from cambio_engine import rank, value
from cambio_policy import VACANT, unknown_mean
from cambio_positions import PositionMemoryRound, retention_per_rotation

TEACHER = STYLES["evolved"]
HEADS = ("draw", "play", "call")
SEATS = ((0., -.52), (.78, 0.), (0., .52), (-.78, 0.))
PILE = (.16, -.12)


@dataclass(frozen=True)
class Table:
    name: str
    forgetting: float
    physical: bool
    reaction_ms: float = 180.
    reaction_noise_ms: float = 32.
    reach_m_per_s: float = 2.4
    preview_ms: float = 120.
    seats: tuple = SEATS
    pile: tuple = PILE


TABLES = {
    "instant": Table("instant", 1., False),
    "physical": Table("physical", 1., True),
    "forgetful": Table("forgetful", 3., True),
    "perfect": Table("perfect", 0., True),
}


def card_point(owner, slot, seats=SEATS):
    x, y = seats[owner]
    distance = dist((x,y), (0,0))
    ux, uy = -x/distance, -y/distance
    inward = .15 + .095 * (slot // 2)
    side = .045 * (1 if slot % 2 else -1)
    return x+ux*inward-uy*side, y+uy*inward+ux*side


class TimedRound(PositionMemoryRound):
    def configure(self, table, memory_rng, timing_rng):
        self.table = table
        self.timing_rng = timing_rng
        self.own_retention = retention_per_rotation(True, 0)**(table.forgetting/4)
        self.rival_retention = tuple(retention_per_rotation(False,n)**(table.forgetting/4)
                                     for n in range(9))
        return self.start_forgetting(memory_rng)

    def delay(self, action, prepared):
        player, owner, slot = action
        point = card_point(owner, slot, self.table.seats)
        travel = (dist(self.table.seats[player],point)+dist(point,self.table.pile))*1000/self.table.reach_m_per_s
        reaction = max(0, self.timing_rng.gauss(self.table.reaction_ms,self.table.reaction_noise_ms))
        return max(0, reaction+travel-(self.table.preview_ms if prepared else 0))

    def resolve(self, player, power_card):
        if not self.table.physical:
            return super().resolve(player, power_card)
        power = power_card is not None and rank(power_card) >= 7 and value(power_card) != -1
        prepared = self.nomination(player)
        now = 0.
        pending = {}
        while True:
            actions = [a for seat in range(4) if (a := self.nomination(seat)) is not None]
            if power:
                actions.append(None)
            if not actions:
                return
            pending = {a: pending[a] for a in actions if a in pending}
            for a in actions:
                if a not in pending:
                    delay = 230. if a is None else self.delay(a, a == prepared and now == 0.)
                    pending[a] = now+delay
            earliest = min(pending.values())
            selected = self.races.choice([a for a,t in pending.items() if t == earliest])
            if len(actions) > 1 and selected is not None:
                self.log("timed_contest", player=selected[0], target=selected[1], ms=round(earliest))
            now = earliest
            del pending[selected]
            if selected is None:
                power = False
                self.use_power(player, power_card)
            else:
                self.grabbing(*selected, cue="timed")


def round_factory(seed, table):
    rng = Random(seed ^ 1262457)
    memory = [Random(rng.getrandbits(64)) for _ in range(4)]
    timing = Random(rng.getrandbits(64))
    return lambda *args: TimedRound(*args).configure(table, memory, timing)


def features(view, event, card=None):
    player = view.player
    offset = [(player+i)%4 for i in range(4)]
    average = unknown_mean(view.seen)
    scores = []
    data = [event==i for i in range(3)]
    hand_info = []
    for p in offset:
        hand = view.hands[p]
        known = [value(c) for c in hand if c is not None and c != VACANT]
        unknown = hand.count(None)
        score = sum(known)+unknown*average
        scores.append(score)
        hand_info.extend([
            score/24, unknown/4, len(known)/4, max(known,default=0)/20,
            min(known,default=0)/20, view.cumulative[p]/100, p==view.caller, view.out[p],
        ])
    top = view.top
    data.extend([
        min(view.turn,60)/60, (player-view.dealer)%4/3, player/3,
        (min(scores[1:])-scores[0])/24, average/15,
        (max(view.cumulative)-view.cumulative[player])/60,
        value(top)/20 if top is not None else 0, top is None,
        value(card)/20 if card is not None else 0, rank(card)/13 if card is not None else 0,
        sum(c is not None and c != VACANT and rank(c)==rank(card)
            for c in view.hands[player])/4 if card is not None else 0,
        len(getattr(view,"unlocated",()))/6, len(view.seen)/52,
    ])
    return np.array(data+hand_info,dtype=np.float32)


DIMS = (48, 32, 16, 3)


def training_examples():
    return [[], [], []]


class NeuralPlayer:
    """The net controls draw source, keep/discard, and call; remaining choices use the teacher."""

    def __init__(self, weights=None, examples=None):
        self.weights = weights
        self.examples = examples

    def __getattr__(self, name):
        if name in {"weights","examples"}:
            raise AttributeError(name)
        return getattr(TEACHER,name)

    def choose(self, view, event, default, card=None):
        x = features(view,event,card)
        if self.weights is None:
            if self.examples is not None:
                self.examples[event].append((x,int(default)))
            return default
        w1,b1,w2,b2,w3,b3 = self.weights
        hidden = np.maximum(x@w1+b1,0)
        enriched = np.maximum(hidden@w2+b2,0)
        return enriched@w3[:,event]+b3[event] >= 0

    def draw(self, view):
        if view.top is None:
            return "deck"
        default = self.weights is None and TEACHER.draw(view) == "discard"
        return "discard" if self.choose(view,0,default) else "deck"

    def play(self, view, card):
        if self.weights is None:
            slot = TEACHER.play(view,card)
            self.choose(view,1,slot is not None,card)
            return slot
        if not self.choose(view,1,False,card):
            return None
        return TEACHER.discard_swap(view)

    def call(self, view):
        if view.caller is not None or view.out[view.player]:
            return False
        if view.turn >= TEACHER.force_call_turn:
            return True
        default = self.weights is None and TEACHER.call(view)
        return self.choose(view,2,default)
