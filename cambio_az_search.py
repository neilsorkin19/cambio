"""Policy-guided root search over sampled hidden Cambio states."""

from math import sqrt
from random import Random

from cambio_az_belief import sample_round
from cambio_engine import N_PLAYERS, VACANT, value
from cambio_neural import TEACHER, features


DRAW, PLAY, CALL = range(3)
ROLLOUT_TURNS = 16


def terminal_reward(state, seat):
    scores = [sum(value(card) for card in hand if card != VACANT) for hand in state.hands]
    if state.caller is not None and scores[state.caller] > min(scores):
        scores[state.caller] += 10
    return float(scores[seat] == min(scores))


class DirectPlayer:
    """Use the policy heads for three decisions and the existing rules for the rest."""

    def __init__(self, model, rng=None, explore=False, heads=(DRAW, PLAY, CALL)):
        self.model = model
        self.rng = rng if rng is not None else Random(0)
        self.explore = explore
        self.heads = heads

    def __getattr__(self, name):
        return getattr(TEACHER, name)

    def choose(self, view, head, teacher_action, card=None):
        if self.model is None or head not in self.heads:
            return teacher_action
        probability, _ = self.model.predict(features(view, head, card), head)
        if self.explore:
            return self.rng.random() < probability
        return probability >= 0.5

    def draw(self, view):
        if view.top is None:
            return "deck"
        keep = self.choose(view, DRAW, TEACHER.draw(view) == "discard")
        return "discard" if keep else "deck"

    def play(self, view, card):
        slot = TEACHER.play(view, card)
        if self.choose(view, PLAY, slot is not None, card):
            return slot if slot is not None else TEACHER.discard_swap(view)
        return None

    def call(self, view):
        if view.caller is not None or view.out[view.player]:
            return False
        if view.turn >= TEACHER.force_call_turn:
            return True
        return self.choose(view, CALL, TEACHER.call(view))


def maybe_call(state, player):
    if state.caller is None and not state.out[player]:
        if state.policies[player].call(state.view(player)):
            state.declare(player)


def rollout(state, player, head, action, card, seat, model, max_turns, policies):
    """Finish the root move and let observation-only policies play the continuation."""
    state.policies = policies
    if head == DRAW:
        state.play_draw(player, "discard" if action else "deck")
        maybe_call(state, player)
    elif head == PLAY:
        view = state.view(player)
        slot = TEACHER.play(view, card) if action else None
        if action and slot is None:
            slot = TEACHER.discard_swap(view)
        state.finish_turn(player, card, False, slot)
        maybe_call(state, player)
    elif action:
        state.declare(player)

    for offset in range(400):
        if state.final_queue == [] or all(state.out):
            return terminal_reward(state, seat)
        if model is not None and offset >= max_turns and state.caller is None:
            view = state.view(seat)
            return model.predict(features(view, CALL), CALL)[1]
        if state.final_queue is not None:
            while state.final_queue and state.out[state.final_queue[0]]:
                state.final_queue.pop(0)
            if not state.final_queue:
                return terminal_reward(state, seat)
            player = state.final_queue.pop(0)
        else:
            player = (player + 1) % N_PLAYERS
            while state.out[player]:
                player = (player + 1) % N_PLAYERS
        state.take_turn(player)
        maybe_call(state, player)
    raise RuntimeError("Search rollout exceeded the game's turn limit")


class SearchPlayer(DirectPlayer):
    def __init__(self, model, rng, simulations=8, explore=False, records=None):
        super().__init__(model, rng, explore)
        if simulations < 2:
            raise ValueError("Root search requires at least two simulations")
        self.simulations = simulations
        self.records = records
        self.state = None
        self.rollout_policy = DirectPlayer(model)
        self.rollout_players = (self.rollout_policy,) * N_PLAYERS

    def bind(self, round_state, seat):
        self.state = round_state
        self.seat = seat

    def choose(self, view, head, teacher_action, card=None):
        if self.state is None or view.player != self.seat:
            raise RuntimeError("Bind a search player to its seat before play")
        if head == DRAW and not self.state.deck and len(self.state.discards) == 1:
            return True  # The engine forces the last remaining drawable card.
        x = features(view, head, card)
        if self.model is None:
            prior = 0.70 if teacher_action else 0.30
        else:
            prior = self.model.predict(x, head)[0]
        prior = min(0.90, max(0.10, prior))
        if self.explore:
            prior = 0.85 * prior + 0.15 * self.rng.random()
        priors = (1 - prior, prior)
        visits = [0, 0]
        totals = [0., 0.]
        first_seed = self.rng.getrandbits(64)
        for i in range(self.simulations):
            if i < 2:
                action = i
                seed = first_seed
            else:
                action = max(range(2), key=lambda a: (
                    totals[a] / visits[a] + 1.25 * priors[a] * sqrt(i) / (1 + visits[a]),
                    priors[a],
                ))
                seed = self.rng.getrandbits(64)
            state = sample_round(self.state, self.seat, Random(seed), drawn=card)
            reward = rollout(state, self.seat, head, action, card, self.seat, self.model,
                             ROLLOUT_TURNS, self.rollout_players)
            totals[action] += reward
            visits[action] += 1
        probability = visits[1] / self.simulations
        if self.records is not None:
            self.records.append((x, head, probability))
        if self.explore:
            if self.rng.random() < 0.15:
                return self.rng.random() < probability
        return max(range(2), key=lambda a: (visits[a], totals[a] / visits[a], priors[a])) == 1
