"""Deterministic checks for the experimental Cambio reaction windows."""

from random import Random
from unittest import TestCase

from cambio_engine import VACANT
from cambio_policy import BASELINE
from cambio_timed_reactions import timed_round_factory


class ScriptedPolicy:
    def __init__(self, reaction=lambda view, context: None):
        self.reaction = reaction

    def __getattr__(self, name):
        return getattr(BASELINE, name)

    def draw(self, view):
        return "deck"

    def play(self, view, card):
        return None

    def power(self, view, card):
        return 2 if view.player == 0 else None

    def react(self, view, context):
        return self.reaction(view, context)


class TimedReactionTests(TestCase):
    def make_round(self, policies, slots=4):
        create_round = timed_round_factory(16, slots=slots)
        state = create_round(policies, Random(17), Random(18), (0, 0, 0, 0), 0, False, True)
        state.hands = [[0, 4, 25, 8], [33, 16, 21, 29], [34, 37, 41, 45], [2, 6, 10, 14]]
        held = {card for hand in state.hands for card in hand}
        state.deck = [card for card in range(52) if card not in held and card != 24] + [24]
        return state

    def assert_conserved(self, state):
        held = [card for hand in state.hands for card in hand if card != VACANT]
        self.assertEqual(sorted(held + state.deck + state.discards), list(range(52)))

    def test_all_players_can_pass_then_react_after_the_power(self):
        observations = [[] for _ in range(4)]

        def react(view, context):
            observed = view.hands[0][2]
            observations[view.player].append(observed)
            if view.player == 0 and observed == 25:
                self.assertIn((0, 2), context["legal_targets"])
                return (0, 2)
            return None

        state = self.make_round([ScriptedPolicy(react) for _ in range(4)])
        state.take_turn(0)
        turn_events = [item["event"] for item in state.trace if item["turn"] == 1]
        self.assertLess(turn_events.index("own_peek"), turn_events.index("match"))
        self.assertEqual(state.hands[0][2], VACANT)
        self.assertIn(None, observations[0])
        self.assertIn(25, observations[0])
        for rival in observations[1:]:
            self.assertGreaterEqual(len(rival), 2)
            self.assertNotIn(25, rival)
        self.assert_conserved(state)

    def test_known_wrong_grab_takes_a_face_down_penalty(self):
        attempted = []

        def react(view, context):
            if attempted:
                return None
            self.assertIn((1, 0), context["legal_targets"])
            self.assertEqual(view.hands[1][0], 33)
            attempted.append(True)
            return (1, 0)

        policies = [ScriptedPolicy(), ScriptedPolicy(react), ScriptedPolicy(), ScriptedPolicy()]
        state = self.make_round(policies)
        state.take_turn(0)
        self.assertEqual(state.counts["wrong_grab"], 1)
        self.assertEqual(state.counts["deliberate_wrong_grab"], 1)
        self.assertEqual(state.counts["deck_penalty"], 1)
        self.assertEqual(state.hands[1][0], 33)
        self.assertEqual(len(state.hands[1]), 5)
        for player in range(4):
            view = state.view(player)
            self.assertIsNone(view.hands[1][4])
            self.assertEqual(view.hands[1][0], 33)
        self.assert_conserved(state)

    def test_all_passes_still_consume_each_slot_before_next_draw(self):
        events = []

        class PassingPolicy(ScriptedPolicy):
            def draw(self, view):
                events.append(("draw", view.player, view.turn))
                return "deck"

            def react(self, view, context):
                events.append(("pass", view.player, view.turn))
                return None

        state = self.make_round([PassingPolicy() for _ in range(4)], slots=2)
        state.take_turn(0)
        state.take_turn(1)
        next_draw = events.index(("draw", 1, 2))
        self.assertEqual(events[0], ("draw", 0, 1))
        self.assertCountEqual(events[1:next_draw],
                              [("pass", player, 1) for player in range(4)] * 2)
        self.assert_conserved(state)

    def test_queen_peek_leaves_the_match_as_a_separate_decision(self):
        class QueenPolicy(ScriptedPolicy):
            def power(self, view, card):
                return (1, 0)

            def grab(self, view):
                return (1, 0) if view.hands[1][0] == 45 else None

        state = self.make_round([QueenPolicy(), ScriptedPolicy(), ScriptedPolicy(), ScriptedPolicy()])
        state.hands[1][0], state.hands[2][3] = state.hands[2][3], state.hands[1][0]
        index = state.deck.index(44)
        state.deck[index], state.deck[-1] = state.deck[-1], state.deck[index]
        state.take_turn(0)
        self.assertEqual(state.counts["opponent_peek"], 1)
        self.assertEqual(state.view(0).hands[1][0], 45)
        self.assertEqual(state.counts["match"], 0)
        self.assert_conserved(state)
