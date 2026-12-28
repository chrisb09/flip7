"""Deterministic publisher-rules fixtures; run: python3 -m unittest discover -s paper -p 'test_interleaved.py'."""

import random
import unittest
from collections import Counter

import interleaved as rules


class Stay:
    def draw_card(self, hand, player, others):
        return False


class Hit:
    def draw_card(self, hand, player, others):
        return True


class RulesTests(unittest.TestCase):
    def game(self, cards, strategies=None):
        return rules.Game(strategies or [Stay(), Stay()], deck=cards,
                          rng=random.Random(1))

    def prepare(self, hands, strategies=None, deck=()):
        game = self.game(deck, strategies or [Hit() for _ in hands])
        game.players = [rules.Player(i, s, hand=list(hand))
                        for i, (s, hand) in enumerate(zip(game.strategies, hands))]
        return game

    def test_physical_deck_and_scoring(self):
        self.assertEqual(len(rules.CARDS), 94)
        self.assertEqual(Counter(rules.CARDS)[12], 12)
        self.assertEqual(rules.hand_score([12, 11, "x2", "+10"]), 56)
        self.assertEqual(rules.hand_score(["x2", "+4"]), 4)

    def test_mandatory_opening_then_interleaved_hits(self):
        events = []

        class Once:
            def reset_round(self):
                self.n = 0

            def draw_card(self, hand, player, others):
                events.append((player.id, tuple(hand), tuple(others[0].hand)))
                self.n += 1
                return self.n == 1

        game = self.game([1, 2, 3, 4], [Once(), Once()])
        self.assertEqual(game.play_round(), [4, 6])
        self.assertEqual([e[0] for e in events], [0, 1, 0, 1])
        self.assertEqual(events[1][2], (1, 3))

    def test_rotation_persistence_and_round_reset(self):
        game = self.game([1, 2, 3, 4])
        self.assertEqual(game.play_round(), [1, 2])
        self.assertEqual(game.play_round(), [4, 3])
        self.assertEqual(game.dealer, 0)
        self.assertEqual(game.reshuffles, 0)
        self.assertEqual(len(game.discard), 4)

    def test_opening_action_pauses_deal_and_empty_must_hit(self):
        game = self.game(["Flip Three", 1, 2, 3, 4, 5])
        self.assertEqual(game.play_round(), [5, 10])
        self.assertEqual(game.players[1].hand, [1, 2, 3, 4])
        self.assertEqual(game.players[1].displayed, ["Flip Three"])

    def test_opening_freeze_skips_inactive_recipient(self):
        game = self.game(["Freeze", 7])
        self.assertEqual(game.play_round(), [7, 0])
        self.assertTrue(game.players[1].frozen)

    def test_last_active_freezes_self(self):
        game = self.prepare([[2], [3]])
        game.players[1].round_done = True
        game._receive(game.players[0], "Freeze")
        self.assertTrue(game.players[0].frozen)
        self.assertEqual(game.players[0].displayed, ["Freeze"])

    def test_forced_sc_immediate_and_actions_deferred(self):
        game = self.prepare([[10], [4]], deck=["Freeze", "Second Chance", 10])
        game._forced_three(game.players[0])
        self.assertFalse(game.players[0].busted)
        self.assertEqual(game.discard, ["Second Chance", 10])
        self.assertTrue(game.players[1].frozen)
        self.assertEqual(game.players[1].displayed, ["Freeze"])

    def test_forced_actions_cancel_on_bust(self):
        game = self.prepare([[10], [4]], deck=["Freeze", 10, 2])
        game._forced_three(game.players[0])
        self.assertTrue(game.players[0].busted)
        self.assertFalse(game.players[1].frozen)
        self.assertEqual(game.players[0].displayed, ["Freeze", 10])
        self.assertEqual(list(reversed(game.deck)), [2])

    def test_nested_flip_three_after_remaining_original_draws(self):
        game = self.prepare([[10], [4]], deck=["Flip Three", 2, 3, 5, 6, 7])
        game._forced_three(game.players[0])
        self.assertEqual(game.players[0].hand, [2, 3, 10])
        self.assertEqual(game.players[1].hand, [4, 5, 6, 7])
        self.assertEqual(game.players[1].displayed, ["Flip Three"])

    def test_nested_flip_three_bust_cancels_pending_freeze(self):
        game = self.game(["Flip Three", "Flip Three", 5, "Freeze", 4,
                          "Flip Three", 6, 5, 3], [Stay(), Stay(), Stay()])
        self.assertEqual(game.play_round(), [10, 0, 3])
        self.assertTrue(game.players[1].busted)
        self.assertFalse(game.players[0].frozen)

    def test_deferred_actions_follow_draw_order(self):
        game = self.prepare([[10], [4]], deck=["Freeze", "Flip Three", 2, 3, 5, 6])
        game._forced_three(game.players[0])
        self.assertTrue(game.players[1].frozen)
        self.assertEqual(game.players[0].hand, [2, 3, 5, 6, 10])
        self.assertEqual(game.players[0].displayed, ["Flip Three"])

    def test_seventh_number_stops_everything_immediately(self):
        game = self.prepare([[1, 2, 3, 4, 5, 6], [10]],
                            deck=["Freeze", 7, 8])
        game._forced_three(game.players[0])
        self.assertEqual(game.flip7_player, 0)
        self.assertTrue(all(p.round_done for p in game.players))
        self.assertFalse(game.players[1].frozen)
        self.assertEqual(list(reversed(game.deck)), [8])

    def test_extra_sc_legal_lowest_target_or_discard(self):
        game = self.prepare([[12, "Second Chance"], [2], [3, "Second Chance"]])
        game._receive(game.players[0], "Second Chance")
        self.assertIn("Second Chance", game.players[1].hand)
        game._receive(game.players[0], "Second Chance")
        self.assertEqual(game.discard, ["Second Chance"])

    def test_refill_only_actual_discard_not_busted_or_actions(self):
        game = self.prepare([[10], [4]], deck=[10])
        game._receive(game.players[0], game._draw())
        game.players[1].displayed = ["Freeze"]
        game.discard = [2]
        self.assertEqual(game._draw(), 2)
        self.assertEqual(game.players[0].displayed, [10])
        self.assertEqual(game.players[1].displayed, ["Freeze"])
        self.assertEqual(game.reshuffles, 1)

    def test_sc_cancelled_cards_immediately_recyclable(self):
        game = self.prepare([[10, "Second Chance"], [4]], deck=[10])
        game._receive(game.players[0], game._draw())
        self.assertCountEqual([game._draw(), game._draw()], ["Second Chance", 10])

    def test_zero_policy_scores_public_hands_and_reset(self):
        class Inspect(Stay):
            resets = 0

            def reset_round(self):
                self.resets += 1

            def draw_card(self, hand, player, others):
                assert player.score == 0 and all(p.score == 0 for p in others)
                assert others[0].hand
                return False

        policies = [Inspect(), Inspect()]
        game = self.game([1, 2, 3, 4], policies)
        game.play_round()
        game.play_round()
        self.assertEqual([p.resets for p in policies], [2, 2])
        self.assertEqual(game.scores, [5, 5])

    def test_all_players_continue_tie_even_trailer_can_win(self):
        game = self.game([])
        increments = iter([[200, 200, 198], [0, 0, 12]])
        game.scores = [0, 0, 0]

        def fake_round():
            game.scores = [a + b for a, b in zip(game.scores, next(increments))]
            game.rounds += 1

        game.play_round = fake_round
        result = game.play()
        self.assertEqual(result["winner_ids"], [2])
        self.assertEqual(result["rounds_played"], 2)
        self.assertEqual(result["tie_rounds"], 1)
        self.assertTrue(result["overtook"])

    def test_coin_targets_are_legal_and_policy_rng_does_not_move_deck(self):
        Coin = type("Coin_Flip_Strategy", (Hit,), {})
        game = self.prepare([[12, "Second Chance"], [2], [3, "Second Chance"]],
                            [Coin(), Stay(), Stay()])
        deck_state = game.rng.getstate()
        random.seed(9)
        targets = {game._target(game.players[0]).id for _ in range(40)}
        self.assertEqual(targets, {0, 1, 2})
        self.assertEqual(game._target(game.players[0], second_chance=True).id, 1)
        self.assertEqual(game.rng.getstate(), deck_state)

    def test_full_games_conserve_cards_reproduce_and_have_unique_winner(self):
        for seed in range(12):
            game = rules.Game([Hit(), Hit(), Stay()], rng=random.Random(seed))
            result = game.play()
            physical = game.deck + game.discard
            self.assertEqual(Counter(physical), Counter(rules.CARDS))
            self.assertEqual(len(result["winner_ids"]), 1)
            self.assertGreaterEqual(max(result["scores"]), 200)
            other = rules.Game([Hit(), Hit(), Stay()], rng=random.Random(seed)).play()
            self.assertEqual(result, other)

    def test_notebook_policy_semantics_and_legacy_no_action_fixture(self):
        import bracket
        import reproduce

        ns = reproduce.load_notebook_namespace(reproduce.DEFAULT_NB)
        self.assertEqual(rules.CARDS, ns["all_cards"])
        # Paired mode uses the historical first-round shuffle seed explicitly.
        initial = ns["all_cards"].copy()
        random.Random(801726).shuffle(initial)
        same = rules.Game([Stay(), Stay()], rng=random.Random(801726))
        self.assertEqual(same.deck, initial)
        plain = bracket.make_factory(ns, bracket.POLICIES[5])()
        self.assertTrue(plain._draw_card([12, 11]))
        self.assertFalse(plain._draw_card([12, 11, 3]))
        self.assertFalse(plain._draw_card([12, 11, 3, "Second Chance"]))
        self.assertFalse(plain._draw_card([12, 11, "+4"]))
        self.assertFalse(plain._draw_card([12, 11, "x2"]))
        gemini = ns["Gemini_Second_Chance_Strategy"]()
        self.assertEqual(gemini._draw_card([12, 8]),
                         (20 ** 2 + 12 ** 2 + 8 ** 2) < 650)
        self.assertFalse(gemini._draw_card([12, 11]))
        self.assertTrue(gemini._draw_card([12, 11, "Second Chance"]))
        self.assertFalse(gemini._draw_card([12, 8, "+10"]))
        self.assertFalse(gemini._draw_card([12, 8, "x2"]))
        # With always-hit policies, no action and no depletion, mandatory
        # opening/interleaving alter routing but not two independent busts.
        cards = [10, 10, 10, 10]
        legacy = [ns["Player"](i, Hit()) for i in range(2)]
        for player in legacy:
            for card in [10, 10]:
                ns["draw_and_resolve"](card, player, legacy)
        game = self.game(cards, [Hit(), Hit()])
        self.assertEqual(game.play_round(), [0, 0])
        self.assertEqual([p.busted for p in game.players],
                         [p.busted for p in legacy])

    def test_controlled_se_uses_within_game_focal_minus_mean_copies(self):
        import matchups
        from statistics import mean, stdev

        # Three possible unique winners: focal +1, either opponent -1/2.
        wins = [1, -.5, -.5, 1, -.5, -.5]
        scores = [8, -2, 4, -6, 0, 2]
        for values in (wins, scores):
            estimate, se = matchups.mean_se(sum(values), sum(v*v for v in values), len(values))
            self.assertAlmostEqual(estimate, mean(values))
            self.assertAlmostEqual(se, stdev(values) / len(values)**.5)

    def test_bracket_standard_errors_use_bracket_clusters(self):
        import bracket
        from statistics import stdev

        data = []
        for i in range(6):
            advances = [1] * 6
            advances[i] = 2
            advances[(i+1) % 6] = 0
            data.append((advances, i, 60, 0, 0, 0, 10, 0, 0, 0, 210))
        rows, stats = bracket.summarize(data)
        self.assertEqual(stats["total_games"], 42)
        for row in rows:
            idx = [p[0] for p in bracket.POLICIES].index(row["policy"])
            props = [d[0][idx]/6 for d in data]
            flags = [int(d[1] == idx) for d in data]
            self.assertAlmostEqual(row["advance_se_pp"], 100*stdev(props)/6**.5)
            self.assertAlmostEqual(row["title_se_pp"], 100*stdev(flags)/(6*6**.5))
            conditional = sum(flags)/sum(d[0][idx] for d in data)
            residuals = [w-conditional*d[0][idx] for w, d in zip(flags, data)]
            expected = (6/5*sum(r*r for r in residuals))**.5/sum(d[0][idx] for d in data)
            self.assertAlmostEqual(row["cond_win_se_pp"], 100*expected)


if __name__ == "__main__":
    unittest.main()
