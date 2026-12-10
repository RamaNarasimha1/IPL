"""Rule and edge-case tests for the standalone auction engine."""

import unittest
from decimal import Decimal
from dataclasses import replace
from pathlib import Path

import pandas as pd

from auction_bot.config import DEFAULT_AUCTION_CONFIG as CONFIG
from auction_bot.core.engine import AuctionEngine, BidAction, PassAction
from auction_bot.core.models import Player, Team

ROOT = Path(__file__).resolve().parents[2]
PLAYERS = [Player.from_row(row) for row in pd.read_csv(
    ROOT / "mini_ipl_auction_players_70_real_names.csv"
).to_dict("records")]


def new_engine(players=None):
    return AuctionEngine(players or PLAYERS, AuctionEngine.make_teams(CONFIG), CONFIG)


class AuctionConfigTests(unittest.TestCase):
    def test_budget_increment_bands_and_base_pools(self):
        self.assertEqual(CONFIG.starting_budget_cr, Decimal("50"))
        self.assertEqual(CONFIG.increment_for(Decimal("1.99")), Decimal("0.10"))
        self.assertEqual(CONFIG.increment_for(Decimal("2.00")), Decimal("0.20"))
        self.assertEqual(CONFIG.increment_for(Decimal("4.99")), Decimal("0.20"))
        self.assertEqual(CONFIG.increment_for(Decimal("5.00")), Decimal("0.25"))
        self.assertEqual(CONFIG.base_price_for(next(p for p in PLAYERS if p.overall_rating < 70)), Decimal("0.20"))
        self.assertEqual(CONFIG.base_price_for(next(p for p in PLAYERS if 70 <= p.overall_rating < 80)), Decimal("1.00"))
        self.assertEqual(CONFIG.base_price_for(next(p for p in PLAYERS if p.overall_rating >= 80)), Decimal("2.00"))


class AuctionEngineTests(unittest.TestCase):
    def test_opens_lots_in_order_and_uses_rating_pool_base_price(self):
        engine = new_engine()
        first = engine.start_next_lot()
        self.assertEqual(first.player.auction_round, "R1 - Marquee")
        self.assertEqual(engine.legal_actions()["minimum_bid_cr"], CONFIG.base_price_for(first.player))
        for team_id in ("T1", "T2", "T3", "T4"):
            engine.submit_action(team_id, PassAction())
        second = engine.start_next_lot()
        self.assertEqual(second.player.auction_round, "R1 - Marquee")
        self.assertNotEqual(second.player.player_id, first.player.player_id)
        self.assertEqual(engine.current_actor.team_id, "T2")  # Starting seat rotates per lot.


    def test_players_shuffle_within_round_and_fixed_seed_repeats(self):
        seeded_config = replace(CONFIG, random_seed=37)
        again_config = replace(CONFIG, random_seed=37)
        other_seed_config = replace(CONFIG, random_seed=38)
        engine = AuctionEngine(PLAYERS, AuctionEngine.make_teams(seeded_config), seeded_config)
        again = AuctionEngine(PLAYERS, AuctionEngine.make_teams(again_config), again_config)
        other = AuctionEngine(PLAYERS, AuctionEngine.make_teams(other_seed_config), other_seed_config)
        sequence = [player.player_id for player in engine.players]
        self.assertEqual(sequence, [player.player_id for player in again.players])
        self.assertNotEqual(sequence, [player.player_id for player in other.players])
        self.assertEqual([p.auction_round for p in engine.players],
                         [round_name for round_name in dict.fromkeys(p.auction_round for p in PLAYERS)
                          for _ in range(sum(p.auction_round == round_name for p in PLAYERS))])
        for round_name in dict.fromkeys(p.auction_round for p in PLAYERS):
            randomized = [p.player_id for p in engine.players if p.auction_round == round_name]
            source = [p.player_id for p in PLAYERS if p.auction_round == round_name]
            self.assertNotEqual(randomized, source)

    def test_sold_lot_deducts_winning_price(self):
        engine = new_engine()
        state = engine.start_next_lot()
        opening = engine.legal_actions()["minimum_bid_cr"]
        engine.submit_action("T1", BidAction(opening))
        for team_id in ("T2", "T3", "T4"):
            engine.submit_action(team_id, PassAction("no bid"))
        self.assertEqual(state.status, "sold")
        self.assertEqual(state.result.winner_team_id, "T1")
        self.assertEqual(state.result.price_cr, opening)
        self.assertEqual(engine.teams[0].spent_cr, opening)
        self.assertEqual(engine.teams[0].remaining_budget_cr, Decimal("50") - opening)

    def test_raise_uses_increment_for_current_price_and_leader_can_win(self):
        engine = new_engine()
        state = engine.start_next_lot()
        opening = engine.legal_actions()["minimum_bid_cr"]
        engine.submit_action("T1", BidAction(opening))
        self.assertEqual(engine.current_actor.team_id, "T2")
        self.assertEqual(engine.legal_actions()["minimum_bid_cr"], opening + CONFIG.increment_for(opening))
        raise_to = engine.legal_actions()["minimum_bid_cr"]
        engine.submit_action("T2", BidAction(raise_to))
        for team_id in ("T3", "T4", "T1"):
            engine.submit_action(team_id, PassAction())
        self.assertEqual(state.result.winner_team_id, "T2")
        self.assertEqual(state.result.price_cr, raise_to)

    def test_all_pass_marks_lot_unsold(self):
        engine = new_engine()
        state = engine.start_next_lot()
        for team_id in ("T1", "T2", "T3", "T4"):
            engine.submit_action(team_id, PassAction())
        self.assertEqual(state.status, "unsold")
        self.assertIsNone(state.result.winner_team_id)
        self.assertIsNone(state.result.price_cr)

    def test_turn_order_is_enforced(self):
        engine = new_engine()
        engine.start_next_lot()
        with self.assertRaisesRegex(ValueError, "It is T1's turn"):
            engine.submit_action("T2", PassAction())

    def test_bid_over_budget_is_rejected(self):
        engine = new_engine()
        engine.start_next_lot()
        with self.assertRaisesRegex(ValueError, "budget or squad limit"):
            engine.submit_action("T1", BidAction(Decimal("50.01")))

    def test_team_cannot_buy_duplicate_or_overfill_squad(self):
        team = Team("T1", "Team", Decimal("50"))
        player = PLAYERS[0]
        team.buy(player, Decimal("1"))
        with self.assertRaisesRegex(ValueError, "Illegal purchase"):
            team.buy(player, Decimal("1"))
        full = Team("T2", "Full", Decimal("50"), squad=PLAYERS[:11])
        self.assertFalse(full.can_buy(PLAYERS[11], Decimal("1"), max_squad_size=11))

    def test_best_valid_seven_and_invalid_composition(self):
        valid = Team("T1", "Valid", Decimal("50"), squad=[
            next(p for p in PLAYERS if p.primary_role == "Batsman"),
            next(p for p in PLAYERS if p.primary_role == "Batsman" and p != next(q for q in PLAYERS if q.primary_role == "Batsman")),
            *[p for p in PLAYERS if p.primary_role == "Bowler"][:2],
            *[p for p in PLAYERS if p.primary_role == "All-rounder"][:2],
            next(p for p in PLAYERS if p.primary_role == "Wicketkeeper"),
        ])
        lineup = valid.select_best_valid_seven(CONFIG)
        self.assertIsNotNone(lineup)
        self.assertEqual(len(lineup), 7)
        invalid = Team("T2", "Invalid", Decimal("50"), squad=[p for p in PLAYERS if p.primary_role == "Batsman"][:7])
        self.assertIsNone(invalid.select_best_valid_seven(CONFIG))


    def test_best_seven_score_uses_configured_skill_weights(self):
        team = Team("T1", "Test", Decimal("50"), squad=[
            next(p for p in PLAYERS if p.primary_role == "Batsman"),
            next(p for p in PLAYERS if p.primary_role == "Batsman" and p.player_id != next(q for q in PLAYERS if q.primary_role == "Batsman").player_id),
            *[p for p in PLAYERS if p.primary_role == "Bowler"][:2],
            *[p for p in PLAYERS if p.primary_role == "All-rounder"][:2],
            next(p for p in PLAYERS if p.primary_role == "Wicketkeeper"),
        ])
        lineup = team.select_best_valid_seven(CONFIG)
        self.assertIsNotNone(lineup)
        self.assertAlmostEqual(team.best_valid_seven_score(CONFIG),
                               Team.lineup_score(lineup, CONFIG.evaluation_weights))
        self.assertAlmostEqual(team.evaluate_roster_value(CONFIG), team.best_valid_seven_score(CONFIG))

    def test_engine_rejects_fewer_than_four_teams_and_supports_seven(self):
        with self.assertRaisesRegex(ValueError, "between 4 and 10"):
            AuctionEngine(PLAYERS, AuctionEngine.make_teams(CONFIG)[:3], CONFIG)
        seven_names = ("You", "Agg", "Econ", "TB", "ATB", "SpoilerA", "SpoilerB")
        seven_engine = AuctionEngine(PLAYERS, AuctionEngine.make_teams(CONFIG, seven_names), CONFIG)
        self.assertEqual(len(seven_engine.teams), 7)


    def test_agent_runner_completes_all_lots_with_public_observations(self):
        from auction_bot.core.runner import run_auction

        engine = new_engine()
        observed = {"count": 0}

        def pass_agent(observation):
            observed["count"] += 1
            self.assertTrue(observation.player.base_price_cr > 0)
            source = engine.current_lot.player.ratings
            self.assertEqual(observation.player.ratings, source)  # Plain callbacks represent exact human view.
            return PassAction("baseline smoke policy")

        agents = {team.team_id: pass_agent for team in engine.teams}
        results = run_auction(engine, agents)
        self.assertTrue(engine.finished)
        self.assertEqual(len(results), 70)
        self.assertTrue(all(result.status == "unsold" for result in results))
        self.assertEqual(observed["count"], 70 * 4)

    def test_team_can_reenter_after_passing_when_another_team_bids(self):
        engine = new_engine()
        state = engine.start_next_lot()
        opening = engine.legal_actions()["minimum_bid_cr"]
        # T1 passes initially instead of opening
        engine.submit_action("T1", PassAction("wait and see"))
        # T2 opens, T3 and T4 pass
        engine.submit_action("T2", BidAction(opening))
        engine.submit_action("T3", PassAction())
        engine.submit_action("T4", PassAction())
        # T1 should be able to jump back in and outbid T2
        self.assertEqual(state.current_actor_id, "T1")
        raise_to = engine.legal_actions("T1")["minimum_bid_cr"]
        engine.submit_action("T1", BidAction(raise_to))
        for team_id in ("T2", "T3", "T4"):
            engine.submit_action(team_id, PassAction())
        self.assertEqual(state.status, "sold")
        self.assertEqual(state.result.winner_team_id, "T1")
        self.assertEqual(state.result.price_cr, raise_to)

    def test_permanent_pass_opts_out_for_entire_lot(self):
        engine = new_engine()
        state = engine.start_next_lot()
        opening = engine.legal_actions()["minimum_bid_cr"]
        engine.submit_action("T1", PassAction("skip lot", permanent=True))
        engine.submit_action("T2", BidAction(opening))
        engine.submit_action("T3", PassAction())
        engine.submit_action("T4", PassAction())
        self.assertEqual(state.status, "sold")
        self.assertEqual(state.result.winner_team_id, "T2")

    def test_close_current_lot_and_ignore_turn_legal_actions(self):
        engine = new_engine()
        state = engine.start_next_lot()
        opening = engine.legal_actions("T3", ignore_turn=True)["minimum_bid_cr"]
        state.current_actor_id = "T3"
        engine.submit_action("T3", BidAction(opening))
        engine.close_current_lot()
        self.assertEqual(state.status, "sold")
        self.assertEqual(state.result.winner_team_id, "T3")
        self.assertEqual(state.result.price_cr, opening)


if __name__ == "__main__":
    unittest.main()
