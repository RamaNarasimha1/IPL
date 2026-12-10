"""Tests for public ratings, bounded bot perception, and Phase 3 policies."""

import unittest
from dataclasses import replace, fields
from decimal import Decimal
from pathlib import Path

import pandas as pd

from auction_bot.agents import (
    AdaptiveTeamBuilderBidder, AggressiveBidder, EconomistBidder, RandomLegalBidder, TeamBuilderBidder,
    build_four_seat_agents,
)
from auction_bot.core.engine import BidAction, PassAction
from auction_bot.config import DEFAULT_AUCTION_CONFIG
from auction_bot.core.engine import AuctionEngine, PassAction
from auction_bot.core.models import Player
from auction_bot.core.runner import OpponentTracker, RemainingSupply, make_observation

ROOT = Path(__file__).resolve().parents[2]
PLAYERS = [Player.from_row(row) for row in pd.read_csv(
    ROOT / "mini_ipl_auction_players_70_real_names.csv"
).to_dict("records")]


class RatingVisibilityTests(unittest.TestCase):
    def setUp(self):
        self.config = replace(DEFAULT_AUCTION_CONFIG, random_seed=234)
        self.engine = AuctionEngine(PLAYERS, AuctionEngine.make_teams(self.config), self.config)
        self.engine.start_next_lot()

    def test_human_observation_sees_exact_ratings(self):
        observation = make_observation(self.engine)
        self.assertEqual(observation.player.ratings, self.engine.current_lot.player.ratings)

    def test_bot_ratings_are_bounded_repeatable_and_team_specific(self):
        player = self.engine.current_lot.player
        original = player.ratings
        first = make_observation(self.engine, 0.10).player.ratings
        again = make_observation(self.engine, 0.10).player.ratings
        over_limit = make_observation(self.engine, 0.50).player.ratings
        self.assertEqual(first, again)
        self.assertEqual(first, over_limit)  # Noise is capped by the auction config.
        for item in fields(original):
            raw = getattr(original, item.name)
            observed = getattr(first, item.name)
            self.assertGreaterEqual(observed, max(0, raw * 0.90) - 1e-9)
            self.assertLessEqual(observed, min(100, raw * 1.10) + 1e-9)
        self.engine.submit_action("T1", PassAction())
        second_bot = make_observation(self.engine, 0.10).player.ratings
        self.assertNotEqual(first, second_bot)


    def test_remaining_supply_excludes_current_lot_and_marginal_value_matches_team_model(self):
        config = replace(DEFAULT_AUCTION_CONFIG, random_seed=71)
        engine = AuctionEngine(PLAYERS, AuctionEngine.make_teams(config), config)
        state = engine.start_next_lot()
        observation = make_observation(engine, include_marginal=True)
        self.assertEqual(observation.remaining_supply.remaining_players, 69)
        self.assertEqual(sum(count for _, count in observation.remaining_supply.role_counts), 69)
        own_team = engine.teams[0]
        expected = own_team.marginal_value(state.player, config)
        self.assertAlmostEqual(observation.marginal_team_value, expected)

    def test_config_rejects_noise_above_ten_percent(self):
        with self.assertRaisesRegex(ValueError, "10 percent"):
            replace(DEFAULT_AUCTION_CONFIG, max_bot_rating_noise_pct=0.1001)


class BaselinePolicyTests(unittest.TestCase):
    def test_personalities_have_distinct_valuation_multipliers(self):
        config = replace(DEFAULT_AUCTION_CONFIG, random_seed=51)
        engine = AuctionEngine(PLAYERS, AuctionEngine.make_teams(config), config)
        engine.start_next_lot()
        observation = make_observation(engine, 0.10, include_marginal=True)
        aggressive = AggressiveBidder(config).value_ceiling(observation)
        economist = EconomistBidder(config).value_ceiling(observation)
        team_builder = TeamBuilderBidder(config).value_ceiling(observation)
        self.assertGreater(aggressive, economist)
        self.assertGreater(team_builder, economist)
        self.assertLessEqual(AggressiveBidder(config).rating_noise_pct, 0.10)
        midpoint = (aggressive + economist) / 2
        challenge = replace(observation, minimum_bid_cr=midpoint, can_bid=True)
        self.assertIsInstance(AggressiveBidder(config).choose_action(challenge), BidAction)
        self.assertIsInstance(EconomistBidder(config).choose_action(challenge), PassAction)


    def test_fourth_seat_is_random_personality_or_exact_human_callback(self):
        config = replace(DEFAULT_AUCTION_CONFIG, random_seed=61)
        teams = AuctionEngine.make_teams(config)
        policies = build_four_seat_agents(teams, config, seed=61, seat_rotation=1)
        self.assertEqual(type(policies["T1"]), EconomistBidder)
        self.assertEqual(type(policies["T2"]), TeamBuilderBidder)
        self.assertEqual(type(policies["T3"]), AggressiveBidder)
        self.assertIn(type(policies["T4"]), (AggressiveBidder, EconomistBidder, TeamBuilderBidder))
        human = lambda observation: PassAction("human pass")
        human_policies = build_four_seat_agents(teams, config, seed=61, fourth_seat="human", human_agent=human)
        self.assertIs(human_policies["T4"], human)

    def test_random_legal_baseline_returns_legal_minimum(self):
        config = replace(DEFAULT_AUCTION_CONFIG, random_seed=63)
        engine = AuctionEngine(PLAYERS, AuctionEngine.make_teams(config), config)
        engine.start_next_lot()
        observation = make_observation(engine, 0.10)
        action = RandomLegalBidder(config, seed=63, bid_probability=1.0).choose_action(observation)
        self.assertIsInstance(action, BidAction)
        self.assertEqual(action.amount_cr, observation.minimum_bid_cr)


    def test_opponent_model_uses_public_history_and_adapts_after_five_turns(self):
        config = replace(DEFAULT_AUCTION_CONFIG, random_seed=88)
        engine = AuctionEngine(PLAYERS, AuctionEngine.make_teams(config), config)
        engine.start_next_lot()
        observation = make_observation(engine)
        adaptive = AdaptiveTeamBuilderBidder(config)
        initial_value = adaptive.value_ceiling(observation)
        tracker = OpponentTracker(tuple(team.team_id for team in engine.teams), config.starting_budget_cr)
        role = observation.player.primary_role
        base = observation.player.base_price_cr
        for _ in range(4):
            tracker.observe_action("T2", role, base, BidAction(base * Decimal("1.5")))
        early = make_observation(engine, opponent_tracker=tracker)
        self.assertEqual(adaptive.value_ceiling(early), initial_value)
        other_role = "Bowler" if role != "Bowler" else "Batsman"
        for _ in range(2):
            tracker.observe_action("T2", other_role, base, PassAction())
        tracker.observe_winning_lot("T2", role, base, base * Decimal("1.5"))
        learned = make_observation(engine, opponent_tracker=tracker)
        profile = next(item for item in learned.opponents if item.team_id == "T2")
        self.assertEqual(profile.turns_seen, 6)
        self.assertEqual(profile.wins, 1)
        self.assertEqual(profile.max_observed_bid_cr, base * Decimal("1.5"))
        self.assertGreater(profile.role_bid_rate(role), profile.bidding_frequency)
        self.assertGreater(adaptive.value_ceiling(learned), initial_value)
        self.assertLessEqual(adaptive.value_ceiling(learned), initial_value * Decimal("1.10"))


    def test_bot_refuses_candidate_when_remaining_supply_cannot_finish_roles(self):
        config = replace(DEFAULT_AUCTION_CONFIG, random_seed=89)
        engine = AuctionEngine(PLAYERS, AuctionEngine.make_teams(config), config)
        engine.start_next_lot()
        observation = make_observation(engine)
        impossible_supply = RemainingSupply(
            remaining_players=69,
            role_counts=(("Batsman", 69),),
            batting_capable=69,
            bowling_capable=0,
            wicketkeepers=0,
            round_counts=(("test", 69),),
        )
        blocked = replace(observation, remaining_supply=impossible_supply)
        self.assertFalse(TeamBuilderBidder._can_complete_roles(blocked, config))

    def test_team_builder_values_missing_roles_more(self):
        config = replace(DEFAULT_AUCTION_CONFIG, random_seed=55)
        engine = AuctionEngine(PLAYERS, AuctionEngine.make_teams(config), config)
        engine.start_next_lot()
        observation = make_observation(engine, 0.0, include_marginal=True)
        team_builder = TeamBuilderBidder(config)
        missing_role_value = team_builder.value_ceiling(observation)
        own = next(t for t in observation.teams if t.team_id == observation.current_actor_id)
        satisfied = replace(own, batting_capable_count=3, bowling_capable_count=3, wicketkeeper_count=1)
        full_coverage_observation = replace(
            observation,
            teams=tuple(satisfied if team.team_id == own.team_id else team for team in observation.teams),
        )
        covered_role_value = team_builder.value_ceiling(full_coverage_observation)
        self.assertGreater(missing_role_value, covered_role_value)


if __name__ == "__main__":
    unittest.main()
