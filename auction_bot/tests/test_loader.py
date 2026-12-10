import unittest
from pathlib import Path

import pandas as pd

from auction_bot.data.loader import load_players, validate_players

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "mini_ipl_auction_players_70_real_names.csv"


class PlayerDataTests(unittest.TestCase):
    def setUp(self):
        self.players = pd.read_csv(CSV)

    def test_supplied_csv_loads_and_validates(self):
        loaded = load_players(CSV)
        report = validate_players(loaded)
        self.assertTrue(report.valid, report.format())
        self.assertEqual(len(loaded), 70)
        self.assertEqual(loaded["player_id"].nunique(), 70)

    def test_expected_role_counts(self):
        report = validate_players(self.players)
        self.assertEqual(report.role_counts, {
            "Batsman": 20, "Bowler": 20, "All-rounder": 15, "Wicketkeeper": 15,
        })

    def test_missing_value_is_reported(self):
        self.players.loc[0, "player_name"] = None
        report = validate_players(self.players)
        self.assertFalse(report.valid)
        self.assertTrue(any("missing" in error.lower() for error in report.errors))

    def test_duplicate_id_is_reported(self):
        self.players.loc[1, "player_id"] = self.players.loc[0, "player_id"]
        report = validate_players(self.players)
        self.assertTrue(any("duplicate" in error.lower() for error in report.errors))

    def test_capability_mismatch_is_reported(self):
        self.players.loc[0, "bowling_capable"] = True
        report = validate_players(self.players)
        self.assertEqual(report.capability_mismatches, 1)

    def test_out_of_range_rating_is_reported(self):
        self.players.loc[0, "overall_rating_synthetic"] = 101
        report = validate_players(self.players)
        self.assertTrue(any("between 0 and 100" in error for error in report.errors))

    def test_non_numeric_price_is_reported(self):
        self.players["base_price_cr_synthetic"] = self.players["base_price_cr_synthetic"].astype(object)
        self.players.loc[0, "base_price_cr_synthetic"] = "unknown"
        report = validate_players(self.players)
        self.assertTrue(any("non-numeric" in error for error in report.errors))

    def test_missing_column_is_reported(self):
        report = validate_players(self.players.drop(columns=["player_id"]))
        self.assertFalse(report.valid)
        self.assertIn("Missing required columns", report.errors[0])


if __name__ == "__main__":
    unittest.main()
