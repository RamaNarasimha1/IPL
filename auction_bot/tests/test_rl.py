"""Tests for the Phase 6 linear policy-gradient experiment."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from auction_bot.rl.policy import ACTIONS, FEATURE_NAMES, LinearPolicyGradient


class LinearPolicyTests(unittest.TestCase):
    def test_probabilities_are_valid_and_sum_to_one(self):
        policy = LinearPolicyGradient(seed=7)
        features = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        probabilities = policy.probabilities(features)
        self.assertEqual(probabilities.shape, (len(ACTIONS),))
        self.assertTrue(np.all(probabilities >= 0.0))
        self.assertAlmostEqual(float(probabilities.sum()), 1.0)

    def test_batch_update_changes_policy_weights(self):
        policy = LinearPolicyGradient(seed=7)
        features = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        features[0] = 1.0
        bid_step = policy.choose(features, stochastic=True)
        pass_step = policy.choose(features, stochastic=True)
        before = policy.weights.copy()
        policy.update_batch([[bid_step], [pass_step]], [1.0, -1.0])
        self.assertFalse(np.array_equal(before, policy.weights))

    def test_checkpoint_round_trip_preserves_weights_and_schema(self):
        policy = LinearPolicyGradient(seed=12)
        policy.weights[1, 2] = 0.75
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "policy.json"
            policy.save(checkpoint, training_metadata={"episodes": 5})
            loaded = LinearPolicyGradient.load(checkpoint, seed=99)
        np.testing.assert_array_equal(loaded.weights, policy.weights)
        np.testing.assert_array_equal(
            loaded.probabilities(np.eye(1, len(FEATURE_NAMES), 2).ravel()),
            policy.probabilities(np.eye(1, len(FEATURE_NAMES), 2).ravel()),
        )


if __name__ == "__main__":
    unittest.main()
