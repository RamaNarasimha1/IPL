"""Single-agent linear policy-gradient bidder for the Phase 6 experiment."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import json
from pathlib import Path
import random

import numpy as np

from auction_bot.core.engine import AuctionAction, BidAction, PassAction
from auction_bot.core.models import AuctionConfig
from auction_bot.core.runner import AuctionObservation
from auction_bot.agents.policies import BotPolicy

ACTIONS = ("PASS", "BID_1_STEP", "BID_2_STEPS", "BID_4_STEPS", "BID_8_STEPS")
FEATURE_NAMES = (
    "bias", "base_price", "role_score", "overall_score", "batting_score", "bowling_score",
    "fielding_score", "career_sample", "current_bid_to_base", "minimum_bid_to_base", "budget_fraction",
    "squad_fill", "batting_gap", "bowling_gap", "keeper_gap", "role_scarcity",
    "remaining_supply", "opponent_bid_frequency", "opponent_role_interest", "opponent_spend",
    "is_batsman", "is_bowler", "is_all_rounder", "is_wicketkeeper", "marginal_team_value",
    "auction_progress",
)


def state_features(observation: AuctionObservation, config: AuctionConfig) -> np.ndarray:
    """Build a compact, normalized state using only the bot's current observation."""
    player = observation.player
    ratings = player.ratings
    own = next(team for team in observation.teams if team.team_id == observation.current_actor_id)
    role_rating = (
        ratings.bowling_score if player.primary_role == "Bowler"
        else (ratings.batting_score if player.primary_role in ("Batsman", "Wicketkeeper")
              else (ratings.batting_score + ratings.bowling_score) / 2)
    )
    supply = observation.remaining_supply
    role_supply = supply.count_role(player.primary_role) if supply else 0
    remaining_players = supply.remaining_players if supply else 0
    opponents = observation.opponents
    average_bid_frequency = float(np.mean([p.bidding_frequency for p in opponents])) if opponents else 0.5
    role_interest = max(
        (max(0.0, p.role_bid_rate(player.primary_role) - p.bidding_frequency) for p in opponents),
        default=0.0,
    )
    opponent_spend = float(np.mean([p.budget_used_fraction for p in opponents])) if opponents else 0.0
    current_bid = observation.current_bid_cr or Decimal("0")
    base = max(Decimal("0.20"), player.base_price_cr)
    current_ratio = min(4.0, float(current_bid / base)) / 4.0
    minimum_ratio = min(4.0, float((observation.minimum_bid_cr or base) / base)) / 4.0
    batting_gap = max(0, config.min_batting_options - own.batting_capable_count) / config.min_batting_options
    bowling_gap = max(0, config.min_bowling_options - own.bowling_capable_count) / config.min_bowling_options
    keeper_gap = 1.0 if own.wicketkeeper_count < config.min_wicketkeepers else 0.0
    role_scarcity = 1.0 / (1.0 + role_supply)
    role = player.primary_role
    role_flags = [float(role == name) for name in ("Batsman", "Bowler", "All-rounder", "Wicketkeeper")]
    career = player.career_stats
    sample = 0.0 if career is None else min(
        1.0, (career.batting_innings + career.overs_bowled) / 100.0
    )
    values = [
        1.0,
        min(1.0, float(player.base_price_cr / Decimal("2"))),
        role_rating / 100.0,
        ratings.overall_score / 100.0,
        ratings.batting_score / 100.0,
        ratings.bowling_score / 100.0,
        ratings.fielding_score / 100.0,
        sample,
        current_ratio,
        minimum_ratio,
        min(1.0, float(own.remaining_budget_cr / config.starting_budget_cr)),
        min(1.0, own.squad_size / config.squad_max_size),
        batting_gap,
        bowling_gap,
        keeper_gap,
        role_scarcity,
        min(1.0, remaining_players / 70.0),
        average_bid_frequency,
        min(1.0, role_interest),
        opponent_spend,
        *role_flags,
        float(np.clip(observation.marginal_team_value / 300.0, -1.0, 1.0)),
        min(1.0, max(0.0, observation.auction_progress)),
    ]
    return np.asarray(values, dtype=np.float64)


@dataclass(frozen=True)
class PolicyStep:
    features: np.ndarray
    probabilities: np.ndarray
    action_index: int


class LinearPolicyGradient:
    """Five-action softmax policy trained with episodic REINFORCE and a batch baseline."""

    def __init__(self, *, seed: int = 0, weights: np.ndarray | None = None):
        self.rng = random.Random(seed)
        if weights is None:
            self.weights = np.zeros((len(ACTIONS), len(FEATURE_NAMES)), dtype=np.float64)
            self.weights[1, 0] = 0.25  # Mild opening-bid prior; training can move either action up or down.
        else:
            self.weights = np.asarray(weights, dtype=np.float64).copy()
        if self.weights.shape != (len(ACTIONS), len(FEATURE_NAMES)):
            raise ValueError("Policy weight matrix has the wrong shape")

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        logits = np.clip(self.weights @ features, -30.0, 30.0)
        logits -= float(np.max(logits))
        probabilities = np.exp(logits)
        return probabilities / probabilities.sum()

    def choose(self, features: np.ndarray, *, stochastic: bool,
               legal_action_indices: tuple[int, ...] | None = None) -> PolicyStep:
        probs = self.probabilities(features)
        if legal_action_indices is not None:
            if not legal_action_indices:
                raise ValueError("At least one policy action must be legal")
            masked = np.zeros_like(probs)
            masked[list(legal_action_indices)] = probs[list(legal_action_indices)]
            total = float(masked.sum())
            if total <= 1e-12:
                masked[list(legal_action_indices)] = 1.0 / len(legal_action_indices)
            else:
                masked /= total
            probs = masked
        if stochastic:
            action = int(self.rng.choices(range(len(ACTIONS)), weights=probs.tolist(), k=1)[0])
        else:
            action = int(np.argmax(probs))
        return PolicyStep(features.copy(), probs.copy(), action)

    def update_batch(
        self,
        trajectories: list[list[PolicyStep]],
        rewards: list[float],
        *,
        learning_rate: float = 0.025,
        weight_decay: float = 0.001,
    ) -> None:
        if not trajectories or len(trajectories) != len(rewards):
            raise ValueError("A reward is required for each non-empty episode batch")
        reward_values = np.asarray(rewards, dtype=np.float64)
        advantages = reward_values - reward_values.mean()
        spread = float(reward_values.std())
        if spread > 1e-8:
            advantages /= spread
        gradient = np.zeros_like(self.weights)
        step_count = 0
        for trajectory, advantage in zip(trajectories, advantages):
            for step in trajectory:
                target = np.zeros(len(ACTIONS), dtype=np.float64)
                target[step.action_index] = 1.0
                gradient += advantage * (target - step.probabilities)[:, None] * step.features[None, :]
                step_count += 1
        if step_count == 0:
            return
        gradient /= step_count
        norm = float(np.linalg.norm(gradient))
        if norm > 5.0:
            gradient *= 5.0 / norm
        self.weights += learning_rate * (gradient - weight_decay * self.weights)
        np.clip(self.weights, -8.0, 8.0, out=self.weights)

    def save(self, path: str | Path, *, training_metadata: dict | None = None) -> None:
        payload = {
            "algorithm": "linear_reinforce",
            "actions": list(ACTIONS),
            "features": list(FEATURE_NAMES),
            "weights": self.weights.tolist(),
            "training_metadata": training_metadata or {},
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, *, seed: int = 0) -> "LinearPolicyGradient":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("algorithm") != "linear_reinforce" or payload.get("features") != list(FEATURE_NAMES):
            raise ValueError("Checkpoint uses the old synthetic-rating feature schema; retrain it with the real-stat roster")
        if payload.get("actions") != list(ACTIONS):
            raise ValueError("Checkpoint action schema does not match this policy")
        return cls(seed=seed, weights=np.asarray(payload["weights"], dtype=np.float64))


class ReinforceBidder:
    """Runner-compatible policy wrapper. Training turns are stored for terminal reward updates."""

    rating_noise_pct = 0.10
    uses_marginal_value = True

    def __init__(self, policy: LinearPolicyGradient, config: AuctionConfig, *, training: bool,
                 stochastic: bool | None = None):
        self.policy = policy
        self.config = config
        self.training = training
        self.stochastic = training if stochastic is None else stochastic
        self.trajectory: list[PolicyStep] = []

    def reset_episode(self) -> None:
        self.trajectory = []

    def choose_action(self, observation: AuctionObservation) -> AuctionAction:
        if not observation.can_bid or observation.minimum_bid_cr is None:
            return PassAction("RL policy: no legal affordable bid")
        if not BotPolicy._can_complete_roles(observation, self.config):
            return PassAction("RL policy: preserves slots for required roles")
        features = state_features(observation, self.config)
        minimum = observation.minimum_bid_cr
        team = next(team for team in observation.teams if team.team_id == observation.current_actor_id)
        safe_limit = BotPolicy._completion_safe_limit(observation, self.config)
        # Prevent RL exploration from dumping the entire purse on a single player.
        need_after = max(0, self.config.squad_min_size - team.squad_size - 1)
        overall_frac = max(0.0, min(1.0, observation.player.ratings.overall_score / 100.0))
        quality_cap = observation.player.base_price_cr * Decimal(str(2.5 + 7.5 * overall_frac))
        if need_after > 0:
            share = Decimal("0.40") if team.squad_size < 4 else Decimal("0.55")
            pacing_cap = max(observation.player.base_price_cr, team.remaining_budget_cr * share)
        else:
            pacing_cap = safe_limit
        effective_cap = min(safe_limit, quality_cap, pacing_cap)
        candidate_bids: dict[int, Decimal] = {}
        for action_index, step_count in enumerate((1, 2, 4, 8), start=1):
            amount = minimum
            for _ in range(step_count - 1):
                amount += self.config.increment_for(amount)
            if amount <= team.remaining_budget_cr and amount <= effective_cap:
                candidate_bids[action_index] = amount
        legal_actions = (0, *candidate_bids.keys())
        step = self.policy.choose(features, stochastic=self.stochastic,
                                  legal_action_indices=legal_actions)
        if self.training:
            self.trajectory.append(step)
        if step.action_index in candidate_bids:
            amount = candidate_bids[step.action_index]
            return BidAction(amount, f"RL policy: {ACTIONS[step.action_index].lower().replace('_', ' ')}" +
                             ("; exploratory" if self.training else "; sampled" if self.stochastic else "; greedy"))
        return PassAction("RL policy: sampled/selected pass")
