"""Train separate personality-specific REINFORCE bidders and compare them fairly."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean, pstdev

from auction_bot.agents import (
    AdaptiveTeamBuilderBidder, AggressiveBidder, EconomistBidder, RandomLegalBidder,
    SpoilerHybridAlpha, SpoilerHybridBeta, TeamBuilderBidder,
)
from auction_bot.config import DEFAULT_AUCTION_CONFIG
from auction_bot.core.engine import AuctionEngine
from auction_bot.core.models import AuctionConfig, Player, Team, players_from_records
from auction_bot.core.runner import run_auction
from auction_bot.data.loader import load_players
from auction_bot.rl.policy import LinearPolicyGradient, ReinforceBidder

DEFAULT_CSV = Path("mini_ipl_auction_players_70_ipl_stats_2026.csv")
DEFAULT_OUTPUT_DIR = Path("auction_bot/rl")
PERSONALITIES = {
    "aggressive": AggressiveBidder,
    "economist": EconomistBidder,
    "team_builder": TeamBuilderBidder,
    "spoiler_alpha": SpoilerHybridAlpha,
    "spoiler_beta": SpoilerHybridBeta,
}


def load_pool(csv_path: Path) -> list[Player]:
    frame = load_players(csv_path)
    return players_from_records(frame.to_dict("records"))


def _agents_for_episode(
    teams: list[Team],
    config: AuctionConfig,
    policy: LinearPolicyGradient | None,
    *,
    learner_index: int,
    episode_seed: int,
    opponent_types: tuple[type, ...],
    training: bool,
    personality: str,
) -> dict[str, object]:
    agents: dict[str, object] = {}
    opponent_index = 0
    offset = (episode_seed // 4) % len(opponent_types)
    for seat_index, team in enumerate(teams):
        if seat_index == learner_index:
            if policy is None:
                agents[team.team_id] = PERSONALITIES[personality](config)
            else:
                agents[team.team_id] = ReinforceBidder(policy, config, training=training)
            continue
        policy_type = opponent_types[(opponent_index + offset) % len(opponent_types)]
        opponent_index += 1
        if policy_type is RandomLegalBidder:
            agents[team.team_id] = RandomLegalBidder(config, seed=episode_seed + seat_index)
        else:
            agents[team.team_id] = policy_type(config)
    return agents


def play_episode(
    players: list[Player],
    policy: LinearPolicyGradient | None,
    seed: int,
    *,
    opponent_types: tuple[type, ...],
    training: bool,
    stochastic: bool | None = None,
    personality: str = "team_builder",
) -> tuple[dict, list]:
    config = replace(DEFAULT_AUCTION_CONFIG, random_seed=seed)
    teams = AuctionEngine.make_teams(
        config, ("Seat 1", "Seat 2", "Seat 3", "Seat 4", "Seat 5", "Seat 6", "Seat 7")
    )
    learner_index = seed % len(teams)
    engine = AuctionEngine(players, teams, config)
    agents = _agents_for_episode(
        teams, config, policy, learner_index=learner_index, episode_seed=seed,
        opponent_types=opponent_types, training=training, personality=personality,
    )
    learner = agents[teams[learner_index].team_id]
    if isinstance(learner, ReinforceBidder) and stochastic is not None:
        learner.stochastic = stochastic
    if isinstance(learner, ReinforceBidder):
        learner.reset_episode()
    results = run_auction(engine, agents)
    scores = [team.best_valid_seven_score(config) for team in teams]
    score_values = [score or 0.0 for score in scores]
    own_team = teams[learner_index]
    own_score = score_values[learner_index]
    opponent_scores = [score for index, score in enumerate(score_values) if index != learner_index]
    valid = not own_team.validate_completed_squad(config)
    score_margin = (own_score - mean(opponent_scores)) / 100.0
    purse_fraction = float(own_team.spent_cr / config.starting_budget_cr)
    valid_bonus = 3.0 if valid else -6.0
    if personality == "aggressive":
        # Reward competing for a strong final team, while hard budget/role checks
        # prevent spending past the amount needed to finish a legal squad.
        reward = 1.20 * score_margin + valid_bonus + 0.10 * (1.0 - purse_fraction)
    elif personality == "economist":
        # Make value-per-rupee matter without rewarding an empty, cheap squad.
        reward = 0.80 * score_margin + valid_bonus + 1.10 * (1.0 - purse_fraction)
    elif personality in ("spoiler_alpha", "spoiler_beta"):
        # Reward valid team building while draining opponent purses.
        opp_spend = mean(
            float(t.spent_cr / config.starting_budget_cr)
            for idx, t in enumerate(teams) if idx != learner_index
        )
        spoiler_weight = 0.70 if personality == "spoiler_alpha" else 0.95
        reward = 0.75 * score_margin + valid_bonus + spoiler_weight * opp_spend + 0.30 * (1.0 - purse_fraction)
    else:
        # Team Builder emphasizes finishing a role-complete side.
        reward = score_margin + (4.0 if valid else -8.0) + 0.35 * (1.0 - purse_fraction)
    report = {
        "seed": seed,
        "learner_team_id": own_team.team_id,
        "score": own_score,
        "reward": reward,
        "personality": personality,
        "valid": valid,
        "spent_cr": float(own_team.spent_cr),
        "win": own_score >= max(score_values) and own_score > 0,
        "sold": sum(result.status == "sold" for result in results),
        "unsold": sum(result.status == "unsold" for result in results),
        "teams": [
            {"team_id": team.team_id, "policy": type(agents[team.team_id]).__name__,
             "score": score_values[index], "valid": not team.validate_completed_squad(config),
             "spent_cr": float(team.spent_cr)}
            for index, team in enumerate(teams)
        ],
    }
    trajectory = learner.trajectory if isinstance(learner, ReinforceBidder) else []
    return report, trajectory


def paired_evaluation(players: list[Player], policy: LinearPolicyGradient, seeds: list[int],
                      personality: str) -> dict:
    training_population = (
        AggressiveBidder, EconomistBidder, TeamBuilderBidder,
        AdaptiveTeamBuilderBidder, SpoilerHybridAlpha, SpoilerHybridBeta,
    )
    unseen_population = (AggressiveBidder, AdaptiveTeamBuilderBidder, SpoilerHybridBeta, RandomLegalBidder)
    results = {}
    for label, population in (("known", training_population), ("unseen", unseen_population)):
        learned_reports = []
        baseline_reports = []
        for seed in seeds:
            eval_policy = LinearPolicyGradient(seed=seed, weights=policy.weights)
            learned, _ = play_episode(players, eval_policy, seed, opponent_types=population,
                                      training=False, stochastic=True, personality=personality)
            baseline, _ = play_episode(players, None, seed, opponent_types=population,
                                       training=False, personality=personality)
            learned_reports.append(learned)
            baseline_reports.append(baseline)
        deltas = [r["score"] - b["score"] for r, b in zip(learned_reports, baseline_reports)]
        results[label] = {
            "learned": learned_reports,
            "baseline": baseline_reports,
            "score_delta_mean": mean(deltas),
            "score_delta_sd": pstdev(deltas),
            "learned_wins": sum(r["win"] for r in learned_reports),
            "baseline_wins": sum(r["win"] for r in baseline_reports),
            "learned_valid": sum(r["valid"] for r in learned_reports),
            "baseline_valid": sum(r["valid"] for r in baseline_reports),
            "learned_spend": mean(r["spent_cr"] for r in learned_reports),
            "baseline_spend": mean(r["spent_cr"] for r in baseline_reports),
            "higher_score_pairs": sum(delta > 0 for delta in deltas),
        }
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--episodes", type=int, default=200,
                        help="training auctions per personality")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=900)
    parser.add_argument("--learning-rate", type=float, default=0.025)
    parser.add_argument("--personality", choices=("all", *PERSONALITIES), default="all")
    parser.add_argument("--output", type=Path, default=None,
                        help="optional output file for one personality, or filename prefix when training all")
    args = parser.parse_args()
    if args.episodes < 1 or args.batch_size < 1 or args.eval_episodes < 1:
        parser.error("episode and batch counts must be positive")

    players = load_pool(args.csv)
    personalities = tuple(PERSONALITIES) if args.personality == "all" else (args.personality,)
    for personality_index, personality in enumerate(personalities):
        run_seed = args.seed + personality_index * 10_000
        policy = LinearPolicyGradient(seed=run_seed)
        recent_rewards: list[float] = []
        for start in range(0, args.episodes, args.batch_size):
            count = min(args.batch_size, args.episodes - start)
            trajectories, rewards, batch_reports = [], [], []
            for offset in range(count):
                episode_index = start + offset
                report, trajectory = play_episode(
                    players, policy, run_seed + episode_index,
                    opponent_types=(
                        AggressiveBidder, EconomistBidder, TeamBuilderBidder,
                        AdaptiveTeamBuilderBidder, SpoilerHybridAlpha, SpoilerHybridBeta,
                    ),
                    training=True, personality=personality,
                )
                trajectories.append(trajectory)
                rewards.append(report["reward"])
                batch_reports.append(report)
                recent_rewards.append(report["reward"])
            policy.update_batch(trajectories, rewards, learning_rate=args.learning_rate)
            print(f"{personality}: episodes {start + 1}-{start + count}: mean reward {mean(rewards):+.3f}, "
                  f"valid squads {sum(r['valid'] for r in batch_reports)}/{count}")

        output = args.output
        if output is None:
            output = DEFAULT_OUTPUT_DIR / f"policy_{personality}_real_stats.json"
        elif len(personalities) > 1:
            output = output.with_name(f"{output.stem}_{personality}{output.suffix or '.json'}")
        output.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "personality": personality,
            "episodes": args.episodes,
            "seed": run_seed,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "final_batch_mean_reward": mean(recent_rewards[-args.batch_size:]),
            "training_opponents": ["AggressiveBidder", "EconomistBidder", "TeamBuilderBidder"],
            "actions": ["PASS", "BID_1_STEP", "BID_2_STEPS", "BID_4_STEPS", "BID_8_STEPS"],
            "state_includes": "auction progress / time pressure",
            "reward_profile": personality,
        }
        policy.save(output, training_metadata=metadata)
        print(f"Saved {personality} policy: {output}")

        seeds = [run_seed + 100_000 + index for index in range(args.eval_episodes)]
        evaluation = paired_evaluation(players, policy, seeds, personality)
        for label, result in evaluation.items():
            print(f"{personality} vs {label} opponents: learned {result['learned_wins']}/{args.eval_episodes} wins, "
                  f"rule baseline {result['baseline_wins']}/{args.eval_episodes}; "
                  f"paired score delta {result['score_delta_mean']:+.1f} +/- {result['score_delta_sd']:.1f}; "
                  f"valid {result['learned_valid']}/{args.eval_episodes} vs {result['baseline_valid']}; "
                  f"spend {result['learned_spend']:.2f} Cr vs {result['baseline_spend']:.2f} Cr")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
