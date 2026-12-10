"""Paired fixed-opponent comparison for standard and adaptive Team Builder."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean, pstdev

from auction_bot.evaluation.simulation import simulate


def compare(seed: int, runs: int, csv_path: Path) -> dict:
    rows = []
    for index in range(runs):
        current_seed = seed + index
        baseline = simulate(current_seed, fourth_bot="random_legal", csv_path=csv_path)
        adaptive = simulate(current_seed, fourth_bot="random_legal", adaptive_team_builder=True, csv_path=csv_path)
        standard_team = next(team for team in baseline["teams"] if team["policy"] == "TeamBuilderBidder")
        adaptive_team = next(team for team in adaptive["teams"] if team["policy"] == "AdaptiveTeamBuilderBidder")
        if standard_team["team_id"] != adaptive_team["team_id"]:
            raise RuntimeError("Paired run changed the Team Builder seat")
        baseline_top = max(baseline["teams"], key=lambda team: team["best_seven_rating_sum"] or -1)
        adaptive_top = max(adaptive["teams"], key=lambda team: team["best_seven_rating_sum"] or -1)
        rows.append({
            "seed": current_seed,
            "standard_quality": standard_team["best_seven_rating_sum"] or 0,
            "adaptive_quality": adaptive_team["best_seven_rating_sum"] or 0,
            "quality_delta": (adaptive_team["best_seven_rating_sum"] or 0) - (standard_team["best_seven_rating_sum"] or 0),
            "standard_spend": float(standard_team["spent_cr"]),
            "adaptive_spend": float(adaptive_team["spent_cr"]),
            "standard_valid": standard_team["valid_completed_squad"],
            "adaptive_valid": adaptive_team["valid_completed_squad"],
            "standard_won": baseline_top["team_id"] == standard_team["team_id"],
            "adaptive_won": adaptive_top["team_id"] == adaptive_team["team_id"],
        })
    return {"runs": runs, "rows": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("mini_ipl_auction_players_70_real_names.csv"))
    parser.add_argument("--seed", type=int, default=500)
    parser.add_argument("--runs", type=int, default=30)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    result = compare(args.seed, args.runs, args.csv)
    rows = result["rows"]
    deltas = [row["quality_delta"] for row in rows]
    standard_scores = [row["standard_quality"] for row in rows]
    adaptive_scores = [row["adaptive_quality"] for row in rows]
    standard_spend = [row["standard_spend"] for row in rows]
    adaptive_spend = [row["adaptive_spend"] for row in rows]
    print(f"Paired opponent-model evaluation: {args.runs} seeds; same player-order seed and fixed opponents per pair")
    print(f"Standard Team Builder: avg score {mean(standard_scores):.1f} +/- {pstdev(standard_scores):.1f}; "
          f"avg spend {mean(standard_spend):.2f} Cr; wins {sum(r['standard_won'] for r in rows)}/{args.runs}")
    print(f"Adaptive Team Builder: avg score {mean(adaptive_scores):.1f} +/- {pstdev(adaptive_scores):.1f}; "
          f"avg spend {mean(adaptive_spend):.2f} Cr; wins {sum(r['adaptive_won'] for r in rows)}/{args.runs}")
    print(f"Paired best-seven score change: {mean(deltas):+.2f} +/- {pstdev(deltas):.2f}; "
          f"adaptive higher in {sum(delta > 0 for delta in deltas)}/{args.runs} runs; "
          f"both valid {sum(r['standard_valid'] and r['adaptive_valid'] for r in rows)}/{args.runs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
