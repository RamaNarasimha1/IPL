"""Repeatable baseline-auction simulation and summary metrics."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean, pstdev

from auction_bot.agents import RandomLegalBidder, build_four_seat_agents
from auction_bot.config import DEFAULT_AUCTION_CONFIG
from auction_bot.core.engine import AuctionEngine
from auction_bot.core.models import players_from_records
from auction_bot.core.runner import run_auction
from auction_bot.data.loader import load_players


DEFAULT_CSV = Path("mini_ipl_auction_players_70_ipl_stats_2026.csv")


def simulate(seed: int, *, fourth_bot: str = "random_personality", adaptive_team_builder: bool = False,
             csv_path: Path = DEFAULT_CSV) -> dict:
    config = replace(DEFAULT_AUCTION_CONFIG, random_seed=seed)
    frame = load_players(csv_path)
    players = players_from_records(frame.to_dict("records"))
    teams = AuctionEngine.make_teams(config, ("Seat 1", "Seat 2", "Seat 3", "Seat 4"))
    engine = AuctionEngine(players, teams, config)
    agents = build_four_seat_agents(teams, config, seed=seed, seat_rotation=seed % 3,
                                    adaptive_team_builder=adaptive_team_builder)
    if fourth_bot == "random_legal":
        agents[teams[3].team_id] = RandomLegalBidder(config, seed=seed + 3)
    elif fourth_bot != "random_personality":
        raise ValueError("fourth_bot must be 'random_personality' or 'random_legal'")

    results = run_auction(engine, agents)
    team_reports = []
    for team in teams:
        lineup = team.select_best_valid_seven(config)
        issues = team.validate_completed_squad(config)
        team_reports.append({
            "team_id": team.team_id,
            "team": team.display_name,
            "policy": type(agents[team.team_id]).__name__,
            "spent_cr": str(team.spent_cr),
            "remaining_cr": str(team.remaining_budget_cr),
            "squad_size": len(team.squad),
            "valid_completed_squad": not issues,
            "validation_issues": issues,
            "best_seven_rating_sum": round(sum(p.overall_rating for p in lineup), 2) if lineup else None,
            "best_seven_score": round(team.best_valid_seven_score(config), 2) if lineup else None,
            "batting_capable": sum(p.batting_capable for p in team.squad),
            "bowling_capable": sum(p.bowling_capable for p in team.squad),
            "wicketkeepers": sum(p.is_wicketkeeper for p in team.squad),
        })
    return {
        "seed": engine.seed_used,
        "fourth_bot": fourth_bot,
        "sold": sum(result.status == "sold" for result in results),
        "unsold": sum(result.status == "unsold" for result in results),
        "teams": team_reports,
        "actions": [
            {"player": result.player_name, "status": result.status,
             "winner": result.winner_team_id, "price_cr": str(result.price_cr) if result.price_cr is not None else None,
             "actions": list(result.actions)}
            for result in results
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--fourth-bot", choices=("random_personality", "random_legal"), default="random_personality")
    parser.add_argument("--show-actions", action="store_true", help="Print per-lot bid/pass reasons")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    reports = [simulate(args.seed + index, fourth_bot=args.fourth_bot, csv_path=args.csv) for index in range(args.runs)]
    for report in reports:
        print(f"Seed {report['seed']}: {report['sold']} sold, {report['unsold']} unsold")
        for team in report["teams"]:
            print(f"  {team['team']} ({team['policy']}): {team['squad_size']} players, "
                  f"spent {team['spent_cr']} Cr, best valid seven score={team['best_seven_score']}, "
                  f"complete={team['valid_completed_squad']}")
            if team["validation_issues"]:
                print("    " + "; ".join(team["validation_issues"]))
        if args.show_actions:
            for lot in report["actions"]:
                print(f"  {lot['player']}: {lot['status']} {lot['price_cr'] or ''}")
                for action in lot["actions"]:
                    amount = f" {action['amount_cr']} Cr" if action["action"] == "BID" else ""
                    reason = f" — {action['reason']}" if action.get("reason") else ""
                    print(f"    {action['team_id']} {action['action']}{amount}{reason}")
    policy_rows = {}
    for report in reports:
        eligible = [team for team in report["teams"] if team["best_seven_score"] is not None]
        winner = max(eligible, key=lambda team: team["best_seven_score"]) if eligible else None
        for team in report["teams"]:
            row = policy_rows.setdefault(team["policy"], {"entries": 0, "wins": 0, "complete": 0,
                                                             "quality": [], "spend": []})
            row["entries"] += 1
            row["complete"] += int(team["valid_completed_squad"])
            row["spend"].append(float(team["spent_cr"]))
            if team["best_seven_score"] is not None:
                row["quality"].append(team["best_seven_score"])
            if winner is team:
                row["wins"] += 1
    print(f"Policy averages across {args.runs} runs:")
    for policy, row in sorted(policy_rows.items()):
        entries = row["entries"]
        avg_quality = mean(row["quality"]) if row["quality"] else 0.0
        quality_sd = pstdev(row["quality"]) if len(row["quality"]) > 1 else 0.0
        avg_spend = mean(row["spend"]) if row["spend"] else 0.0
        spend_sd = pstdev(row["spend"]) if len(row["spend"]) > 1 else 0.0
        print(f"  {policy}: {row['wins']}/{args.runs} wins, {row['complete']}/{entries} valid squads, "
              f"best-seven {avg_quality:.1f} +/- {quality_sd:.1f}, spending {avg_spend:.2f} +/- {spend_sd:.2f} Cr")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
