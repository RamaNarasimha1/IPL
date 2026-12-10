"""Run the player dataset validation report."""

import argparse
from pathlib import Path

from auction_bot.data.loader import validate_file


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", default="mini_ipl_auction_players_70_ipl_stats_2026.csv")
    args = parser.parse_args()
    report = validate_file(Path(args.csv))
    print(report.format())
    return 0 if report.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
