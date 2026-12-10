"""Shared auction-domain models, independent of bidder strategy."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from itertools import combinations
from typing import Iterable

from auction_bot.data.loader import ROLE_CAPABILITIES


@dataclass(frozen=True)
class PlayerRatings:
    """Pool-relative career scores derived from IPL statistics, not synthetic inputs."""

    batting_score: float
    bowling_score: float
    fielding_score: float
    overall_score: float

    # Compatibility properties let old synthetic-data experiments be read without
    # exposing synthetic labels in the real-stats auction UI.
    @property
    def batting_rating_synthetic(self) -> float:
        return self.batting_score

    @property
    def bowling_rating_synthetic(self) -> float:
        return self.bowling_score

    @property
    def fielding_rating_synthetic(self) -> float:
        return self.fielding_score

    @property
    def overall_rating_synthetic(self) -> float:
        return self.overall_score


@dataclass(frozen=True)
class PlayerCareerStats:
    batting_innings: int
    runs: int
    balls_faced: int
    batting_average: float | None
    strike_rate: float | None
    high_score: int
    fours: int
    sixes: int
    fifties: int
    hundreds: int
    overs_bowled: float
    balls_bowled: int
    wickets: int
    economy: float | None
    bowling_average: float | None
    bowling_strike_rate: float | None
    catches: int
    run_outs: int
    stumpings: int

    @classmethod
    def from_row(cls, row: dict) -> "PlayerCareerStats | None":
        if "ipl_batting_innings" not in row:
            return None

        def integer(key: str) -> int:
            value = row.get(f"ipl_{key}", 0)
            return 0 if value is None else int(value)

        def optional_float(key: str) -> float | None:
            value = row.get(f"ipl_{key}")
            if value is None:
                return None
            try:
                number = float(value)
            except (TypeError, ValueError):
                return None
            return number if number == number else None

        return cls(
            batting_innings=integer("batting_innings"), runs=integer("runs"),
            balls_faced=integer("balls_faced"), batting_average=optional_float("batting_average"),
            strike_rate=optional_float("strike_rate"), high_score=integer("high_score"),
            fours=integer("fours"), sixes=integer("sixes"), fifties=integer("fifties"),
            hundreds=integer("hundreds"), overs_bowled=float(row.get("ipl_overs_bowled") or 0),
            balls_bowled=integer("balls_bowled"), wickets=integer("wickets"),
            economy=optional_float("economy"), bowling_average=optional_float("bowling_average"),
            bowling_strike_rate=optional_float("bowling_strike_rate"), catches=integer("catches"),
            run_outs=integer("run_outs"), stumpings=integer("stumpings"),
        )


@dataclass(frozen=True)
class Player:
    player_id: str
    auction_lot: int
    auction_round: str
    player_name: str
    primary_role: str
    batting_capable: bool
    bowling_capable: bool
    is_wicketkeeper: bool
    ratings: PlayerRatings
    career_stats: PlayerCareerStats | None = None

    @property
    def overall_rating(self) -> float:
        return self.ratings.overall_score

    @classmethod
    def from_row(cls, row: dict) -> "Player":
        role = str(row["primary_role"])
        batting, bowling, wicketkeeper = ROLE_CAPABILITIES[role]
        if "overall_score" in row:
            ratings = PlayerRatings(
                batting_score=float(row["batting_score"]),
                bowling_score=float(row["bowling_score"]),
                fielding_score=float(row["fielding_score"]),
                overall_score=float(row["overall_score"]),
            )
        else:
            # Legacy CSVs remain loadable for old simulations, but are no longer the
            # default source for the local auction.
            ratings = PlayerRatings(
                batting_score=float(row["batting_rating_synthetic"]),
                bowling_score=float(row["bowling_rating_synthetic"]),
                fielding_score=float(row["fielding_rating_synthetic"]),
                overall_score=float(row["overall_rating_synthetic"]),
            )
        return cls(
            player_id=str(row["player_id"]),
            auction_lot=int(row["auction_lot"]),
            auction_round=str(row["auction_round"]),
            player_name=str(row["player_name"]),
            primary_role=role,
            batting_capable=batting,
            bowling_capable=bowling,
            is_wicketkeeper=wicketkeeper,
            ratings=ratings,
            career_stats=PlayerCareerStats.from_row(row),
        )


@dataclass(frozen=True)
class BidIncrementBand:
    """Increment applies while current bid is below upper_bound_cr; None means no upper bound."""

    upper_bound_cr: Decimal | None
    increment_cr: Decimal

    def __post_init__(self) -> None:
        if self.upper_bound_cr is not None:
            object.__setattr__(self, "upper_bound_cr", Decimal(str(self.upper_bound_cr)))
        object.__setattr__(self, "increment_cr", Decimal(str(self.increment_cr)))


@dataclass(frozen=True)
class BasePriceBand:
    """Price applies when overall rating is below upper_rating_exclusive; None means no upper bound."""

    upper_rating_exclusive: float | None
    base_price_cr: Decimal

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_price_cr", Decimal(str(self.base_price_cr)))


@dataclass(frozen=True)
class TeamScoreWeights:
    batting: float = 0.50
    bowling: float = 0.50
    fielding: float = 0.10
    overall: float = 0.18
    batting_gap_penalty: float = 45.0
    bowling_gap_penalty: float = 45.0
    wicketkeeper_gap_penalty: float = 80.0


@dataclass(frozen=True)
class AuctionConfig:
    """Auction parameters are explicit so unresolved choices aren't hidden defaults."""

    starting_budget_cr: Decimal
    bid_increment_bands: tuple[BidIncrementBand, ...]
    base_price_bands: tuple[BasePriceBand, ...]
    random_seed: int | None = None
    max_bot_rating_noise_pct: float = 0.10
    evaluation_weights: TeamScoreWeights = field(default_factory=TeamScoreWeights)
    squad_min_size: int = 9
    squad_max_size: int = 11
    playing_team_size: int = 7
    min_batting_options: int = 3
    min_bowling_options: int = 3
    min_wicketkeepers: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "starting_budget_cr", Decimal(str(self.starting_budget_cr)))
        if self.starting_budget_cr <= 0:
            raise ValueError("Starting budget must be positive")
        if not (0 <= self.max_bot_rating_noise_pct <= 0.10):
            raise ValueError("Bot rating noise must be between 0 and 10 percent")
        if not self.bid_increment_bands:
            raise ValueError("At least one bid increment band is required")
        if not self.base_price_bands:
            raise ValueError("At least one base-price band is required")
        previous_rating = float("-inf")
        for band in self.base_price_bands:
            if band.base_price_cr <= 0:
                raise ValueError("Base prices must be positive")
            if band.upper_rating_exclusive is not None:
                if band.upper_rating_exclusive <= previous_rating:
                    raise ValueError("Base-price bands must have increasing rating thresholds")
                previous_rating = band.upper_rating_exclusive
        if self.base_price_bands[-1].upper_rating_exclusive is not None:
            raise ValueError("The final base-price band must have no upper rating limit")
        previous = Decimal("0")
        for band in self.bid_increment_bands:
            if band.increment_cr <= 0:
                raise ValueError("Bid increments must be positive")
            if band.upper_bound_cr is not None:
                if band.upper_bound_cr <= previous:
                    raise ValueError("Bid increment bands must have increasing upper bounds")
                previous = band.upper_bound_cr
        if self.bid_increment_bands[-1].upper_bound_cr is not None:
            raise ValueError("The final bid increment band must have no upper bound")
        if not (0 < self.squad_min_size <= self.squad_max_size):
            raise ValueError("Squad size bounds are inconsistent")
        if self.squad_min_size < self.playing_team_size:
            raise ValueError("Minimum squad size cannot be smaller than playing team size")
        if self.playing_team_size <= 0 or self.playing_team_size > self.squad_max_size:
            raise ValueError("Playing team size must be between 1 and maximum squad size")
        if self.min_batting_options + self.min_bowling_options - self.playing_team_size > 0:
            raise ValueError("Playing-team batting and bowling requirements cannot both be met")
        if self.min_wicketkeepers > self.playing_team_size:
            raise ValueError("Wicketkeeper requirement exceeds playing-team size")

    def increment_for(self, current_bid_cr: Decimal) -> Decimal:
        for band in self.bid_increment_bands:
            if band.upper_bound_cr is None or current_bid_cr < band.upper_bound_cr:
                return band.increment_cr
        raise RuntimeError("No bid increment band covers the current bid")

    def base_price_for(self, player: Player) -> Decimal:
        for band in self.base_price_bands:
            if band.upper_rating_exclusive is None or player.overall_rating < band.upper_rating_exclusive:
                return band.base_price_cr
        raise RuntimeError("No base-price band covers the player's rating")


@dataclass
class Team:
    team_id: str
    display_name: str
    budget_cr: Decimal
    squad: list[Player] = field(default_factory=list)
    spent_cr: Decimal = Decimal("0")

    def __post_init__(self) -> None:
        self.budget_cr = Decimal(str(self.budget_cr))
        self.spent_cr = Decimal(str(self.spent_cr))

    @property
    def remaining_budget_cr(self) -> Decimal:
        return self.budget_cr - self.spent_cr

    def slots_remaining(self, max_squad_size: int = 11) -> int:
        return max_squad_size - len(self.squad)

    def can_buy(self, player: Player, price_cr: Decimal, *, max_squad_size: int = 11) -> bool:
        price_cr = Decimal(str(price_cr))
        return (
            player.player_id not in {p.player_id for p in self.squad}
            and len(self.squad) < max_squad_size
            and price_cr > 0
            and price_cr <= self.remaining_budget_cr
        )

    def buy(self, player: Player, price_cr: Decimal, *, max_squad_size: int = 11) -> None:
        price_cr = Decimal(str(price_cr))
        if not self.can_buy(player, price_cr, max_squad_size=max_squad_size):
            raise ValueError(f"Illegal purchase by {self.display_name}: {player.player_name} at {price_cr:g} Cr")
        self.spent_cr += price_cr
        self.squad.append(player)

    @staticmethod
    def lineup_score(lineup: Iterable[Player], weights: TeamScoreWeights | None = None) -> float:
        """Score best-seven IPL batting, bowling, fielding, and overall career quality."""
        players = tuple(lineup)
        weights = weights or TeamScoreWeights()
        if not players:
            return 0.0
        batting = sum(p.ratings.batting_score for p in players if p.batting_capable)
        bowling = sum(p.ratings.bowling_score for p in players if p.bowling_capable)
        fielding = sum(p.ratings.fielding_score for p in players)
        overall = sum(p.ratings.overall_score for p in players)
        return (
            weights.batting * batting + weights.bowling * bowling
            + weights.fielding * fielding + weights.overall * overall
        )

    def _lineup_requirements_met(self, lineup: Iterable[Player], config: AuctionConfig) -> bool:
        players = tuple(lineup)
        return (
            sum(p.batting_capable for p in players) >= config.min_batting_options
            and sum(p.bowling_capable for p in players) >= config.min_bowling_options
            and sum(p.is_wicketkeeper for p in players) >= config.min_wicketkeepers
        )

    def select_best_valid_seven(self, config: AuctionConfig) -> tuple[Player, ...] | None:
        """Return the highest-scoring lineup that meets all seven-player requirements."""
        if len(self.squad) < config.playing_team_size:
            return None
        valid = [
            lineup for lineup in combinations(self.squad, config.playing_team_size)
            if self._lineup_requirements_met(lineup, config)
        ]
        if not valid:
            return None
        return max(valid, key=lambda lineup: self.lineup_score(lineup, config.evaluation_weights))

    def best_valid_seven_score(self, config: AuctionConfig) -> float | None:
        lineup = self.select_best_valid_seven(config)
        return self.lineup_score(lineup, config.evaluation_weights) if lineup is not None else None

    def evaluate_roster_value(self, config: AuctionConfig) -> float:
        """Score the best seven, penalizing missing roles while a squad is still incomplete."""
        if not self.squad:
            return 0.0
        valid_score = self.best_valid_seven_score(config)
        if valid_score is not None:
            return valid_score
        size = min(config.playing_team_size, len(self.squad))
        candidates = combinations(self.squad, size)
        best = float("-inf")
        for lineup in candidates:
            bat_gap = max(0, config.min_batting_options - sum(p.batting_capable for p in lineup))
            bowl_gap = max(0, config.min_bowling_options - sum(p.bowling_capable for p in lineup))
            keeper_gap = max(0, config.min_wicketkeepers - sum(p.is_wicketkeeper for p in lineup))
            weights = config.evaluation_weights
            score = (self.lineup_score(lineup, weights)
                     - weights.batting_gap_penalty * bat_gap
                     - weights.bowling_gap_penalty * bowl_gap
                     - weights.wicketkeeper_gap_penalty * keeper_gap)
            best = max(best, score)
        return best

    def marginal_value(self, player: Player, config: AuctionConfig) -> float:
        """Return evaluate(team + player) - evaluate(team), ignoring purchase price."""
        if player.player_id in {item.player_id for item in self.squad}:
            return 0.0
        expanded = Team(self.team_id, self.display_name, self.budget_cr,
                        squad=[*self.squad, player], spent_cr=self.spent_cr)
        return expanded.evaluate_roster_value(config) - self.evaluate_roster_value(config)

    def validate_completed_squad(self, config: AuctionConfig) -> list[str]:
        issues: list[str] = []
        if not (config.squad_min_size <= len(self.squad) <= config.squad_max_size):
            issues.append(f"Squad must contain {config.squad_min_size}-{config.squad_max_size} players")
        if len({p.player_id for p in self.squad}) != len(self.squad):
            issues.append("Squad contains duplicate players")
        if self.select_best_valid_seven(config) is None:
            issues.append("Squad has no valid seven-player lineup")
        return issues


def players_from_records(records: Iterable[dict]) -> list[Player]:
    return [Player.from_row(row) for row in records]
