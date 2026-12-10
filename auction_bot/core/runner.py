"""A small agent runner with deliberately public-only turn observations."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace as dataclass_replace
from decimal import Decimal
import hashlib
import random
from typing import Callable, Protocol

from auction_bot.core.engine import AuctionAction, AuctionEngine, BidAction
from auction_bot.core.models import Player, PlayerCareerStats, PlayerRatings, Team


@dataclass(frozen=True)
class PublicPlayer:
    player_id: str
    player_name: str
    auction_round: str
    primary_role: str
    batting_capable: bool
    bowling_capable: bool
    is_wicketkeeper: bool
    base_price_cr: Decimal
    ratings: PlayerRatings
    career_stats: PlayerCareerStats | None = None


@dataclass(frozen=True)
class PublicTeam:
    team_id: str
    display_name: str
    remaining_budget_cr: Decimal
    squad_size: int
    batting_capable_count: int
    bowling_capable_count: int
    wicketkeeper_count: int


def _public_player(engine: AuctionEngine, observer_id: str, player: Player, noise_pct: float) -> PublicPlayer:
    return PublicPlayer(
        player_id=player.player_id,
        player_name=player.player_name,
        auction_round=player.auction_round,
        primary_role=player.primary_role,
        batting_capable=player.batting_capable,
        bowling_capable=player.bowling_capable,
        is_wicketkeeper=player.is_wicketkeeper,
        base_price_cr=engine.config.base_price_for(player),
        ratings=_ratings_for_view(engine, observer_id, player.player_id, player.ratings, noise_pct),
        career_stats=player.career_stats,
    )


def _public_team(team: Team) -> PublicTeam:
    return PublicTeam(
        team_id=team.team_id,
        display_name=team.display_name,
        remaining_budget_cr=team.remaining_budget_cr,
        squad_size=len(team.squad),
        batting_capable_count=sum(player.batting_capable for player in team.squad),
        bowling_capable_count=sum(player.bowling_capable for player in team.squad),
        wicketkeeper_count=sum(player.is_wicketkeeper for player in team.squad),
    )


@dataclass(frozen=True)
class RemainingSupply:
    remaining_players: int
    role_counts: tuple[tuple[str, int], ...]
    batting_capable: int
    bowling_capable: int
    wicketkeepers: int
    round_counts: tuple[tuple[str, int], ...]

    def count_role(self, role: str) -> int:
        return dict(self.role_counts).get(role, 0)


@dataclass(frozen=True)
class OpponentSummary:
    team_id: str
    turns_seen: int
    bids: int
    passes: int
    wins: int
    bidding_frequency: float
    mean_bid_to_base: float
    mean_winning_price_to_base: float
    max_observed_bid_cr: Decimal
    budget_used_fraction: float
    confidence: float
    role_bid_rates: tuple[tuple[str, float], ...]
    role_mean_bid_to_base: tuple[tuple[str, float], ...]
    role_win_counts: tuple[tuple[str, int], ...]

    def role_bid_rate(self, role: str) -> float:
        return dict(self.role_bid_rates).get(role, 0.0)

    def role_mean_bid_ratio(self, role: str) -> float:
        return dict(self.role_mean_bid_to_base).get(role, 1.0)


@dataclass
class _OpponentCounters:
    turns: int = 0
    bids: int = 0
    passes: int = 0
    wins: int = 0
    bid_to_base_sum: float = 0.0
    winning_price_to_base_sum: float = 0.0
    max_bid: Decimal = Decimal("0")
    role_turns: dict[str, int] | None = None
    role_bids: dict[str, int] | None = None
    role_wins: dict[str, int] | None = None
    role_bid_ratio_sums: dict[str, float] | None = None

    def __post_init__(self) -> None:
        self.role_turns = self.role_turns or {}
        self.role_bids = self.role_bids or {}
        self.role_wins = self.role_wins or {}
        self.role_bid_ratio_sums = self.role_bid_ratio_sums or {}


class OpponentTracker:
    """Summarizes only public bids, passes, purchases, and current budgets."""

    def __init__(self, team_ids: tuple[str, ...], starting_budget_cr: Decimal):
        self.starting_budget_cr = starting_budget_cr
        self.profiles = {team_id: _OpponentCounters() for team_id in team_ids}

    def observe_action(self, team_id: str, role: str, base_price_cr: Decimal, action: AuctionAction) -> None:
        profile = self.profiles[team_id]
        profile.turns += 1
        profile.role_turns[role] = profile.role_turns.get(role, 0) + 1
        if isinstance(action, BidAction):
            profile.bids += 1
            profile.role_bids[role] = profile.role_bids.get(role, 0) + 1
            ratio = float(action.amount_cr / base_price_cr)
            profile.bid_to_base_sum += ratio
            profile.role_bid_ratio_sums[role] = profile.role_bid_ratio_sums.get(role, 0.0) + ratio
            profile.max_bid = max(profile.max_bid, action.amount_cr)
        else:
            profile.passes += 1

    def observe_winning_lot(self, team_id: str, role: str, base_price_cr: Decimal, price_cr: Decimal) -> None:
        profile = self.profiles[team_id]
        profile.wins += 1
        profile.winning_price_to_base_sum += float(price_cr / base_price_cr)
        profile.role_wins[role] = profile.role_wins.get(role, 0) + 1

    def snapshots(self, excluding_team_id: str, teams: tuple[PublicTeam, ...]) -> tuple[OpponentSummary, ...]:
        live_teams = {team.team_id: team for team in teams}
        snapshots = []
        for team_id, p in self.profiles.items():
            if team_id == excluding_team_id:
                continue
            role_rates = tuple(sorted(
                (role, (p.role_bids.get(role, 0) + 1) / (turns + 2))
                for role, turns in p.role_turns.items()
            ))
            role_bid_ratios = tuple(sorted(
                (role, total / p.role_bids[role])
                for role, total in p.role_bid_ratio_sums.items() if p.role_bids.get(role, 0)
            ))
            # Apply an empirical prior of one bid and one pass; confidence grows slowly.
            frequency = (p.bids + 1) / (p.turns + 2)
            confidence = p.turns / (p.turns + 5) if p.turns else 0.0
            live_budget = live_teams[team_id].remaining_budget_cr
            used = 1.0 - float(live_budget / self.starting_budget_cr)
            snapshots.append(OpponentSummary(
                team_id=team_id,
                turns_seen=p.turns,
                bids=p.bids,
                passes=p.passes,
                wins=p.wins,
                bidding_frequency=frequency,
                mean_bid_to_base=p.bid_to_base_sum / p.bids if p.bids else 1.0,
                mean_winning_price_to_base=p.winning_price_to_base_sum / p.wins if p.wins else 1.0,
                max_observed_bid_cr=p.max_bid,
                budget_used_fraction=min(1.0, max(0.0, used)),
                confidence=confidence,
                role_bid_rates=role_rates,
                role_mean_bid_to_base=role_bid_ratios,
                role_win_counts=tuple(sorted(p.role_wins.items())),
            ))
        return tuple(snapshots)


@dataclass(frozen=True)
class AuctionObservation:
    """Current public auction facts; ratings are exact for humans and perturbed for bots."""

    player: PublicPlayer
    current_actor_id: str
    current_bid_cr: Decimal | None
    leading_team_id: str | None
    active_team_ids: tuple[str, ...]
    teams: tuple[PublicTeam, ...]
    can_bid: bool
    minimum_bid_cr: Decimal | None
    remaining_supply: RemainingSupply | None = None
    marginal_team_value: float = 0.0
    opponents: tuple[OpponentSummary, ...] = ()
    auction_progress: float = 0.0


class AuctionAgent(Protocol):
    rating_noise_pct: float
    def choose_action(self, observation: AuctionObservation) -> AuctionAction: ...


def _ratings_for_view(engine: AuctionEngine, team_id: str, player_id: str,
    ratings: PlayerRatings, noise_pct: float) -> PlayerRatings:
    noise_pct = min(max(noise_pct, 0.0), engine.config.max_bot_rating_noise_pct)
    if noise_pct == 0:
        return ratings
    changed = {}
    for item in fields(ratings):
        raw = getattr(ratings, item.name)
        token = f"{engine.seed_used}|{team_id}|{player_id}|{item.name}".encode("utf-8")
        noise_seed = int.from_bytes(hashlib.sha256(token).digest()[:8], "big")
        fraction = random.Random(noise_seed).uniform(-noise_pct, noise_pct)
        changed[item.name] = min(100.0, max(0.0, raw * (1.0 + fraction)))
    return PlayerRatings(**changed)


def make_observation(engine: AuctionEngine, rating_noise_pct: float = 0.0,
                     opponent_tracker: OpponentTracker | None = None,
                     *, include_marginal: bool = False) -> AuctionObservation:
    state = engine.current_lot
    if state is None or state.status != "bidding" or state.current_actor_id is None:
        raise RuntimeError("No active bidder to observe")
    legal = engine.legal_actions(state.current_actor_id)
    player = state.player
    public_player = _public_player(engine, state.current_actor_id, player, rating_noise_pct)
    future_players = engine.future_players
    role_counts: dict[str, int] = {}
    round_counts: dict[str, int] = {}
    for future in future_players:
        role_counts[future.primary_role] = role_counts.get(future.primary_role, 0) + 1
        round_counts[future.auction_round] = round_counts.get(future.auction_round, 0) + 1
    supply = RemainingSupply(
        remaining_players=len(future_players),
        role_counts=tuple(sorted(role_counts.items())),
        batting_capable=sum(p.batting_capable for p in future_players),
        bowling_capable=sum(p.bowling_capable for p in future_players),
        wicketkeepers=sum(p.is_wicketkeeper for p in future_players),
        round_counts=tuple(round_counts.items()),
    )
    marginal = 0.0
    if include_marginal:
        team = next(t for t in engine.teams if t.team_id == state.current_actor_id)
        perceived_roster = [dataclass_replace(
            item, ratings=_ratings_for_view(engine, state.current_actor_id, item.player_id,
                                            item.ratings, rating_noise_pct)
        ) for item in team.squad]
        perceived_team = Team(team.team_id, team.display_name, team.budget_cr,
                              squad=perceived_roster, spent_cr=team.spent_cr)
        perceived_candidate = dataclass_replace(player, ratings=public_player.ratings)
        marginal = perceived_team.marginal_value(perceived_candidate, engine.config)
    return AuctionObservation(
        player=public_player,
        current_actor_id=state.current_actor_id,
        current_bid_cr=state.current_bid_cr,
        leading_team_id=state.leading_team_id,
        active_team_ids=tuple(state.active_team_ids),
        teams=tuple(_public_team(team) for team in engine.teams),
        can_bid=legal["can_bid"],
        minimum_bid_cr=legal["minimum_bid_cr"],
        remaining_supply=supply,
        marginal_team_value=marginal,
        opponents=(opponent_tracker.snapshots(state.current_actor_id, tuple(_public_team(t) for t in engine.teams))
                   if opponent_tracker else ()),
        auction_progress=(len(engine.results) / len(engine.players)) if engine.players else 1.0,
    )


def run_auction(engine: AuctionEngine, agents: dict[str, AuctionAgent | Callable]) -> list:
    """Run every lot by asking the scheduled agent for one legal-interface action."""
    expected = set(team.team_id for team in engine.teams)
    if set(agents) != expected:
        raise ValueError("Provide exactly one agent for each team ID")
    tracker = OpponentTracker(tuple(team.team_id for team in engine.teams), engine.config.starting_budget_cr)
    while True:
        state = engine.start_next_lot()
        if state is None:
            break
        while state.status == "bidding":
            agent = agents[state.current_actor_id]
            noise_pct = getattr(agent, "rating_noise_pct", 0.0)
            observation = make_observation(
                engine, noise_pct, tracker,
                include_marginal=getattr(agent, "uses_marginal_value", False),
            )
            action = agent.choose_action(observation) if hasattr(agent, "choose_action") else agent(observation)
            role = state.player.primary_role
            base_price = engine.config.base_price_for(state.player)
            actor_id = observation.current_actor_id
            engine.submit_action(actor_id, action)
            tracker.observe_action(actor_id, role, base_price, action)
            if state.result is not None and state.result.winner_team_id is not None and state.result.price_cr is not None:
                tracker.observe_winning_lot(state.result.winner_team_id, role, base_price, state.result.price_cr)
    return list(engine.results)
