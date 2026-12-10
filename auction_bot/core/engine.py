"""Seedable, seat-ordered auction engine with public actions and outcomes."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import random
import secrets
from typing import Union

from auction_bot.core.models import AuctionConfig, Player, Team


@dataclass(frozen=True)
class BidAction:
    amount_cr: Decimal
    reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "amount_cr", Decimal(str(self.amount_cr)))


@dataclass(frozen=True)
class PassAction:
    reason: str = ""
    permanent: bool = False


AuctionAction = Union[BidAction, PassAction]


@dataclass
class AuctionState:
    player: Player
    current_bid_cr: Decimal | None
    leading_team_id: str | None
    active_team_ids: list[str]
    current_actor_id: str | None
    seat_order: tuple[str, ...]
    status: str = "bidding"
    action_log: list[dict] = field(default_factory=list)
    result: "LotResult | None" = None
    opted_out_team_ids: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class LotResult:
    player_id: str
    player_name: str
    status: str
    winner_team_id: str | None
    price_cr: Decimal | None
    actions: tuple[dict, ...] = ()


class AuctionEngine:
    """Owns legal actions, lot progression, payments, and sold/unsold outcomes."""

    def __init__(self, players: list[Player], teams: list[Team], config: AuctionConfig):
        if not (4 <= len(teams) <= 10):
            raise ValueError("The mini auction requires between 4 and 10 teams/seats")
        if len({team.team_id for team in teams}) != len(teams):
            raise ValueError("Team IDs must be unique")
        if any(team.squad or team.spent_cr for team in teams):
            raise ValueError("Auction teams must start with empty squads and no spending")
        if any(team.budget_cr != config.starting_budget_cr for team in teams):
            raise ValueError("Every team budget must match the configured starting budget")
        if len({player.player_id for player in players}) != len(players):
            raise ValueError("Player IDs must be unique")
        if len({player.auction_lot for player in players}) != len(players):
            raise ValueError("Auction lot numbers must be unique")
        source_order = sorted(players, key=lambda player: player.auction_lot)
        by_round: dict[str, list[Player]] = {}
        for player in source_order:
            by_round.setdefault(player.auction_round, []).append(player)
        self.seed_used = config.random_seed if config.random_seed is not None else secrets.randbits(64)
        rng = random.Random(self.seed_used)
        randomized_players: list[Player] = []
        for round_players in by_round.values():
            rng.shuffle(round_players)
            randomized_players.extend(round_players)
        self.players = randomized_players
        self.teams = teams
        self.config = config
        self._team_by_id = {team.team_id: team for team in teams}
        self._seat_ids = [team.team_id for team in teams]
        self._next_lot_index = 0
        self.current_lot: AuctionState | None = None
        self.results: list[LotResult] = []
        self.finished = False

    @property
    def future_players(self) -> tuple[Player, ...]:
        """Players after the active lot in the randomized auction order."""
        return tuple(self.players[self._next_lot_index:])

    @classmethod
    def make_teams(cls, config: AuctionConfig, names: tuple[str, ...] = (
        "Aggressive", "Economist", "Team Builder", "Human",
    )) -> list[Team]:
        return [Team(f"T{index + 1}", name, config.starting_budget_cr) for index, name in enumerate(names)]

    def start_next_lot(self) -> AuctionState | None:
        if self.current_lot is not None and self.current_lot.status == "bidding":
            raise RuntimeError("The current lot has not finished")
        if self._next_lot_index >= len(self.players):
            self.finished = True
            self.current_lot = None
            return None
        player = self.players[self._next_lot_index]
        self._next_lot_index += 1
        first_seat = self._next_lot_index - 1
        rotation = first_seat % len(self._seat_ids)
        seat_order = tuple(self._seat_ids[rotation:] + self._seat_ids[:rotation])
        state = AuctionState(
            player=player,
            current_bid_cr=None,
            leading_team_id=None,
            active_team_ids=list(seat_order),
            current_actor_id=seat_order[0],
            seat_order=seat_order,
        )
        self.current_lot = state
        return state

    def legal_actions(self, team_id: str | None = None, *, ignore_turn: bool = False) -> dict:
        state = self._require_live_lot()
        actor = team_id or state.current_actor_id
        if not ignore_turn and actor != state.current_actor_id:
            raise ValueError(f"It is {state.current_actor_id}'s turn, not {actor}'s")
        if actor is None:
            raise RuntimeError("No bidder is currently scheduled")
        team = self._team_by_id[actor]
        min_amount = (
            self.config.base_price_for(state.player)
            if state.current_bid_cr is None
            else state.current_bid_cr + self.config.increment_for(state.current_bid_cr)
        )
        can_bid = (
            actor in state.active_team_ids
            and actor != state.leading_team_id
            and team.can_buy(state.player, min_amount, max_squad_size=self.config.squad_max_size)
        )
        return {"team_id": actor, "can_pass": True, "can_bid": can_bid,
                "minimum_bid_cr": min_amount if can_bid else None}

    def submit_action(self, team_id: str, action: AuctionAction) -> AuctionState:
        state = self._require_live_lot()
        if team_id != state.current_actor_id:
            raise ValueError(f"It is {state.current_actor_id}'s turn, not {team_id}'s")
        if team_id not in state.active_team_ids:
            raise ValueError("A team that passed is out of this lot")
        if team_id == state.leading_team_id:
            raise ValueError("The leading bidder is skipped until another team raises")

        if isinstance(action, PassAction):
            state.action_log.append({"team_id": team_id, "action": "PASS", "reason": action.reason})
            state.active_team_ids.remove(team_id)
            if action.permanent:
                state.opted_out_team_ids.add(team_id)
        elif isinstance(action, BidAction):
            minimum = self.legal_actions(team_id)["minimum_bid_cr"]
            if minimum is None:
                raise ValueError("This team cannot afford the next legal bid or has no squad slot")
            if action.amount_cr < minimum:
                raise ValueError(f"Bid must be at least {minimum} Cr")
            if action.amount_cr.as_tuple().exponent < -2:
                raise ValueError("Bids must use increments of ₹1 lakh or larger (two decimal places in Cr)")
            team = self._team_by_id[team_id]
            if not team.can_buy(state.player, action.amount_cr, max_squad_size=self.config.squad_max_size):
                raise ValueError("Bid exceeds the team's budget or squad limit")
            state.current_bid_cr = action.amount_cr
            state.leading_team_id = team_id
            state.active_team_ids = [
                tid for tid in state.seat_order if tid not in state.opted_out_team_ids
            ]
            state.action_log.append({"team_id": team_id, "action": "BID",
                                     "amount_cr": action.amount_cr, "reason": action.reason})
        else:
            raise TypeError("Action must be BidAction or PassAction")

        self._advance_or_close(state, team_id)
        return state

    def _advance_or_close(self, state: AuctionState, last_actor_id: str) -> None:
        start = state.seat_order.index(last_actor_id)
        for offset in range(1, len(state.seat_order) + 1):
            candidate = state.seat_order[(start + offset) % len(state.seat_order)]
            if candidate in state.active_team_ids and candidate != state.leading_team_id:
                state.current_actor_id = candidate
                return
        self.close_current_lot()

    def close_current_lot(self) -> AuctionState:
        """Close the active lot immediately (e.g. when a common countdown timer expires)."""
        state = self._require_live_lot()
        state.current_actor_id = None
        if state.leading_team_id is None:
            state.status = "unsold"
            result = LotResult(state.player.player_id, state.player.player_name, "unsold", None, None,
                               tuple(state.action_log))
        else:
            winner = self._team_by_id[state.leading_team_id]
            assert state.current_bid_cr is not None
            winner.buy(state.player, state.current_bid_cr, max_squad_size=self.config.squad_max_size)
            state.status = "sold"
            result = LotResult(state.player.player_id, state.player.player_name, "sold",
                               winner.team_id, state.current_bid_cr, tuple(state.action_log))
        state.result = result
        self.results.append(result)
        return state

    def _require_live_lot(self) -> AuctionState:
        if self.current_lot is None or self.current_lot.status != "bidding":
            raise RuntimeError("Start a new lot before submitting or querying actions")
        return self.current_lot

    def final_squad_validation(self) -> dict[str, list[str]]:
        """Return squad and valid-lineup issues for every team after the last lot."""
        return {
            team.team_id: team.validate_completed_squad(self.config)
            for team in self.teams
        }

    @property
    def current_actor(self) -> Team | None:
        if self.current_lot is None or self.current_lot.current_actor_id is None:
            return None
        return self._team_by_id[self.current_lot.current_actor_id]
