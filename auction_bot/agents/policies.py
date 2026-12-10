"""Transparent rule-based bot policies for Phase 3."""

from __future__ import annotations

from decimal import Decimal
import random
from typing import Callable

from auction_bot.core.engine import AuctionAction, BidAction, PassAction
from auction_bot.core.models import AuctionConfig, Team
from auction_bot.core.runner import AuctionObservation


class BotPolicy:
    """Shared decision interface and bounded perception bias for all bot styles."""

    rating_noise_pct = 0.10

    def choose_action(self, observation: AuctionObservation) -> AuctionAction:
        raise NotImplementedError

    @staticmethod
    def _team(observation: AuctionObservation):
        return next(team for team in observation.teams if team.team_id == observation.current_actor_id)

    @staticmethod
    def _quality(observation: AuctionObservation) -> float:
        ratings = observation.player.ratings
        if observation.player.primary_role == "Bowler":
            role_rating = ratings.bowling_score
        elif observation.player.primary_role in ("Batsman", "Wicketkeeper"):
            role_rating = ratings.batting_score
        else:
            role_rating = (ratings.batting_score + ratings.bowling_score) / 2
        return 0.70 * role_rating + 0.20 * ratings.overall_score + 0.10 * ratings.fielding_score

    @staticmethod
    def _can_complete_roles(observation: AuctionObservation, config: AuctionConfig) -> bool:
        team = BotPolicy._team(observation)
        player = observation.player
        batting = team.batting_capable_count + int(player.batting_capable)
        bowling = team.bowling_capable_count + int(player.bowling_capable)
        keepers = team.wicketkeeper_count + int(player.is_wicketkeeper)
        batting_gap = max(0, config.min_batting_options - batting)
        bowling_gap = max(0, config.min_bowling_options - bowling)
        keeper_gap = max(0, config.min_wicketkeepers - keepers)
        supply = observation.remaining_supply
        if supply is None:
            return False
        slots_after_purchase = config.squad_max_size - team.squad_size - 1
        squad_slots_needed = max(0, config.squad_min_size - team.squad_size - 1)
        if supply.remaining_players < squad_slots_needed:
            return False
        if min(slots_after_purchase, supply.remaining_players) < squad_slots_needed:
            return False
        role_counts = dict(supply.role_counts)
        wk_supply = role_counts.get("Wicketkeeper", 0)
        ar_supply = role_counts.get("All-rounder", 0)
        bat_supply = role_counts.get("Batsman", 0)
        bowl_supply = role_counts.get("Bowler", 0)
        limit = min(slots_after_purchase, supply.remaining_players)
        for keepers in range(min(wk_supply, limit) + 1):
            if keepers < keeper_gap:
                continue
            for all_rounders in range(min(ar_supply, limit - keepers) + 1):
                for batters in range(min(bat_supply, limit - keepers - all_rounders) + 1):
                    if keepers + all_rounders + batters < batting_gap:
                        continue
                    for bowlers in range(min(bowl_supply, limit - keepers - all_rounders - batters) + 1):
                        if all_rounders + bowlers >= bowling_gap:
                            return True
        return False

    @staticmethod
    def _completion_safe_limit(observation: AuctionObservation, config: AuctionConfig) -> Decimal:
        team = BotPolicy._team(observation)
        need_after_purchase = max(0, config.squad_min_size - team.squad_size - 1)
        cheapest_future_base = min(b.base_price_cr for b in config.base_price_bands)
        reserve = cheapest_future_base * need_after_purchase
        return max(Decimal("0"), team.remaining_budget_cr - reserve)


class StrategicBot(BotPolicy):
    style_name = "strategic"
    value_multiplier = 1.0
    market_value_multiplier = 2.0

    def __init__(self, config: AuctionConfig, *, noise_pct: float = 0.10):
        if not (0 <= noise_pct <= 0.10):
            raise ValueError("Bot rating noise cannot exceed 10 percent")
        self.config = config
        self.rating_noise_pct = noise_pct

    def need_multiplier(self, observation: AuctionObservation) -> float:
        team = self._team(observation)
        player = observation.player
        batting_need = max(0, 3 - team.batting_capable_count) / 3 if player.batting_capable else 0
        bowling_need = max(0, 3 - team.bowling_capable_count) / 3 if player.bowling_capable else 0
        keeper_need = 1.0 if player.is_wicketkeeper and team.wicketkeeper_count == 0 else 0.0
        return 1.0 + 0.20 * batting_need + 0.20 * bowling_need + 0.30 * keeper_need

    def value_ceiling(self, observation: AuctionObservation) -> Decimal:
        base = observation.player.base_price_cr
        quality = self._quality(observation)
        # A top-score player can justify several times their opening price. This
        # prevents marquee players from being capped near their base price while the
        # squad-completion reserve and engine still enforce purse/squad limits.
        rating_multiplier = Decimal(str((0.65 + quality / 100.0) * self.market_value_multiplier))
        style_multiplier = Decimal(str(self.value_multiplier * self.need_multiplier(observation)))
        team = self._team(observation)
        batting_gap = max(0, self.config.min_batting_options - team.batting_capable_count)
        bowling_gap = max(0, self.config.min_bowling_options - team.bowling_capable_count)
        keeper_gap = max(0, self.config.min_wicketkeepers - team.wicketkeeper_count)
        squad_gap = max(0, self.config.squad_min_size - team.squad_size)
        urgency_need = min(1.0, 0.45 * squad_gap / self.config.squad_min_size
                           + 0.20 * batting_gap + 0.20 * bowling_gap + 0.15 * keeper_gap)
        # As the auction clock runs down, pay a modest premium only for needs
        # that remain unresolved. The engine's budget and completion checks still cap bids.
        urgency_premium = min(0.20, 0.20 * observation.auction_progress ** 2 * urgency_need)
        pressure_premium = self.opponent_pressure(observation)
        return base * rating_multiplier * style_multiplier * Decimal(
            str(1.0 + urgency_premium + pressure_premium)
        )

    def opponent_pressure(self, observation: AuctionObservation) -> float:
        """Contest persistent high bidders, but only within this bot's own value cap."""
        leader = observation.leading_team_id
        profile = next((p for p in observation.opponents if p.team_id == leader), None)
        if profile is None or profile.turns_seen < 4:
            return 0.0
        role_ratio = profile.role_mean_bid_ratio(observation.player.primary_role)
        price_signal = min(1.0, max(0.0, (role_ratio - 1.0) / 2.0))
        frequency_signal = min(1.0, max(0.0, (profile.bidding_frequency - 0.35) / 0.45))
        win_signal = min(1.0, profile.wins / 4.0)
        confidence = min(1.0, profile.confidence)
        return min(0.16, 0.16 * confidence * max(price_signal, frequency_signal, 0.5 * win_signal))

    def raise_steps(self, observation: AuctionObservation, willingness: Decimal) -> int:
        return 1

    def choose_action(self, observation: AuctionObservation) -> AuctionAction:
        minimum = observation.minimum_bid_cr
        if not observation.can_bid or minimum is None:
            return PassAction(f"{self.style_name}: no legal affordable bid")
        if not self._can_complete_roles(observation, self.config):
            return PassAction(f"{self.style_name}: preserves slots for a valid playing team")
        willingness = min(self.value_ceiling(observation), self._completion_safe_limit(observation, self.config))
        if minimum > willingness:
            return PassAction(f"{self.style_name}: minimum {minimum} Cr exceeds value cap {willingness:.2f} Cr")
        steps = self.raise_steps(observation, willingness)
        amount = minimum
        for _ in range(steps - 1):
            amount += self.config.increment_for(amount)
        if amount > willingness:
            amount = minimum
            steps = 1
        return BidAction(amount, f"{self.style_name}: {steps}-step challenge within {willingness:.2f} Cr cap{self.decision_note()}")

    def decision_note(self) -> str:
        return ""


class AggressiveBidder(StrategicBot):
    style_name = "aggressive"
    value_multiplier = 1.25

    def __init__(self, config: AuctionConfig, *, noise_pct: float = 0.10):
        super().__init__(config, noise_pct=noise_pct)

    def raise_steps(self, observation: AuctionObservation, willingness: Decimal) -> int:
        quality = self._quality(observation)
        if quality >= 85 and observation.auction_progress < 0.55:
            return 3
        if quality >= 70 or observation.leading_team_id is not None:
            return 2
        return 1


class EconomistBidder(StrategicBot):
    style_name = "economist"
    value_multiplier = 1.00

    def __init__(self, config: AuctionConfig, *, noise_pct: float = 0.05):
        super().__init__(config, noise_pct=noise_pct)

    def raise_steps(self, observation: AuctionObservation, willingness: Decimal) -> int:
        # A measured jump tests whether a high-pressure rival will pay more, then
        # the economist still passes as soon as the price exceeds its own cap.
        if self.opponent_pressure(observation) >= 0.05 and observation.minimum_bid_cr is not None:
            if observation.minimum_bid_cr * Decimal("1.15") <= willingness:
                return 2
        return 1


class TeamBuilderBidder(StrategicBot):
    style_name = "team_builder"
    value_multiplier = 1.12
    uses_marginal_value = True

    def __init__(self, config: AuctionConfig, *, noise_pct: float = 0.07):
        super().__init__(config, noise_pct=noise_pct)

    def raise_steps(self, observation: AuctionObservation, willingness: Decimal) -> int:
        team = self._team(observation)
        player = observation.player
        fills_gap = ((player.batting_capable and team.batting_capable_count < self.config.min_batting_options)
                     or (player.bowling_capable and team.bowling_capable_count < self.config.min_bowling_options)
                     or (player.is_wicketkeeper and team.wicketkeeper_count < self.config.min_wicketkeepers))
        supply = observation.remaining_supply
        scarce = bool(supply and supply.count_role(player.primary_role) <= 3)
        if fills_gap and (scarce or self._quality(observation) >= 65) and observation.minimum_bid_cr is not None:
            if observation.minimum_bid_cr * Decimal("1.15") <= willingness:
                return 2
        return 1

    def need_multiplier(self, observation: AuctionObservation) -> float:
        team = self._team(observation)
        player = observation.player
        batting_gap = max(0, 3 - team.batting_capable_count) / 3 if player.batting_capable else 0
        bowling_gap = max(0, 3 - team.bowling_capable_count) / 3 if player.bowling_capable else 0
        keeper_gap = 1.0 if player.is_wicketkeeper and team.wicketkeeper_count == 0 else 0.0
        needs_role = bool(batting_gap or bowling_gap or keeper_gap)
        supply = observation.remaining_supply
        future_role_count = supply.count_role(player.primary_role) if supply else 0
        scarcity_bonus = (0.12 if future_role_count <= 3 else 0.05) if needs_role else 0.0
        marginal_bonus = min(0.18, max(0.0, observation.marginal_team_value) / 350.0)
        need_bonus = 0.14 * batting_gap + 0.14 * bowling_gap + 0.25 * keeper_gap
        helps_agap = bool(batting_gap or bowling_gap or keeper_gap)
        if not helps_agap:
            if player.is_wicketkeeper:
                return 0.72 * (1.0 + marginal_bonus)
            if player.batting_capable and player.bowling_capable:
                return 0.88 * (1.0 + marginal_bonus)
            return 0.65 * (1.0 + marginal_bonus)
        total_bonus = min(0.55, scarcity_bonus + marginal_bonus + need_bonus)
        return 1.0 + total_bonus


class AdaptiveTeamBuilderBidder(TeamBuilderBidder):
    """Adds a small, confidence-shrunk willingness premium for demonstrated opponent pressure."""

    style_name = "adaptive_team_builder"

    def __init__(self, config: AuctionConfig, *, noise_pct: float = 0.10):
        super().__init__(config, noise_pct=noise_pct)
        self.last_premium = 0.0

    def decision_note(self) -> str:
        return f" (opponent premium +{self.last_premium * 100:.1f}%)" if self.last_premium else " (no opponent premium)"

    def value_ceiling(self, observation: AuctionObservation) -> Decimal:
        base_value = super().value_ceiling(observation)
        prior_records = [profile for profile in observation.opponents if profile.turns_seen >= 5]
        if not prior_records:
            self.last_premium = 0.0
            return base_value
        role = observation.player.primary_role
        pressure = 0.0
        for profile in prior_records:
            role_heat = max(0.0, profile.role_bid_rate(role) - profile.bidding_frequency)
            price_heat = max(0.0, min(1.0, (profile.role_mean_bid_ratio(role) - 1.0) / 2.0))
            signal = min(1.0, max(role_heat * 2.0, price_heat))
            remaining_budget_weight = max(0.2, 1.0 - 0.5 * profile.budget_used_fraction)
            pressure = max(pressure, signal * profile.confidence * remaining_budget_weight)
        # A small prior prevents sparse observations from dominating; adjustment is capped at 10%.
        premium = min(0.10, pressure * 0.10)
        self.last_premium = premium
        return base_value * Decimal(str(1.0 + premium))


class SplitPersonalityBidder(TeamBuilderBidder):
    """Blends Team Builder, Economist, and Spoiler traits in configurable ratios."""

    style_name = "split_personality"

    def __init__(
        self,
        config: AuctionConfig,
        *,
        spoiler_weight: float = 0.55,
        team_builder_weight: float = 0.30,
        economist_weight: float = 0.15,
        noise_pct: float = 0.08,
        style_name: str = "split_personality",
    ):
        super().__init__(config, noise_pct=noise_pct)
        total = spoiler_weight + team_builder_weight + economist_weight
        if total <= 0:
            raise ValueError("Personality weights must sum to a positive value")
        self.spoiler_weight = spoiler_weight / total
        self.team_builder_weight = team_builder_weight / total
        self.economist_weight = economist_weight / total
        self.style_name = style_name
        self._last_spoiler_boost = 0.0

    def decision_note(self) -> str:
        if self._last_spoiler_boost > 0.01:
            return f" (spoiler push +{self._last_spoiler_boost * 100:.0f}%)"
        return ""

    def _rival_desperation(self, observation: AuctionObservation) -> float:
        """Estimate how badly other active/rich teams need this player's role."""
        player = observation.player
        own_id = observation.current_actor_id
        best = 0.0
        for rival in observation.teams:
            if rival.team_id == own_id:
                continue
            purse_factor = min(1.0, float(rival.remaining_budget_cr / Decimal("25")))
            gap = 0.0
            if player.is_wicketkeeper and rival.wicketkeeper_count < self.config.min_wicketkeepers:
                gap = max(gap, 1.0)
            if player.bowling_capable and rival.bowling_capable_count < self.config.min_bowling_options:
                gap = max(gap, 0.7)
            if player.batting_capable and rival.batting_capable_count < self.config.min_batting_options:
                gap = max(gap, 0.6)
            # Extra pressure if that rival is currently leading or still active.
            if rival.team_id == observation.leading_team_id:
                gap *= 1.2
            best = max(best, gap * purse_factor)
        return min(1.2, best)

    def value_ceiling(self, observation: AuctionObservation) -> Decimal:
        tb_ceiling = super().value_ceiling(observation)
        # Economist component values pure rating efficiency without Team Builder's role premium.
        econ_mult = Decimal(str(StrategicBot.need_multiplier(self, observation)))
        tb_mult = Decimal(str(self.value_multiplier * self.need_multiplier(observation)))
        econ_ceiling = tb_ceiling * (econ_mult / tb_mult) if tb_mult > 0 else tb_ceiling
        blended = (
            tb_ceiling * Decimal(str(self.team_builder_weight + self.spoiler_weight * 0.5))
            + econ_ceiling * Decimal(str(self.economist_weight + self.spoiler_weight * 0.5))
        )
        # Spoiler push: drive up bids when rivals need the player and someone else is already bidding.
        rival_need = self._rival_desperation(observation)
        bidding_live = 1.0 if observation.leading_team_id is not None else 0.35
        spoiler_boost = min(0.45, self.spoiler_weight * rival_need * bidding_live * 0.65)
        self._last_spoiler_boost = spoiler_boost
        return blended * Decimal(str(1.0 + spoiler_boost))

    def raise_steps(self, observation: AuctionObservation, willingness: Decimal) -> int:
        if self._last_spoiler_boost >= 0.15 and observation.minimum_bid_cr is not None:
            if observation.minimum_bid_cr * Decimal("1.15") <= willingness:
                return 2
        return super().raise_steps(observation, willingness)


class SpoilerHybridAlpha(SplitPersonalityBidder):
    """55% Spoiler, 30% Team Builder, 15% Economist."""

    def __init__(self, config: AuctionConfig, *, noise_pct: float = 0.08):
        super().__init__(
            config,
            spoiler_weight=0.55,
            team_builder_weight=0.30,
            economist_weight=0.15,
            noise_pct=noise_pct,
            style_name="spoiler_alpha",
        )


class SpoilerHybridBeta(SplitPersonalityBidder):
    """65% Spoiler, 15% Team Builder, 20% Economist."""

    def __init__(self, config: AuctionConfig, *, noise_pct: float = 0.10):
        super().__init__(
            config,
            spoiler_weight=0.65,
            team_builder_weight=0.15,
            economist_weight=0.20,
            noise_pct=noise_pct,
            style_name="spoiler_beta",
        )


class RandomLegalBidder(BotPolicy):
    """Baseline that randomly bids the legal minimum while reserving squad-completion funds."""

    def __init__(self, config: AuctionConfig, *, seed: int = 0,
                 bid_probability: float = 0.40, noise_pct: float = 0.10):
        if not (0 <= bid_probability <= 1):
            raise ValueError("Bid probability must be between zero and one")
        if not (0 <= noise_pct <= 0.10):
            raise ValueError("Bot rating noise cannot exceed 10 percent")
        self.config = config
        self.rng = random.Random(seed)
        self.bid_probability = bid_probability
        self.rating_noise_pct = noise_pct

    def choose_action(self, observation: AuctionObservation) -> AuctionAction:
        minimum = observation.minimum_bid_cr
        if not observation.can_bid or minimum is None:
            return PassAction("random baseline: no legal affordable bid")
        if not BotPolicy._can_complete_roles(observation, self.config):
            return PassAction("random baseline: preserves slots for role requirements")
        safe_limit = BotPolicy._completion_safe_limit(observation, self.config)
        if minimum > safe_limit or self.rng.random() >= self.bid_probability:
            return PassAction("random baseline: random pass or completion reserve")
        return BidAction(minimum, "random baseline: sampled a legal minimum bid")


def build_four_seat_agents(
    teams: list[Team],
    config: AuctionConfig,
    *,
    seed: int,
    fourth_seat: str = "random_personality",
    human_agent: Callable | object | None = None,
    seat_rotation: int = 0,
    adaptive_team_builder: bool = False,
) -> dict[str, object]:
    """Seat the three personalities and a human callback or randomly selected personality."""
    if len(teams) != 4:
        raise ValueError("Exactly four teams are required")
    team_builder_policy = AdaptiveTeamBuilderBidder if adaptive_team_builder else TeamBuilderBidder
    personalities = (AggressiveBidder, EconomistBidder, team_builder_policy)
    rotation = seat_rotation % len(personalities)
    agents: dict[str, object] = {
        teams[index].team_id: personalities[(index + rotation) % len(personalities)](config)
        for index in range(3)
    }
    if fourth_seat == "human":
        if human_agent is None:
            raise ValueError("Provide a human action callback for the fourth seat")
        agents[teams[3].team_id] = human_agent
    elif fourth_seat == "random_personality":
        choices = personalities
        selected = random.Random(seed + 3).choice(choices)
        agents[teams[3].team_id] = selected(config)
    else:
        raise ValueError("fourth_seat must be 'human' or 'random_personality'")
    return agents
