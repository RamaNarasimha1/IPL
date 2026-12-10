"""Phase 3 rule-based agents."""

from auction_bot.agents.policies import (
    AdaptiveTeamBuilderBidder, AggressiveBidder, EconomistBidder, RandomLegalBidder,
    SplitPersonalityBidder, SpoilerHybridAlpha, SpoilerHybridBeta, TeamBuilderBidder,
    build_four_seat_agents,
)

__all__ = [
    "AdaptiveTeamBuilderBidder", "AggressiveBidder", "EconomistBidder", "RandomLegalBidder",
    "SplitPersonalityBidder", "SpoilerHybridAlpha", "SpoilerHybridBeta", "TeamBuilderBidder",
    "build_four_seat_agents",
]
