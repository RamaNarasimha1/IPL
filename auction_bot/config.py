"""Centralized mini-auction configuration, based on the owner's confirmed rules."""

from decimal import Decimal

from auction_bot.core.models import AuctionConfig, BasePriceBand, BidIncrementBand

DEFAULT_AUCTION_CONFIG = AuctionConfig(
    starting_budget_cr=Decimal("50"),
    bid_increment_bands=(
        BidIncrementBand(Decimal("2"), Decimal("0.10")),
        BidIncrementBand(Decimal("5"), Decimal("0.20")),
        BidIncrementBand(None, Decimal("0.25")),
    ),
    base_price_bands=(
        BasePriceBand(70, Decimal("0.20")),
        BasePriceBand(80, Decimal("1.00")),
        BasePriceBand(None, Decimal("2.00")),
    ),
)
