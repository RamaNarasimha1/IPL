"""Load either the legacy demo pool or the 2026 IPL career-stat pool."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

EXPECTED_PLAYER_COUNT = 70
EXPECTED_ROLE_COUNTS = {
    "Batsman": 20,
    "Bowler": 20,
    "All-rounder": 15,
    "Wicketkeeper": 15,
}
ROLE_CAPABILITIES = {
    "Batsman": (True, False, False),
    "Bowler": (False, True, False),
    "All-rounder": (True, True, False),
    "Wicketkeeper": (True, False, True),
}

METADATA_COLUMNS = (
    "player_id", "auction_lot", "auction_round", "player_name", "primary_role",
    "specialism", "batting_capable", "bowling_capable", "is_wicketkeeper",
)
COUNT_STAT_COLUMNS = (
    "ipl_batting_innings", "ipl_runs", "ipl_balls_faced", "ipl_high_score", "ipl_fours",
    "ipl_sixes", "ipl_fifties", "ipl_hundreds", "ipl_overs_bowled", "ipl_wickets",
    "ipl_balls_bowled", "ipl_catches", "ipl_run_outs", "ipl_stumpings",
)
RATE_STAT_COLUMNS = (
    "ipl_batting_average", "ipl_strike_rate", "ipl_economy", "ipl_bowling_average",
    "ipl_bowling_strike_rate",
)
REAL_STATS_COLUMNS = (*METADATA_COLUMNS, *COUNT_STAT_COLUMNS, *RATE_STAT_COLUMNS)
DERIVED_RATING_COLUMNS = (
    "batting_score", "bowling_score", "fielding_score", "overall_score",
)

LEGACY_RATING_COLUMNS = (
    "batting_rating_synthetic", "bowling_rating_synthetic", "fielding_rating_synthetic",
    "consistency_rating_synthetic", "recent_form_rating_synthetic",
    "potential_rating_synthetic", "overall_rating_synthetic",
)
LEGACY_REQUIRED_COLUMNS = (
    *METADATA_COLUMNS, "simulated_age", "simulated_experience_years", *LEGACY_RATING_COLUMNS,
    "base_price_cr_synthetic", "data_status",
)


@dataclass(frozen=True)
class ValidationReport:
    row_count: int
    role_counts: dict[str, int]
    missing_values: dict[str, int]
    duplicate_player_ids: int
    capability_mismatches: int
    columns: tuple[str, ...]
    numeric_ranges: dict[str, tuple[float, float]]
    errors: tuple[str, ...]
    data_kind: str = "unknown"

    @property
    def valid(self) -> bool:
        return not self.errors

    def format(self) -> str:
        lines = [
            f"Player rows: {self.row_count}",
            f"Data type: {self.data_kind}",
            f"Schema ({len(self.columns)} columns): {', '.join(self.columns)}",
            f"Unique player IDs: {self.row_count - self.duplicate_player_ids}",
            "Role counts: " + ", ".join(f"{role}={count}" for role, count in self.role_counts.items()),
            f"Missing values: {sum(self.missing_values.values())}",
            f"Duplicate player IDs: {self.duplicate_player_ids}",
            f"Capability mismatches: {self.capability_mismatches}",
            f"Validation: {'PASS' if self.valid else 'FAIL'}",
        ]
        if self.numeric_ranges:
            lines.append("Numeric ranges: " + "; ".join(
                f"{name}={low:g}..{high:g}" for name, (low, high) in self.numeric_ranges.items()
            ))
        if self.errors:
            lines.extend(f"- {error}" for error in self.errors)
        return "\n".join(lines)


def _is_real_stats_frame(players: pd.DataFrame) -> bool:
    return set(REAL_STATS_COLUMNS).issubset(players.columns)


def _percentile(values: pd.Series, eligible: pd.Series, *, higher_is_better: bool = True) -> pd.Series:
    """Return 0–100 within-pool percentiles; ties share their average rank."""
    numeric = pd.to_numeric(values, errors="coerce")
    result = pd.Series(50.0, index=values.index, dtype=float)
    valid = eligible & numeric.notna()
    if valid.any():
        ranked = numeric[valid] if higher_is_better else -numeric[valid]
        result.loc[valid] = ranked.rank(method="average", pct=True) * 100.0
    return result


def add_role_based_ratings(players: pd.DataFrame) -> pd.DataFrame:
    """Derive transparent 0–100 scores from career IPL totals for the current pool.

    Batting = 40% runs, 35% average, 25% strike rate percentiles among batting-capable
    players. Rate stats use a neutral percentile until ten batting innings. Bowling =
    40% wickets, 25% economy, 20% bowling average, 15% bowling strike-rate percentiles
    among bowling-capable players. Bowling rates use a neutral percentile until 20 overs.
    Fielding = 60% catches, 20% run-outs, 20% stumpings percentiles across the pool.
    The role blend is batting for batters, bowling for bowlers, 55/45 batting/bowling
    for all-rounders, and 75/25 batting/fielding for wicketkeepers. It is calibrated
    to an auction score with 25 + 0.9 * role blend, capped at 100. No IPL record scores 0.
    """
    if not _is_real_stats_frame(players):
        return players.copy()
    frame = players.copy()
    batting_eligible = frame["batting_capable"].astype(bool)
    bowling_eligible = frame["bowling_capable"].astype(bool)
    has_batting_record = frame["ipl_batting_innings"].fillna(0).gt(0)
    has_bowling_record = frame["ipl_balls_bowled"].fillna(0).gt(0)

    batting_volume = _percentile(frame["ipl_runs"], batting_eligible)
    enough_batting_sample = frame["ipl_batting_innings"].fillna(0).ge(10)
    batting_average = _percentile(
        frame["ipl_batting_average"], batting_eligible & enough_batting_sample
    )
    batting_strike = _percentile(
        frame["ipl_strike_rate"], batting_eligible & enough_batting_sample
    )
    frame["batting_score"] = (
        0.40 * batting_volume + 0.35 * batting_average + 0.25 * batting_strike
    ).where(has_batting_record, 0.0).clip(0.0, 100.0)

    bowling_volume = _percentile(frame["ipl_wickets"], bowling_eligible)
    enough_bowling_sample = frame["ipl_overs_bowled"].fillna(0).ge(20)
    economy = _percentile(
        frame["ipl_economy"], bowling_eligible & enough_bowling_sample,
        higher_is_better=False,
    )
    bowling_average = _percentile(
        frame["ipl_bowling_average"], bowling_eligible & enough_bowling_sample,
        higher_is_better=False,
    )
    bowling_strike = _percentile(
        frame["ipl_bowling_strike_rate"], bowling_eligible & enough_bowling_sample,
        higher_is_better=False,
    )
    frame["bowling_score"] = (
        0.40 * bowling_volume + 0.25 * economy + 0.20 * bowling_average + 0.15 * bowling_strike
    ).where(has_bowling_record, 0.0).clip(0.0, 100.0)

    catches = _percentile(frame["ipl_catches"], pd.Series(True, index=frame.index))
    run_outs = _percentile(frame["ipl_run_outs"], pd.Series(True, index=frame.index))
    stumpings = _percentile(frame["ipl_stumpings"], pd.Series(True, index=frame.index))
    any_record = has_batting_record | has_bowling_record
    frame["fielding_score"] = (
        0.60 * catches + 0.20 * run_outs + 0.20 * stumpings
    ).where(any_record, 0.0).clip(0.0, 100.0)

    role_blend = pd.Series(0.0, index=frame.index)
    for role, mask in (
        ("Batsman", frame["primary_role"].eq("Batsman")),
        ("Bowler", frame["primary_role"].eq("Bowler")),
        ("All-rounder", frame["primary_role"].eq("All-rounder")),
        ("Wicketkeeper", frame["primary_role"].eq("Wicketkeeper")),
    ):
        if role == "Batsman":
            score = frame["batting_score"]
        elif role == "Bowler":
            score = frame["bowling_score"]
        elif role == "All-rounder":
            score = 0.55 * frame["batting_score"] + 0.45 * frame["bowling_score"]
        else:
            score = 0.75 * frame["batting_score"] + 0.25 * frame["fielding_score"]
        role_blend.loc[mask] = score[mask]
    frame["overall_score"] = (
        (25.0 + 0.90 * role_blend).where(any_record, 0.0).clip(0.0, 100.0).round(1)
    )
    for col in DERIVED_RATING_COLUMNS[:-1]:
        frame[col] = frame[col].round(1)
    return frame


def validate_players(players: pd.DataFrame) -> ValidationReport:
    errors: list[str] = []
    real_stats = _is_real_stats_frame(players)
    required = REAL_STATS_COLUMNS if real_stats else LEGACY_REQUIRED_COLUMNS
    absent = [column for column in required if column not in players.columns]
    if absent:
        return ValidationReport(
            len(players), {}, {}, 0, 0, tuple(map(str, players.columns)), {},
            (f"Missing required columns: {', '.join(absent)}",),
            "real IPL career stats" if real_stats else "legacy synthetic demo",
        )

    missing_columns = list(required)
    if real_stats:
        # Undefined rates are intentionally blank when their denominator is unavailable.
        missing_columns = [c for c in required if c not in RATE_STAT_COLUMNS]
    missing = {str(k): int(v) for k, v in players[missing_columns].isna().sum().items()}
    missing_total = sum(missing.values())
    if missing_total:
        errors.append(f"Found {missing_total} missing required values")
    if len(players) != EXPECTED_PLAYER_COUNT:
        errors.append(f"Expected {EXPECTED_PLAYER_COUNT} players, found {len(players)}")
    duplicates = int(players["player_id"].duplicated().sum())
    if duplicates:
        errors.append(f"Found {duplicates} duplicate player IDs")

    roles = players["primary_role"].value_counts(dropna=False).to_dict()
    role_counts = {str(role): int(count) for role, count in roles.items()}
    if role_counts != EXPECTED_ROLE_COUNTS:
        errors.append(f"Role counts differ from expected: {role_counts}")

    mismatch = pd.Series(False, index=players.index)
    flag_columns = ("batting_capable", "bowling_capable", "is_wicketkeeper")
    unknown_roles = sorted(set(players["primary_role"].dropna()) - set(ROLE_CAPABILITIES))
    if unknown_roles:
        errors.append(f"Unknown primary roles: {', '.join(unknown_roles)}")
    for role, expected in ROLE_CAPABILITIES.items():
        mask = players["primary_role"].eq(role)
        for column, expected_value in zip(flag_columns, expected):
            mismatch |= mask & players[column].ne(expected_value)
    mismatch_count = int(mismatch.sum())
    if mismatch_count:
        errors.append(f"Found {mismatch_count} rows with capability flags inconsistent with role")

    if real_stats:
        numeric_columns = (*COUNT_STAT_COLUMNS, *RATE_STAT_COLUMNS)
        for column in numeric_columns:
            values = pd.to_numeric(players[column], errors="coerce")
            if column in COUNT_STAT_COLUMNS and values.isna().any():
                errors.append(f"{column} contains non-numeric or missing values")
            if column in RATE_STAT_COLUMNS and (players[column].notna() & values.isna()).any():
                errors.append(f"{column} contains non-numeric values")
            if (values.dropna() < 0).any():
                errors.append(f"{column} cannot contain negative values")
    else:
        numeric_columns = ["auction_lot", "simulated_age", "simulated_experience_years",
                           *LEGACY_RATING_COLUMNS, "base_price_cr_synthetic"]
        for column in numeric_columns:
            values = pd.to_numeric(players[column], errors="coerce")
            if values.isna().any():
                errors.append(f"{column} contains non-numeric values")
        for column in LEGACY_RATING_COLUMNS:
            values = pd.to_numeric(players[column], errors="coerce")
            if values.notna().any() and not values.dropna().between(0, 100).all():
                errors.append(f"{column} must be between 0 and 100")
        prices = pd.to_numeric(players["base_price_cr_synthetic"], errors="coerce")
        if prices.notna().any() and not prices.dropna().between(0.1, 20).all():
            errors.append("base_price_cr_synthetic must be between 0.1 and 20 Cr")

    numeric_ranges: dict[str, tuple[float, float]] = {}
    range_columns = COUNT_STAT_COLUMNS if real_stats else (*LEGACY_RATING_COLUMNS, "base_price_cr_synthetic")
    for column in range_columns:
        values = pd.to_numeric(players[column], errors="coerce").dropna()
        if not values.empty:
            numeric_ranges[column] = (float(values.min()), float(values.max()))

    return ValidationReport(
        len(players), role_counts, missing, duplicates, mismatch_count,
        tuple(map(str, players.columns)), numeric_ranges, tuple(errors),
        "real IPL career stats through 2026" if real_stats else "legacy synthetic demo",
    )


def load_players(csv_path: str | Path) -> pd.DataFrame:
    """Load and validate the real-stat roster (or legacy pool for old experiments)."""
    players = pd.read_csv(csv_path)
    report = validate_players(players)
    if not report.valid:
        raise ValueError(report.format())
    return add_role_based_ratings(players) if _is_real_stats_frame(players) else players


def validate_file(csv_path: str | Path) -> ValidationReport:
    """Read a CSV and return a validation report without raising on data issues."""
    return validate_players(pd.read_csv(csv_path))
