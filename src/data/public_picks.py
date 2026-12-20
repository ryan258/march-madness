"""Load public pick percentages for bracket pool optimization."""

import logging
import math
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import BinaryIO, TextIO

import pandas as pd

logger = logging.getLogger(__name__)

# Relative seed weights for estimated public ownership when picks are unavailable.
SEED_DEFAULTS: dict[int, dict[int, float]] = {
    1:  {1: 99.0, 2: 90.0, 3: 65.0, 4: 45.0, 5: 30.0, 6: 25.0},
    2:  {1: 94.0, 2: 70.0, 3: 40.0, 4: 22.0, 5: 12.0, 6: 8.0},
    3:  {1: 85.0, 2: 50.0, 3: 25.0, 4: 12.0, 5: 5.0,  6: 3.0},
    4:  {1: 79.0, 2: 40.0, 3: 18.0, 4: 8.0,  5: 3.0,  6: 2.0},
    5:  {1: 62.0, 2: 28.0, 3: 12.0, 4: 5.0,  5: 2.0,  6: 1.0},
    6:  {1: 63.0, 2: 30.0, 3: 13.0, 4: 5.0,  5: 2.0,  6: 1.0},
    7:  {1: 60.0, 2: 22.0, 3: 8.0,  4: 3.0,  5: 1.0,  6: 0.5},
    8:  {1: 50.0, 2: 15.0, 3: 5.0,  4: 2.0,  5: 0.5,  6: 0.3},
    9:  {1: 50.0, 2: 12.0, 3: 4.0,  4: 1.5,  5: 0.4,  6: 0.2},
    10: {1: 40.0, 2: 15.0, 3: 5.0,  4: 2.0,  5: 0.5,  6: 0.3},
    11: {1: 37.0, 2: 12.0, 3: 5.0,  4: 2.0,  5: 0.5,  6: 0.3},
    12: {1: 38.0, 2: 10.0, 3: 3.0,  4: 1.0,  5: 0.3,  6: 0.1},
    13: {1: 21.0, 2: 5.0,  3: 1.5,  4: 0.5,  5: 0.1,  6: 0.05},
    14: {1: 15.0, 2: 3.0,  3: 0.8,  4: 0.2,  5: 0.05, 6: 0.02},
    15: {1: 6.0,  2: 1.0,  3: 0.3,  4: 0.1,  5: 0.02, 6: 0.01},
    16: {1: 1.0,  2: 0.2,  3: 0.05, 4: 0.01, 5: 0.005, 6: 0.002},
}


class PublicPicksLoader:
    """Load and manage public pick percentages."""

    @staticmethod
    def load_from_csv(path: str | Path | BinaryIO | TextIO) -> pd.DataFrame:
        """Load public pick percentages from CSV.

        Identify teams by team_id or team_name, and provide one or more round
        columns (round_1 through round_6). Blank picks use estimates.
        """
        if isinstance(path, (str, Path)) and not Path(path).is_file():
            logger.warning("Public picks CSV not found: %s", path)
            return pd.DataFrame()
        if hasattr(path, "seek"):
            path.seek(0)
        try:
            df = pd.read_csv(path, dtype="string", keep_default_na=False)
        except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
            raise ValueError(f"Cannot read public picks CSV: {error}") from error

        df.columns = df.columns.str.strip().str.lower()
        relevant_columns = {"team_id", "team_name", *(f"round_{r}" for r in range(1, 7))}
        mangled_duplicate = any(
            col.rpartition(".")[0] in relevant_columns and col.rpartition(".")[2].isdecimal()
            for col in df.columns
        )
        if not df.columns.is_unique or mangled_duplicate:
            raise ValueError("Public picks CSV has repeated column names.")
        if df.empty:
            raise ValueError("Public picks CSV has no team rows.")
        ids = df.get("team_id", pd.Series("", index=df.index)).str.strip()
        names = df.get("team_name", pd.Series("", index=df.index)).str.strip()
        if (ids.eq("") & names.eq("")).any():
            raise ValueError("Every public-pick row needs a team_id or team_name.")
        identifiers = ("id:" + ids).where(ids.ne(""), "name:" + names.str.casefold())
        if identifiers.duplicated().any():
            raise ValueError("Public picks CSV has repeated team IDs or name-only rows.")
        df["team_id"] = ids
        df["team_name"] = names

        round_cols = [f"round_{r}" for r in range(1, 7) if f"round_{r}" in df]
        if not round_cols:
            raise ValueError("Public picks CSV needs at least one round_1 through round_6 column.")
        for col in round_cols:
            raw = df[col].str.strip()
            numeric = pd.to_numeric(raw, errors="coerce")
            invalid = raw.ne("") & ~numeric.between(0, 100).fillna(False)
            if invalid.any():
                row = int(invalid[invalid].index[0]) + 2
                raise ValueError(f"Public picks row {row}, {col}, needs a number from 0 to 100.")
            df[col] = numeric
        if not df[round_cols].notna().any().any():
            raise ValueError("Public picks CSV has no percentages.")
        logger.info("Loaded public picks for %d teams, %d rounds", len(df), len(round_cols))
        return df

    @staticmethod
    def create_seed_based_defaults() -> dict[int, dict[int, float]]:
        """Return the seed weights used to estimate public ownership."""
        return {seed: rounds.copy() for seed, rounds in SEED_DEFAULTS.items()}

    @staticmethod
    def get_pick_pct_for_team(
        seed: int,
        team_name: str | None = None,
        csv_data: pd.DataFrame | None = None,
        *,
        team_id: str | None = None,
    ) -> dict[int, float]:
        """Get per-round public pick percentages for a team.

        Looks up supplied values and falls back to seed weights per round.
        Use field_pick_percentages for estimates constrained to a full field.
        """
        defaults = SEED_DEFAULTS.get(seed, SEED_DEFAULTS[8])
        supplied = _supplied_percentages(csv_data, team_id=team_id, team_name=team_name)
        return {**defaults, **supplied}


def _supplied_percentages(
    csv_data: pd.DataFrame | None,
    *,
    team_id: str | None = None,
    team_name: str | None = None,
) -> dict[int, float]:
    if csv_data is None or csv_data.empty:
        return {}
    match = pd.DataFrame()
    if team_id is not None and "team_id" in csv_data:
        match = csv_data[csv_data["team_id"].astype("string").str.strip() == team_id]
    if match.empty and team_name and "team_name" in csv_data:
        matches = csv_data["team_name"].astype("string").str.strip().str.casefold()
        by_name = csv_data[matches == team_name.strip().casefold()]
        if team_id is not None and "team_id" in by_name:
            by_name = by_name[by_name["team_id"].fillna("").astype(str).str.strip().eq("")]
        match = by_name
    if len(match) != 1:
        return {}

    row = match.iloc[0]
    percentages = {}
    for round_num in range(1, 7):
        value = row.get(f"round_{round_num}")
        if pd.notna(value) and str(value).strip():
            number = float(value)
            if not math.isfinite(number) or not 0 <= number <= 100:
                raise ValueError(f"Public pick for {team_name or team_id}, round {round_num}, is invalid.")
            percentages[round_num] = number
    return percentages


def field_pick_percentages(
    teams: Sequence[tuple[str, str, int]],
    csv_data: pd.DataFrame | None = None,
) -> tuple[dict[str, dict[int, float]], dict[str, set[int]]]:
    """Fill missing ownership for a resolved 64-team field in bracket order.

    CSV values are preserved. Estimates fill each bracket game's remaining
    ownership using seed weights, up to each team's previous-round ownership.
    """
    if len(teams) != 64 or len({team_id for team_id, _, _ in teams}) != 64:
        raise ValueError("Public ownership requires 64 distinct teams in bracket order.")
    name_counts = Counter(name.strip().casefold() for _, name, _ in teams)
    percentages = {
        team_id: _supplied_percentages(
            csv_data, team_id=team_id,
            team_name=team_name if name_counts[team_name.strip().casefold()] == 1 else None,
        )
        for team_id, team_name, _ in teams
    }
    supplied = {team_id: set(rounds) for team_id, rounds in percentages.items()}
    for round_num in range(1, 7):
        width = 2 ** round_num
        for index in range(0, len(teams), width):
            game = index // width + 1
            _fill_round(teams[index:index + width], percentages, round_num, game)
    return percentages, supplied


def _fill_round(
    teams: Sequence[tuple[str, str, int]],
    percentages: dict[str, dict[int, float]],
    round_num: int,
    game: int,
) -> None:
    # Published percentages may be rounded, so keep provided values within
    # half a percentage point of the bracket constraints.
    tolerance = 0.5
    total = 0.0
    capacity = {}
    weights = {}
    for team_id, team_name, seed in teams:
        team_rounds = percentages[team_id]
        prior = team_rounds.get(round_num - 1, 100.0)
        later = max((pct for r, pct in team_rounds.items() if r > round_num), default=0.0)
        value = team_rounds.get(round_num, later)
        if value > prior + tolerance or value + tolerance < later:
            raise ValueError(f"Public picks for {team_name} increase between rounds. Check the CSV.")
        total += value
        if round_num not in team_rounds:
            team_rounds[round_num] = value
            capacity[team_id] = max(prior - value, 0.0)
            weights[team_id] = SEED_DEFAULTS.get(seed, SEED_DEFAULTS[8])[round_num]

    remaining = 100.0 - total
    if remaining < -tolerance or remaining > sum(capacity.values()) + tolerance:
        raise ValueError(
            f"Public picks for round {round_num}, game {game}, cannot total 100%. Check the CSV."
        )
    remaining = min(remaining, sum(capacity.values()))
    while remaining > 1e-9 and weights:
        weight_total = sum(weights.values())
        shares = {team_id: remaining * weight / weight_total for team_id, weight in weights.items()}
        capped = [team_id for team_id, share in shares.items() if share > capacity[team_id]]
        if not capped:
            for team_id, share in shares.items():
                percentages[team_id][round_num] += share
            break
        for team_id in capped:
            percentages[team_id][round_num] += capacity[team_id]
            remaining -= capacity[team_id]
            del weights[team_id]
