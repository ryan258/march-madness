"""Normalize team boxscore columns at the provider boundary."""

import logging
import re

import numpy as np
import pandas as pd

from src.data.team_mapping import normalize_team_id

logger = logging.getLogger(__name__)

COLUMN_ALIASES = {
    "season": ("season", "season_year"),
    "team_id": ("team_id", "team_uid"),
    "team_name": ("team_location", "team_short_display_name", "team_display_name", "team_name"),
    "game_id": ("game_id", "event_id"),
    "game_date": ("game_date", "game_date_time", "game_datetime", "date"),
    "team_score": ("team_score", "points", "pts", "score"),
    "opponent_team_id": ("opponent_team_id", "opponent_id", "opp_team_id", "opponent_team_uid"),
    "opponent_team_score": ("opponent_team_score", "opp_points", "opponent_points", "opp_pts"),
    "field_goals_made": ("field_goals_made", "fgm"),
    "field_goals_attempted": ("field_goals_attempted", "fga"),
    "three_point_field_goals_made": ("three_point_field_goals_made", "fg3m", "three_point_makes"),
    "free_throws_attempted": ("free_throws_attempted", "fta"),
    "offensive_rebounds": ("offensive_rebounds", "oreb"),
    "turnovers": ("total_turnovers", "turnovers", "to"),
    "team_conference": ("team_conference", "conference", "conference_name", "team_conference_name"),
    "boxscore_source": ("boxscore_source",),
}
POSSESSION_COLUMNS = ("field_goals_attempted", "offensive_rebounds", "turnovers", "free_throws_attempted")
CORE_COLUMNS = ("season", "team_id", "game_date", "team_score", "opponent_team_score", *POSSESSION_COLUMNS)
NUMERIC_COLUMNS = (
    "team_score", "opponent_team_score", "field_goals_made", "three_point_field_goals_made",
    *POSSESSION_COLUMNS,
)


def estimate_possessions(rows: pd.DataFrame) -> pd.Series:
    """Estimate possessions from canonical numeric boxscore columns."""
    fga, oreb, turnovers, fta = (rows[column] for column in POSSESSION_COLUMNS)
    return fga - oreb + turnovers + 0.475 * fta


def select_boxscore_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Select known columns across snake_case, camelCase and short aliases."""
    def token(name: str) -> str:
        return re.sub(r"[^a-z0-9]", "", str(name).lower())

    source_columns = {token(name): name for name in data.columns}
    selected = {}
    for column, aliases in COLUMN_ALIASES.items():
        values = None
        for alias in aliases:
            if token(alias) in source_columns:
                alternate = data[source_columns[token(alias)]]
                if values is None:
                    values = alternate
                else:
                    values = values.astype(object).where(values.notna(), alternate)
                if values.notna().all():
                    break
        if values is not None:
            selected[column] = values
    return pd.DataFrame(selected, index=data.index)


def normalize_boxscores(data: pd.DataFrame, *, season: int | None = None) -> pd.DataFrame:
    """Validate the minimum usable schema and normalize completed team-game rows."""
    if data.empty:
        return pd.DataFrame()

    rows = select_boxscore_columns(data)
    if "season" not in rows and season is not None:
        rows["season"] = season
    missing = sorted(set(CORE_COLUMNS) - set(rows.columns))
    if missing:
        raise ValueError(f"Team boxscores missing required columns: {', '.join(missing)}")

    for column in ("team_id", "opponent_team_id", "game_id"):
        if column in rows:
            rows[column] = rows[column].map(normalize_team_id)

    rows["season"] = pd.to_numeric(rows["season"], errors="coerce")
    rows["game_date"] = pd.to_datetime(rows["game_date"], errors="coerce", format="mixed", utc=True)
    for column in NUMERIC_COLUMNS:
        if column in rows:
            values = pd.to_numeric(rows[column], errors="coerce")
            rows[column] = values.where(np.isfinite(values) & (values >= 0))

    valid = rows[list(CORE_COLUMNS)].notna().all(axis=1)
    valid &= rows["season"].between(1900, 2200) & (rows["season"] % 1 == 0)
    date_year = rows["game_date"].dt.year
    valid &= date_year.eq(rows["season"]) | date_year.eq(rows["season"] - 1)
    valid &= (rows["team_score"] > 0) & (rows["opponent_team_score"] > 0)
    valid &= rows["team_score"] != rows["opponent_team_score"]
    valid &= rows["field_goals_attempted"] > 0
    valid &= estimate_possessions(rows) > 0
    if "opponent_team_id" in rows:
        valid &= rows["team_id"] != rows["opponent_team_id"]
    if season is not None:
        valid &= rows["season"] == season
    if (~valid).any():
        logger.warning("Excluded %d invalid team boxscore rows", (~valid).sum())

    rows = rows.loc[valid].drop_duplicates().copy()
    rows["season"] = rows["season"].astype(int)
    if "game_id" in rows:
        has_id = rows["game_id"].notna()
        identified = rows.loc[has_id].drop_duplicates(["season", "game_id", "team_id"], keep="last")
        rows = pd.concat([identified, rows.loc[~has_id]], ignore_index=True)
    return rows.reset_index(drop=True)
