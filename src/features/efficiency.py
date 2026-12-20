"""Adjusted offensive/defensive efficiency ratio."""

import pandas as pd

from src.data.boxscores import POSSESSION_COLUMNS, estimate_possessions, select_boxscore_columns


def compute_possessions(df: pd.DataFrame) -> pd.Series:
    """Estimate possessions: FGA - OREB + TO + 0.475 * FTA."""
    rows = select_boxscore_columns(df)
    missing = set(POSSESSION_COLUMNS) - set(rows.columns)
    if missing:
        raise ValueError(f"Cannot estimate possessions without: {', '.join(sorted(missing))}")
    for column in POSSESSION_COLUMNS:
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
    return estimate_possessions(rows)


def compute_efficiency(team_boxscores: pd.DataFrame) -> pd.DataFrame:
    """Compute efficiency ratio per team per season.

    Efficiency Ratio = Offensive Efficiency / Defensive Efficiency
    Offensive Efficiency = Points scored / Possessions * 100
    Defensive Efficiency = Points allowed / Possessions * 100

    Returns DataFrame with columns: team_id, season, efficiency_ratio,
        off_efficiency, def_efficiency
    """
    df = select_boxscore_columns(team_boxscores)
    required = {"team_id", "season", "team_score", "opponent_team_score"}
    if missing := required - set(df.columns):
        raise ValueError(f"Cannot compute efficiency without: {', '.join(sorted(missing))}")

    possessions = compute_possessions(df).clip(lower=1)
    df["_off_eff"] = pd.to_numeric(df["team_score"], errors="coerce") / possessions * 100
    df["_def_eff"] = pd.to_numeric(df["opponent_team_score"], errors="coerce") / possessions * 100

    # Aggregate per team per season
    result = (
        df.groupby(["team_id", "season"])
        .agg(off_efficiency=("_off_eff", "mean"), def_efficiency=("_def_eff", "mean"))
        .reset_index()
    )
    # Efficiency ratio (higher is better: good offense, good defense)
    result["def_efficiency"] = result["def_efficiency"].clip(lower=1)
    result["efficiency_ratio"] = result["off_efficiency"] / result["def_efficiency"]

    return result[["team_id", "season", "efficiency_ratio", "off_efficiency", "def_efficiency"]]
