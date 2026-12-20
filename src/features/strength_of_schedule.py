"""Strength of schedule: average point differential weighted by opponent quality."""

import pandas as pd

from src.data.boxscores import select_boxscore_columns


def compute_strength_of_schedule(team_boxscores: pd.DataFrame) -> pd.DataFrame:
    """Compute SOS as avg point differential weighted by opponent win percentage.

    Returns DataFrame with columns: team_id, season, sos
    """
    df = select_boxscore_columns(team_boxscores)
    required = {"team_id", "season", "team_score", "opponent_team_score"}
    if missing := required - set(df.columns):
        raise ValueError(f"Cannot compute strength of schedule without: {', '.join(sorted(missing))}")

    # Compute each team's win percentage per season
    df["_point_diff"] = pd.to_numeric(df["team_score"], errors="coerce") - pd.to_numeric(
        df["opponent_team_score"], errors="coerce",
    )
    df["_win"] = (df["_point_diff"] > 0).where(df["_point_diff"].notna())

    team_win_pct = (
        df.groupby(["team_id", "season"])["_win"]
        .mean()
        .reset_index()
        .rename(columns={"_win": "_opp_win_pct", "team_id": "_opp_id"})
    )

    # Join opponent win percentage
    if "opponent_team_id" in df:
        df = df.merge(
            team_win_pct,
            left_on=["opponent_team_id", "season"],
            right_on=["_opp_id", "season"],
            how="left",
        )
        df["_opp_win_pct"] = df["_opp_win_pct"].fillna(0.5)
    else:
        df["_opp_win_pct"] = 0.5

    # Weighted point differential
    df["_weighted_diff"] = df["_point_diff"] * df["_opp_win_pct"]

    result = (
        df.groupby(["team_id", "season"])
        .agg(sos=("_weighted_diff", "mean"))
        .reset_index()
    )

    return result[["team_id", "season", "sos"]]
