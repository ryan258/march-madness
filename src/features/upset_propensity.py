"""Upset propensity metric for mid-major teams."""

import pandas as pd

from src.data.boxscores import POSSESSION_COLUMNS, select_boxscore_columns
from src.features.efficiency import compute_possessions


POWER_CONFERENCES = {"ACC", "Big 12", "Big East", "Big Ten", "Pac-12", "SEC", "AAC"}


def compute_upset_propensity(
    team_boxscores: pd.DataFrame,
    power_conferences: set[str] | None = None,
) -> pd.DataFrame:
    """Compute upset propensity: eFG% * (1 - turnover_rate) for mid-majors.

    eFG% = (FGM + 0.5 * 3PM) / FGA
    Turnover rate = TO / possessions

    Power conference teams get a score of 0.

    Returns DataFrame with columns: team_id, season, upset_propensity
    """
    if power_conferences is None:
        power_conferences = POWER_CONFERENCES

    df = select_boxscore_columns(team_boxscores)
    group_cols = ["team_id", "season"]
    if missing := set(group_cols) - set(df.columns):
        raise ValueError(f"Cannot compute upset propensity without: {', '.join(sorted(missing))}")

    stats = {"field_goals_made", "three_point_field_goals_made", *POSSESSION_COLUMNS}
    if not stats.issubset(df.columns) or "team_conference" not in df:
        return df[group_cols].drop_duplicates().assign(upset_propensity=float("nan"))

    fgm = pd.to_numeric(df["field_goals_made"], errors="coerce")
    fga = pd.to_numeric(df["field_goals_attempted"], errors="coerce")
    fg3m = pd.to_numeric(df["three_point_field_goals_made"], errors="coerce")
    turnovers = pd.to_numeric(df["turnovers"], errors="coerce")
    efg_pct = (fgm + 0.5 * fg3m) / fga.clip(lower=1)
    turnover_rate = (turnovers / compute_possessions(df).clip(lower=1)).clip(0, 1)
    df["upset_propensity"] = efg_pct * (1 - turnover_rate)

    # Aggregate per team per season
    df["team_conference"] = df["team_conference"].astype("string").str.strip().str.casefold().replace("", pd.NA)
    result = df.groupby(group_cols, as_index=False).agg(
        upset_propensity=("upset_propensity", "mean"),
        conference=("team_conference", lambda names: names.mode().get(0)),
    )
    power_names = {name.strip().casefold() for name in power_conferences}
    result.loc[result["conference"].isna(), "upset_propensity"] = float("nan")
    result.loc[result["conference"].isin(power_names), "upset_propensity"] = 0.0
    return result[["team_id", "season", "upset_propensity"]]
