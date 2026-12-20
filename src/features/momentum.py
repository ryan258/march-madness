"""Exponentially weighted last-10-game performance momentum."""

import numpy as np
import pandas as pd

from src.data.boxscores import select_boxscore_columns


def compute_momentum(
    team_boxscores: pd.DataFrame,
    n_games: int = 10,
    decay: float = 0.85,
) -> pd.DataFrame:
    """Compute exponentially weighted point differential over last N games.

    Most recent game gets highest weight: decay^0, decay^1, ..., decay^(N-1)

    Returns DataFrame with columns: team_id, season, momentum
    """
    if n_games < 1 or not 0 < decay <= 1:
        raise ValueError("Momentum requires a positive game count and decay in (0, 1]")

    df = select_boxscore_columns(team_boxscores)
    required = {"team_id", "season", "game_date", "team_score", "opponent_team_score"}
    if missing := required - set(df.columns):
        raise ValueError(f"Cannot compute momentum without: {', '.join(sorted(missing))}")
    df["_point_diff"] = pd.to_numeric(df["team_score"], errors="coerce") - pd.to_numeric(
        df["opponent_team_score"], errors="coerce",
    )
    df["game_date"] = pd.to_datetime(df["game_date"], format="mixed", utc=True, errors="coerce")
    df = df.dropna(subset=["game_date", "_point_diff"]).sort_values("game_date", kind="stable")

    # Compute weighted momentum per team per season
    results = []
    for (team, season), group in df.groupby(["team_id", "season"]):
        diffs = group["_point_diff"].values[-n_games:]  # last N games
        n = len(diffs)
        # Weights: most recent game = decay^0 = 1, oldest = decay^(n-1)
        weights = np.array([decay ** (n - 1 - i) for i in range(n)])
        weighted_avg = np.average(diffs, weights=weights)
        results.append({"team_id": team, "season": season, "momentum": weighted_avg})

    return pd.DataFrame(results, columns=["team_id", "season", "momentum"])
