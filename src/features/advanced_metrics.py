"""Advanced metrics from Barttorvik data."""

import numpy as np
import pandas as pd


def compute_advanced_metrics(barttorvik_df: pd.DataFrame) -> pd.DataFrame:
    """Compute advanced metrics from Barttorvik rankings.

    Passes through: adj_o, adj_d, adj_tempo, luck
    Computes: adj_o_rank, adj_d_rank, champion_viable

    Args:
        barttorvik_df: DataFrame with columns team_id, season, adj_o, adj_d, adj_tempo, luck

    Returns:
        DataFrame with columns:
            team_id, season, adj_o, adj_d, adj_tempo, luck, champion_viable
    """
    if barttorvik_df.empty:
        return pd.DataFrame()

    df = barttorvik_df.copy()

    # Ensure required columns exist
    required = {"team_id", "season", "adj_o", "adj_d"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for column in ("adj_o", "adj_d", "adj_tempo", "luck"):
        if column not in df:
            df[column] = np.nan
        values = pd.to_numeric(df[column], errors="coerce")
        valid = np.isfinite(values)
        if column != "luck":
            valid &= values > 0
        df[column] = values.where(valid)

    snapshot_keys = ["season"] + (["as_of"] if "as_of" in df else [])
    if "adj_o_rank" not in df:
        df["adj_o_rank"] = df.groupby(snapshot_keys)["adj_o"].rank(ascending=False, method="min")
    if "adj_d_rank" not in df:
        df["adj_d_rank"] = df.groupby(snapshot_keys)["adj_d"].rank(ascending=True, method="min")

    # Champion viable: top 20 in both offense and defense
    known = df["adj_o_rank"].notna() & df["adj_d_rank"].notna()
    df["champion_viable"] = ((df["adj_o_rank"] <= 20) & (df["adj_d_rank"] <= 20)).astype("boolean").where(known)

    output_cols = [
        "team_id", "season", "adj_o", "adj_d", "adj_tempo", "luck",
        "champion_viable",
    ]
    return df[output_cols]
