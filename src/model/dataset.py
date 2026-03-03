"""Build symmetry-augmented matchup pairs for training."""

from collections.abc import Mapping

import pandas as pd


FEATURE_DIFF_SPECS = [
    ("efficiency_ratio", "efficiency_diff"),
    ("off_efficiency", "off_efficiency_diff"),
    ("def_efficiency", "def_efficiency_diff"),
    ("momentum", "momentum_diff"),
    ("sos", "sos_diff"),
    ("upset_propensity", "upset_diff"),
    ("adj_o", "adj_o_diff"),
    ("adj_d", "adj_d_diff"),
    ("adj_tempo", "adj_tempo_diff"),
    ("luck", "luck_diff"),
]

FEATURE_COLS = [feature for feature, _ in FEATURE_DIFF_SPECS]

DIFF_COLS = [
    "efficiency_diff", "off_efficiency_diff", "def_efficiency_diff",
    "momentum_diff", "sos_diff", "upset_diff", "seed_diff",
    "adj_o_diff", "adj_d_diff", "adj_tempo_diff", "luck_diff",
]


def build_matchup_diffs(
    team_1_features: Mapping[str, object],
    team_2_features: Mapping[str, object],
    seed_1: object = 8,
    seed_2: object = 8,
) -> dict[str, float]:
    """Build a DIFF_COLS-compatible feature delta dict for one matchup."""
    diffs: dict[str, float] = {}
    for feature_name, diff_name in FEATURE_DIFF_SPECS:
        diffs[diff_name] = _to_float(team_1_features.get(feature_name, 0)) - _to_float(
            team_2_features.get(feature_name, 0)
        )

    # Defensive efficiency metrics are "lower is better", but we keep team_1 - team_2
    # for backward compatibility with existing trained models and coefficients.
    diffs["seed_diff"] = _to_float(seed_1, default=8.0) - _to_float(seed_2, default=8.0)
    return diffs


def _to_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def build_matchup_dataset(
    tournament_results: pd.DataFrame,
    features: pd.DataFrame,
) -> pd.DataFrame:
    """Build training dataset from tournament results and features.

    Joins tournament results with features, computes feature deltas,
    and applies symmetry augmentation (each game appears twice with
    teams swapped to remove positional bias).

    Returns DataFrame with diff features and target column 'team_1_win'.
    """
    if tournament_results.empty or features.empty:
        return pd.DataFrame()

    # Ensure consistent types for merging
    features = features.copy()
    features["team_id"] = features["team_id"].astype(str)

    # Use only feature columns that exist in the data
    available_feat_cols = [c for c in FEATURE_COLS if c in features.columns]

    results = tournament_results.copy()
    results["team_1_id"] = results["team_1_id"].astype(str)
    results["team_2_id"] = results["team_2_id"].astype(str)

    # Merge features for team 1
    t1_features = features.rename(
        columns={col: f"{col}_1" for col in available_feat_cols}
    )
    merged = results.merge(
        t1_features[["team_id", "season"] + [f"{c}_1" for c in available_feat_cols]],
        left_on=["team_1_id", "season"],
        right_on=["team_id", "season"],
        how="inner",
    ).drop(columns=["team_id"])

    # Merge features for team 2
    t2_features = features.rename(
        columns={col: f"{col}_2" for col in available_feat_cols}
    )
    merged = merged.merge(
        t2_features[["team_id", "season"] + [f"{c}_2" for c in available_feat_cols]],
        left_on=["team_2_id", "season"],
        right_on=["team_id", "season"],
        how="inner",
    ).drop(columns=["team_id"])

    if merged.empty:
        return pd.DataFrame()

    # Compute feature deltas (team_1 - team_2) from one shared definition.
    for feature_name, diff_name in FEATURE_DIFF_SPECS:
        merged[diff_name] = merged.get(f"{feature_name}_1", 0) - merged.get(
            f"{feature_name}_2", 0
        )
    merged["seed_diff"] = merged.get("seed_1", 8) - merged.get("seed_2", 8)

    # Use only diff columns that were actually computed
    available_diff_cols = [c for c in DIFF_COLS if c in merged.columns]

    # Symmetry augmentation: swap teams
    swapped = merged.copy()
    # Swap the diff signs
    for col in available_diff_cols:
        swapped[col] = -swapped[col]
    swapped["team_1_win"] = 1 - swapped["team_1_win"]

    # Combine original and swapped
    dataset = pd.concat([merged, swapped], ignore_index=True)

    return dataset[available_diff_cols + ["team_1_win", "season", "round"]]
