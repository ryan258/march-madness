"""Tests for shared matchup diff generation."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model.dataset import DIFF_COLS, build_matchup_dataset, build_matchup_diffs


def test_build_matchup_diffs_matches_dataset_construction():
    tournament = pd.DataFrame({
        "season": [2024],
        "round": [1],
        "seed_1": [3],
        "team_1_id": ["A"],
        "team_1_name": ["Team A"],
        "score_1": [70],
        "seed_2": [11],
        "team_2_id": ["B"],
        "team_2_name": ["Team B"],
        "score_2": [66],
        "team_1_win": [1],
    })
    features = pd.DataFrame({
        "team_id": ["A", "B"],
        "season": [2024, 2024],
        "efficiency_ratio": [1.12, 1.03],
        "off_efficiency": [112.0, 107.0],
        "def_efficiency": [96.0, 92.0],
        "momentum": [4.0, 1.0],
        "sos": [2.0, -1.0],
        "upset_propensity": [0.10, 0.30],
        "adj_o": [116.0, 109.0],
        "adj_d": [95.0, 93.0],
        "adj_tempo": [69.0, 67.0],
        "luck": [1.2, -0.4],
    })

    dataset = build_matchup_dataset(tournament, features)
    assert not dataset.empty

    t1 = features.loc[features["team_id"] == "A"].iloc[0].to_dict()
    t2 = features.loc[features["team_id"] == "B"].iloc[0].to_dict()
    diffs = build_matchup_diffs(t1, t2, seed_1=3, seed_2=11)

    first_row = dataset.iloc[0]
    for col in DIFF_COLS:
        assert first_row[col] == diffs[col]

    # Defensive metrics are lower-is-better but intentionally retained as team_1 - team_2.
    assert diffs["def_efficiency_diff"] == 4.0
    assert diffs["adj_d_diff"] == 2.0
