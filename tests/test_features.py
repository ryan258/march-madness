"""Tests for feature engineering modules."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.storage import save_parquet
from src.features import builder
from src.features.builder import build_features, save_feature_snapshot
from src.features.efficiency import compute_efficiency, compute_possessions
from src.features.momentum import compute_momentum
from src.features.strength_of_schedule import compute_strength_of_schedule
from src.features.upset_propensity import compute_upset_propensity


@pytest.fixture
def sample_boxscores():
    """Create sample team boxscore data."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame({
        "team_id": np.repeat(["team_a", "team_b", "team_c", "team_d"], n // 4),
        "season": [2023] * n,
        "game_date": pd.date_range("2023-01-01", periods=n // 4).tolist() * 4,
        "team_score": np.random.randint(55, 100, n),
        "opponent_team_score": np.random.randint(55, 100, n),
        "opponent_team_id": np.random.choice(["team_a", "team_b", "team_c", "team_d"], n),
        "field_goals_made": np.random.randint(18, 35, n),
        "field_goals_attempted": np.random.randint(50, 75, n),
        "three_point_field_goals_made": np.random.randint(3, 15, n),
        "free_throws_attempted": np.random.randint(10, 30, n),
        "offensive_rebounds": np.random.randint(5, 15, n),
        "turnovers": np.random.randint(8, 20, n),
        "team_conference": ["ACC"] * (n // 4) + ["ACC"] * (n // 4) + ["Big 12"] * (n // 4) + ["MVC"] * (n // 4),
    })


def test_compute_possessions(sample_boxscores):
    poss = compute_possessions(sample_boxscores)
    assert len(poss) == len(sample_boxscores)
    assert (poss > 0).all()


def test_compute_efficiency(sample_boxscores):
    result = compute_efficiency(sample_boxscores)
    assert "team_id" in result.columns
    assert "season" in result.columns
    assert "efficiency_ratio" in result.columns
    assert len(result) == 4  # 4 teams
    assert (result["efficiency_ratio"] > 0).all()


def test_compute_momentum(sample_boxscores):
    result = compute_momentum(sample_boxscores)
    assert "team_id" in result.columns
    assert "momentum" in result.columns
    assert len(result) == 4


def test_compute_sos(sample_boxscores):
    result = compute_strength_of_schedule(sample_boxscores)
    assert "team_id" in result.columns
    assert "sos" in result.columns
    assert len(result) == 4


def test_compute_upset_propensity(sample_boxscores):
    result = compute_upset_propensity(sample_boxscores)
    assert "team_id" in result.columns
    assert "upset_propensity" in result.columns
    assert len(result) == 4
    # Power conference teams (ACC, Big 12) should have 0 upset propensity
    acc_teams = result[result["team_id"].isin(["team_a", "team_b"])]
    assert (acc_teams["upset_propensity"] == 0.0).all()
    # MVC team should have non-zero upset propensity
    mvc_team = result[result["team_id"] == "team_d"]
    assert (mvc_team["upset_propensity"] > 0).all()


def test_build_features_uses_dated_inputs_per_season_and_keeps_last_good(tmp_path):
    config = SimpleNamespace(
        seasons=[2024, 2025], power_conferences=["ACC"],
        raw_data_path=tmp_path / "raw", processed_data_path=tmp_path / "processed",
        external_data_path=tmp_path / "external",
    )
    raw_path = config.raw_data_path / "team_boxscores.parquet"
    raw = pd.DataFrame({
        "season": [2024, 2024, 2025],
        "teamUid": ["s:40~l:41~t:1", "s:40~l:41~t:1", "s:40~l:41~t:1"],
        "teamLocation": ["UConn"] * 3,
        "gameDate": ["2024-03-01", "2024-03-17", "2025-03-01"],
        "teamScore": [80, 250, 60], "opponentTeamScore": [70, 60, 70],
        "FGA": 60, "OREB": 10, "totalTurnovers": 12, "FTA": 20,
    })
    save_parquet(raw, raw_path)
    for season, value in [(2024, 110), (2025, 120)]:
        ranked = pd.DataFrame({
            "team_name": ["Connecticut", "Connecticut"],
            "as_of": [f"{season}-03-10", f"{season}-04-10"],
            "adj_o": [value, 190], "adj_d": [100, 55],
        })
        save_parquet(ranked, config.external_data_path / f"barttorvik_{season}.parquet")

    features = build_features(config, allow_network=False).sort_values("season")
    assert features["team_id"].tolist() == ["1", "1"]
    assert features["momentum"].tolist() == [10, -10]
    assert features["adj_o"].tolist() == [110, 120]
    assert features["upset_propensity"].isna().all()
    assert (features["boxscore_last_game"] < features["feature_cutoff"]).all()
    assert (features["advanced_as_of"] < features["feature_cutoff"]).all()

    output_path = config.processed_data_path / "features.parquet"
    previous = output_path.read_bytes()
    save_parquet(raw[raw["season"] == 2024], raw_path)
    with pytest.raises(ValueError, match="No usable pre-cutoff boxscores for 2025"):
        build_features(config, allow_network=False)
    assert output_path.read_bytes() == previous


def test_subset_build_and_manual_import_preserve_prospective_features(tmp_path, monkeypatch):
    config = SimpleNamespace(
        seasons=[2025], power_conferences=[],
        raw_data_path=tmp_path / "raw", processed_data_path=tmp_path / "processed",
        external_data_path=tmp_path / "external",
    )
    path = config.processed_data_path / "features.parquet"
    future = pd.DataFrame({
        "season": [2027], "team_id": ["2"], "feature_cutoff": ["2027-03-14"],
        "boxscore_last_game": ["2027-03-01"], "efficiency_ratio": [1.03],
    })
    save_feature_snapshot(future, path)
    raw = pd.DataFrame({
        "season": [2025], "team_id": ["1"], "game_date": ["2025-03-01"],
        "team_score": [80], "opponent_team_score": [70], "FGA": [60], "OREB": [10],
        "turnovers": [12], "FTA": [20],
    })
    save_parquet(raw, config.raw_data_path / "team_boxscores.parquet")
    assert build_features(config, allow_network=False)["season"].tolist() == [2025]
    assert pd.read_parquet(path)["season"].tolist() == [2025, 2027]

    def unexpected_load(*args, **kwargs):
        pytest.fail("Matching subset should use the cache without loading raw data")

    monkeypatch.setattr(builder, "load_mbb_team_boxscores", unexpected_load)
    assert build_features(config, allow_network=False)["season"].tolist() == [2025]
    save_feature_snapshot(future.assign(efficiency_ratio=1.14), path)
    combined = pd.read_parquet(path).set_index("season")
    assert combined.index.tolist() == [2025, 2027]
    assert combined.loc[2027, "efficiency_ratio"] == 1.14


def test_intraday_feature_cutoff_is_rejected(tmp_path):
    config = SimpleNamespace(seasons=[2025], feature_cutoffs={2025: "2025-03-15T12:00:00Z"})
    with pytest.raises(ValueError, match="must be midnight UTC"):
        build_features(config, allow_network=False)
