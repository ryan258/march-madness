"""Targeted regressions for tournament-to-model and bracket correctness."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.__main__ import _snapshot_cutoffs, main
from src.config import Config
from src.demo import demo_tables
from src.model.bracket import BracketBuilder, BracketTeam, LeverageBracketBuilder
from src.model.dataset import DIFF_COLS, build_matchup_dataset, build_matchup_diffs
from src.model.predict import predict_matchup
from src.model.train import _tuning_folds


def test_expected_points_can_prefer_a_first_round_underdog(monkeypatch):
    pair_probabilities = {
        ("A", "B"): 0.51, ("C", "D"): 0.9, ("A", "C"): 0.4,
        ("A", "D"): 0.4, ("B", "C"): 0.99, ("B", "D"): 0.99,
    }

    def predict(_, first, second):
        return pair_probabilities[first["name"], second["name"]]

    monkeypatch.setattr("src.model.bracket.predict_matchup", predict)
    teams = [BracketTeam(name, name, 1, {"name": name}) for name in "ABCD"]
    builder = BracketBuilder(None)
    picks = builder.build_bracket(teams)

    assert [pick["winner_id"] for pick in picks] == ["B", "C", "B"]
    assert [pick["slot"] for pick in picks] == ["R1G1", "R1G2", "R2G1"]
    assert sum(pick["ev"] for pick in picks) == pytest.approx(23.602)
    assert picks[-1]["win_prob"] == pytest.approx(0.99)
    assert picks[-1]["advance_prob"] == pytest.approx(0.49 * 0.99)
    chances = builder.advancement_probabilities(teams)
    assert sum(rounds[2] for rounds in chances.values()) == pytest.approx(1)
    assert builder.build_bracket(teams) == picks


def test_pool_upset_rule_preserves_expected_points(monkeypatch):
    monkeypatch.setattr("src.model.bracket.predict_matchup", lambda *args: 0.53)
    favorite = BracketTeam("5", "Five", 5, {"luck": -6}, {1: 95})
    underdog = BracketTeam("12", "Twelve", 12, {}, {1: 5})
    builder = LeverageBracketBuilder(None)
    pick = builder.build_bracket([favorite, underdog])[0]
    assert pick["winner_id"] == "12"
    assert pick["pick_reason"] == "12-over-5 rule"
    assert pick["ev"] == pytest.approx(4.7)
    assert pick["strategy_score"] == pytest.approx(0.9 * 4.7 + 0.1 * pick["pool_ev"])


def test_prediction_is_complementary_and_handles_missing_diffs():
    class AsymmetricModel:
        n_features_in_ = len(DIFF_COLS)

        def predict_proba(self, values):
            probability = 0.6 - 0.01 * values[:, DIFF_COLS.index("seed_diff")]
            return np.column_stack((1 - probability, probability))

    assert build_matchup_diffs({"adj_o": float("inf")}, {"adj_o": 110})["adj_o_diff"] == 0
    first, second = {"seed": 1}, {"seed": 16}
    model = AsymmetricModel()
    assert predict_matchup(model, first, second) == pytest.approx(0.65)
    assert predict_matchup(model, second, first) == pytest.approx(0.35)


def test_dataset_checks_keys_and_keeps_mirrors_together():
    _, features, results = demo_tables()
    season = int(results["season"].min())
    features = features.loc[features["season"].eq(season)]
    results = results.loc[results["season"].eq(season)].assign(walkover="False")
    dataset = build_matchup_dataset(results, features, require_complete=True)
    assert len(dataset) == 126
    for train, test in _tuning_folds(dataset, 5):
        assert not set(dataset.iloc[train]["game_id"]) & set(dataset.iloc[test]["game_id"])
    with pytest.raises(ValueError, match="duplicate team IDs"):
        build_matchup_dataset(results, pd.concat([features, features.iloc[:1]]))
    with pytest.raises(ValueError, match="whole numbers"):
        build_matchup_dataset(results.assign(round=1.5), features)


def test_offline_demo_builds_dated_model_and_reports_only_held_out_games(tmp_path):
    source = tmp_path / "config.yaml"
    source.write_bytes(Path("config.yaml").read_bytes())
    assert main(["--config", str(source), "demo"]) == 0
    config_path = tmp_path / "data" / "demo" / "config.yaml"
    config = Config.load(config_path)
    model_path = config.models_path / "bracket_model.joblib"
    sidecar = json.loads(model_path.with_suffix(".joblib.json").read_text())
    model = joblib.load(model_path)

    assert sidecar["model_sha256"] == hashlib.sha256(model_path.read_bytes()).hexdigest()
    assert sidecar["feature_columns"] == DIFF_COLS
    assert model.march_madness_manifest_["evaluation"] == sidecar["evaluation"]
    assert sidecar["evaluation"]["method"] == "walk_forward"
    assert sidecar["evaluation"]["n_games"] == 126
    assert "Main draw" in sidecar["evaluation"]["bracket_scope"]
    assert sidecar["tournament_sources"] == ["Synthetic offline example"]
    for season in sidecar["evaluation"]["per_season"]:
        assert season["n_games"] == 63
        assert max(season["training_seasons"]) < season["season"]
        assert 0 <= season["bracket_points"] <= 1920
        assert 0 <= season["baseline_bracket_points"] <= 1920
    assert main(["--config", str(config_path), "status"]) == 0

    _, features, results = demo_tables()
    with pytest.raises(ValueError, match="earlier last boxscore"):
        _snapshot_cutoffs(features.assign(boxscore_last_game=features["feature_cutoff"]), results)
    with pytest.raises(ValueError, match="Advanced features need valid snapshot dates"):
        _snapshot_cutoffs(features.assign(advanced_as_of="unknown"), results, demo_mode=True)


def test_manual_import_preserves_features_for_the_next_season(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(Path("config.yaml").read_text() + "\ndemo_mode: true\n")
    config = Config.load(config_path)
    _, features, results = demo_tables()
    features_path = tmp_path / "incoming_features.parquet"
    results_path = tmp_path / "incoming_results.parquet"
    features.to_parquet(features_path, index=False)
    results.to_parquet(results_path, index=False)
    output_path = config.processed_data_path / "features.parquet"
    output_path.parent.mkdir(parents=True)
    features.loc[features["season"].eq(2025)].to_parquet(output_path, index=False)

    assert main([
        "--config", str(config_path), "prepare", "--seasons", "2023", "2024",
        "--features", str(features_path), "--results", str(results_path),
    ]) == 0
    assert set(pd.read_parquet(output_path)["season"]) == {2023, 2024, 2025}
    completed = pd.read_parquet(config.tournament_data_path / "tournament_results.parquet")
    assert set(completed["season"]) == {2023, 2024}
