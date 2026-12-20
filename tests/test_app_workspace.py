"""Offline app regressions for field preparation, ownership and saved brackets."""

import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.linear_model import LogisticRegression
from streamlit.testing.v1 import AppTest

from src.app.streamlit_app import _overlay_rankings
from src.app.workspace import field_path, load_run, picks_csv, team_labels
from src.data.public_picks import PublicPicksLoader, field_pick_percentages
from src.data.tournament_field import load_tournament_field
from src.model.dataset import DIFF_COLS

ROOT = Path(__file__).resolve().parents[1]
REGION_SEEDS = [1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15]


@pytest.fixture
def field_rows():
    return pd.DataFrame([
        {
            "season": 2025, "slot": index + 1, "region": f"Region {index // 16 + 1}",
            "team_id": f"{index + 1:03d}", "team_name": f"School {index + 1}",
            "seed": REGION_SEEDS[index % 16],
        }
        for index in range(64)
    ])


def test_public_picks_upload_fills_games_and_preserves_supplied_values(field_rows):
    file = io.BytesIO(b"team_id,round_1,round_6\n001,98,23\n002,,\n")
    public = PublicPicksLoader.load_from_csv(file)
    teams = list(field_rows[["team_id", "team_name", "seed"]].itertuples(index=False, name=None))

    percentages, supplied = field_pick_percentages(teams, public)

    assert percentages["001"][1] == 98
    assert percentages["001"][6] == 23
    assert percentages["002"][1] == pytest.approx(2)
    assert supplied["001"] == {1, 6}
    assert supplied["002"] == set()
    for round_num in range(1, 7):
        width = 2 ** round_num
        for start in range(0, len(teams), width):
            block = teams[start:start + width]
            assert sum(percentages[team_id][round_num] for team_id, _, _ in block) == pytest.approx(100)
    for rounds in percentages.values():
        assert set(rounds) == set(range(1, 7))
        assert all(rounds[r + 1] <= rounds[r] + 1e-9 for r in range(1, 6))


def test_public_picks_rejects_invalid_round_values_and_game_total(field_rows):
    with pytest.raises(ValueError, match="needs a number from 0 to 100"):
        PublicPicksLoader.load_from_csv(io.BytesIO(b"team_id,round_1\n001,inf\n"))

    public = PublicPicksLoader.load_from_csv(io.BytesIO(b"team_id,round_1\n001,60\n002,60\n"))
    teams = list(field_rows[["team_id", "team_name", "seed"]].itertuples(index=False, name=None))
    with pytest.raises(ValueError, match="round 1, game 1"):
        field_pick_percentages(teams, public)


def test_rankings_overlay_uses_the_latest_eligible_snapshot(field_rows):
    features = field_rows[["team_id", "team_name", "season"]].assign(adj_o=101, adj_tempo=70.0)
    labels = team_labels(features, field_rows)
    rankings = pd.DataFrame({
        "team_id": ["001", "001", "001"],
        "season": [2025, 2025, 2025],
        "as_of": ["2025-03-14", "2025-03-17", "2025-03-18"],
        "adj_o": [105.5, 109.5, 113.5],
        "adj_d": [90.0, 90.0, 90.0],
    })
    output, matched, as_of = _overlay_rankings(
        rankings, features, labels, 2025, "2025-03-18T00:00:00Z",
    )
    assert matched == 1
    assert as_of == "2025-03-17T00:00:00+00:00"
    assert output.iloc[0]["adj_o"] == 109.5
    assert output.iloc[0]["adj_tempo"] == 70.0
    assert output.iloc[1]["adj_o"] == 101


def test_generate_save_and_reopen_bracket_without_network(tmp_path, monkeypatch, field_rows):
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    config["seasons"] = [2025]
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    monkeypatch.setenv("MARCH_MADNESS_CONFIG", str(config_path))

    paths = config["paths"]
    pending = field_rows.iloc[[1]].assign(team_id="065", team_name="Play-in School")
    field = pd.concat([field_rows, pending], ignore_index=True)
    local_field_path = field_path(tmp_path / paths.get("fields", "data/fields"), 2025)
    local_field_path.parent.mkdir(parents=True)
    field.to_csv(local_field_path, index=False)
    assert len(load_tournament_field(local_field_path, 2025)) == 65

    features = field[["team_id", "season", "team_name"]].assign(
        feature_cutoff="2025-03-18T00:00:00+00:00",
        efficiency_ratio=1.0, adj_tempo=70.0,
    )
    feature_path = tmp_path / paths["processed_data"] / "features.parquet"
    feature_path.parent.mkdir(parents=True)
    features.to_parquet(feature_path, index=False)

    model_path = tmp_path / paths["models"] / "bracket_model.joblib"
    model_path.parent.mkdir(parents=True)
    matrix = np.zeros((4, len(DIFF_COLS)))
    matrix[:, DIFF_COLS.index("seed_diff")] = [-10, -5, 5, 10]
    model = LogisticRegression().fit(matrix, [1, 1, 0, 0])
    model.march_madness_manifest_ = {
        "model_type": "logistic",
        "feature_columns": DIFF_COLS,
        "training_seasons": [2024],
        "evaluation": {
            "aggregate": {"accuracy": 0.75}, "baseline": {"accuracy": 0.5},
            "calibration": [{"predicted": 0.45, "observed": 0.5}, {"predicted": 0.65, "observed": 0.7}],
        },
    }
    joblib.dump(model, model_path)
    stale = {**model.march_madness_manifest_, "model_sha256": "stale", "training_seasons": [2025]}
    model_path.with_suffix(".joblib.json").write_text(json.dumps(stale))

    app_path = ROOT / "src/app/streamlit_app.py"
    app = AppTest.from_file(str(app_path), default_timeout=20).run()
    assert not app.exception
    assert any("training record embedded" in warning.value for warning in app.warning)
    assert not any("in-sample" in warning.value for warning in app.warning)
    app.text_input(key="team_search").input("[").run()
    assert not app.exception
    app.button(key="generate_pure").click().run()
    assert not app.exception
    assert not app.error
    runs = tmp_path / paths.get("runs", "data/runs")
    [saved] = runs.glob("*.json")
    record = load_run(saved)
    assert len(record["picks"]) == 63
    assert len(record["play_ins"]) == 1
    assert record["picks"][0]["team_1_id"] == "001"
    assert record["picks"][0]["team_2_id"] in {"002", "065"}
    assert record["provenance"]["feature_cutoff"] == "2025-03-18T00:00:00+00:00"
    assert len(record["provenance"]["model_sha256"]) == 64
    export = pd.read_csv(io.StringIO(picks_csv(record)), dtype={"team_1_id": "string"})
    assert len(export) == 64
    assert export.iloc[0]["type"] == "Play-in projection"
    assert export.iloc[1]["team_1_id"] == "001"

    app.button(key="generate_pool").click().run()
    assert not app.exception
    assert not app.error
    assert len(list(runs.glob("*.json"))) == 2
    restarted = AppTest.from_file(str(app_path), default_timeout=20).run()
    archive = next(widget for widget in restarted.selectbox if widget.label == "Open a saved bracket")
    archive.select(saved).run()
    assert not restarted.exception
    assert any(metric.label == "Champion pick" for metric in restarted.metric)
