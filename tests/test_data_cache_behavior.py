"""Tests for season-aware cache refresh behavior."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import sdv_loader, tournament_scraper


class _DummyConfig:
    tournament_data_path = Path("/tmp")
    seasons = [2024, 2025]


def test_team_boxscores_fetches_only_missing_seasons(monkeypatch):
    cached = pd.DataFrame({
        "season": [2024, 2024],
        "team_id": ["1", "2"],
        "value": [10, 20],
    })
    fetched_2025 = pd.DataFrame({
        "season": [2025],
        "team_id": ["3"],
        "value": [30],
    })
    calls: list[int] = []
    saved: dict[str, pd.DataFrame] = {}

    monkeypatch.setattr(sdv_loader, "data_exists", lambda _: True)
    monkeypatch.setattr(sdv_loader, "load_parquet", lambda _: cached.copy())
    monkeypatch.setattr(
        sdv_loader,
        "_load_season_boxscores",
        lambda season: calls.append(season) or fetched_2025.copy(),
    )
    monkeypatch.setattr(
        sdv_loader,
        "save_parquet",
        lambda df, _: saved.setdefault("df", df.copy()),
    )

    result = sdv_loader.load_mbb_team_boxscores([2024, 2025], "ignored")

    assert calls == [2025]
    assert set(result["season"]) == {2024, 2025}
    assert "df" in saved
    assert set(saved["df"]["season"]) == {2024, 2025}


def test_team_boxscores_force_refresh_ignores_cache(monkeypatch):
    calls: list[int] = []

    monkeypatch.setattr(sdv_loader, "data_exists", lambda _: True)
    monkeypatch.setattr(
        sdv_loader,
        "load_parquet",
        lambda _: pd.DataFrame({"season": [2024], "team_id": ["1"]}),
    )
    monkeypatch.setattr(
        sdv_loader,
        "_load_season_boxscores",
        lambda season: calls.append(season)
        or pd.DataFrame({"season": [season], "team_id": [str(season)]}),
    )
    monkeypatch.setattr(sdv_loader, "save_parquet", lambda *_: None)

    result = sdv_loader.load_mbb_team_boxscores([2024, 2025], "ignored", force_refresh=True)

    assert calls == [2024, 2025]
    assert set(result["season"]) == {2024, 2025}


def test_tournament_results_fetches_only_missing_seasons(monkeypatch):
    cached = pd.DataFrame({
        "season": [2024],
        "game_id": ["g-2024-1"],
        "round": [1],
        "seed_1": [1],
        "team_1_id": [10],
        "team_1_name": ["A"],
        "score_1": [80],
        "seed_2": [16],
        "team_2_id": [11],
        "team_2_name": ["B"],
        "score_2": [60],
        "team_1_win": [1],
    })
    calls: list[int] = []
    saved: dict[str, pd.DataFrame] = {}

    monkeypatch.setattr(tournament_scraper, "data_exists", lambda _: True)
    monkeypatch.setattr(tournament_scraper, "load_parquet", lambda _: cached.copy())
    monkeypatch.setattr(tournament_scraper, "ESPNClient", lambda _: object())
    monkeypatch.setattr(
        tournament_scraper,
        "_scrape_season",
        lambda _client, season: calls.append(season)
        or [{
            "season": season,
            "game_id": f"g-{season}-1",
            "round": 1,
            "seed_1": 2,
            "team_1_id": 20,
            "team_1_name": "C",
            "score_1": 75,
            "seed_2": 15,
            "team_2_id": 21,
            "team_2_name": "D",
            "score_2": 65,
            "team_1_win": 1,
        }],
    )
    monkeypatch.setattr(
        tournament_scraper,
        "save_parquet",
        lambda df, _: saved.setdefault("df", df.copy()),
    )

    result = tournament_scraper.scrape_tournament_results(_DummyConfig(), seasons=[2024, 2025])

    assert calls == [2025]
    assert set(result["season"]) == {2024, 2025}
    assert "df" in saved
    assert set(saved["df"]["season"]) == {2024, 2025}
