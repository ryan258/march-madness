"""Tests for season-aware cache refresh behavior."""

import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import sdv_loader, tournament_scraper
from src.data.boxscores import normalize_boxscores
from src.data.storage import save_parquet
from src.data.tournament_field import (
    TournamentDataError,
    load_tournament_field,
    tournament_field_from_results,
    validate_tournament_results,
)


class _DummyConfig:
    tournament_data_path = Path("/tmp")
    seasons = [2024, 2025]


def _boxscores(season, team_ids):
    return normalize_boxscores(pd.DataFrame({
        "season": season, "team_id": team_ids, "game_date": f"{season}-02-15",
        "team_score": 75, "opponent_team_score": 65, "field_goals_attempted": 60,
        "offensive_rebounds": 10, "turnovers": 11, "free_throws_attempted": 22,
    }))


def test_team_boxscores_fetches_only_missing_seasons(monkeypatch):
    cached = _boxscores(2024, ["1", "2"])
    fetched_2025 = _boxscores(2025, ["3"])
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
        lambda _: _boxscores(2024, ["1"]),
    )
    monkeypatch.setattr(
        sdv_loader,
        "_load_season_boxscores",
        lambda season: calls.append(season)
        or _boxscores(season, ["1"]),
    )
    monkeypatch.setattr(sdv_loader, "save_parquet", lambda *_: None)

    result = sdv_loader.load_mbb_team_boxscores([2024, 2025], "ignored", force_refresh=True)

    assert calls == [2024, 2025]
    assert set(result["season"]) == {2024, 2025}


def test_team_boxscores_retains_last_good_refresh_and_skips_network(monkeypatch, tmp_path):
    raw_path = tmp_path / "team_boxscores.parquet"
    original = pd.concat([_boxscores(2024, ["1", "2"]), _boxscores(2025, ["3"])])
    save_parquet(original, raw_path)
    calls = []

    def partial_refresh(season):
        calls.append(season)
        return _boxscores(season, ["1"])

    monkeypatch.setattr(sdv_loader, "_load_season_boxscores", partial_refresh)
    result = sdv_loader.load_mbb_team_boxscores([2024], tmp_path, force_refresh=True)
    assert list(result["team_id"]) == ["1", "2"]
    assert raw_path.is_file()
    assert list(pd.read_parquet(raw_path)["season"]) == [2024, 2024, 2025]

    result = sdv_loader.load_mbb_team_boxscores([2025, 2026], tmp_path, allow_network=False)
    assert list(result["season"]) == [2025]
    assert calls == [2024]


def test_team_boxscore_fallback_uses_documented_release_and_timeout(monkeypatch):
    expected = _boxscores(2025, ["3"])
    captured = []

    def get(url, *, timeout):
        captured.append((url, timeout))
        return SimpleNamespace(content=expected.to_parquet(), raise_for_status=lambda: None)

    monkeypatch.setattr(sdv_loader.requests, "get", get)
    pd.testing.assert_frame_equal(sdv_loader._fallback_download(2025, "team_boxscore"), expected)
    assert captured == [(
        f"{sdv_loader.SDV_GITHUB_BASE}/espn_mens_college_basketball_team_boxscores/team_box_2025.parquet",
        30,
    )]


def _tournament_results(season: int) -> pd.DataFrame:
    seed_order = (1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15)
    teams = [(f"{region}-{seed}", seed) for region in ("East", "West", "South", "Midwest") for seed in seed_order]
    records = []
    for round_num in range(1, 7):
        winners = []
        for first, second in zip(teams[::2], teams[1::2]):
            first_won = first[1] <= second[1]
            winners.append(first if first_won else second)
            records.append({
                "season": season,
                "game_id": f"{season}-{len(records) + 1}",
                "round": round_num,
                "seed_1": first[1],
                "team_1_id": first[0],
                "team_1_name": f"Team {first[0]}",
                "score_1": 80 if first_won else 60,
                "seed_2": second[1],
                "team_2_id": second[0],
                "team_2_name": f"Team {second[0]}",
                "score_2": 60 if first_won else 80,
                "team_1_win": int(first_won),
                "region": first[0].split("-")[0] if round_num <= 4 else None,
            })
        teams = winners
    return pd.DataFrame(records)


def test_tournament_results_fetches_only_missing_seasons(monkeypatch):
    cached = _tournament_results(2024)
    calls: list[int] = []
    saved: dict[str, pd.DataFrame] = {}

    monkeypatch.setattr(tournament_scraper, "data_exists", lambda _: True)
    monkeypatch.setattr(tournament_scraper, "load_parquet", lambda _: cached.copy())
    monkeypatch.setattr(tournament_scraper, "ESPNClient", lambda _: object())
    monkeypatch.setattr(
        tournament_scraper,
        "_scrape_season",
        lambda _client, season: calls.append(season) or _tournament_results(season).to_dict("records"),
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


def test_tournament_refresh_preserves_invalid_original_and_valid_unrequested_season(monkeypatch, tmp_path):
    cache_path = tmp_path / "tournament_results.parquet"
    original = b"original cache"
    cache_path.write_bytes(original)
    valid = _tournament_results(2024)
    bad = _tournament_results(2025).assign(round=0)
    monkeypatch.setattr(tournament_scraper, "load_parquet", lambda _: pd.concat([valid, bad], ignore_index=True))
    monkeypatch.setattr(tournament_scraper, "ESPNClient", lambda _: object())
    monkeypatch.setattr(
        tournament_scraper, "_scrape_season",
        lambda _client, season: _tournament_results(season).to_dict("records"),
    )
    published = []
    monkeypatch.setattr(tournament_scraper, "save_parquet", lambda results, _: published.append(results))
    config = _DummyConfig()
    config.tournament_data_path = tmp_path

    selected = tournament_scraper.scrape_tournament_results(config, [2025], force_refresh=True)

    assert selected["season"].unique().tolist() == [2025]
    assert published[0].groupby("season").size().to_dict() == {2024: 63, 2025: 63}
    backup, = tmp_path.glob("tournament_results.invalid.*.parquet")
    assert backup.read_bytes() == original


def test_partial_refresh_retains_last_good_cache(monkeypatch, tmp_path):
    cache_path = tmp_path / "tournament_results.parquet"
    cache_path.write_bytes(b"last good")
    monkeypatch.setattr(tournament_scraper, "load_parquet", lambda _: _tournament_results(2025))
    monkeypatch.setattr(tournament_scraper, "ESPNClient", lambda _: object())
    monkeypatch.setattr(
        tournament_scraper, "_scrape_season",
        lambda _client, season: _tournament_results(season).iloc[:10].to_dict("records"),
    )
    config = _DummyConfig()
    config.tournament_data_path = tmp_path

    with pytest.raises(TournamentDataError, match="complete tournament"):
        tournament_scraper.scrape_tournament_results(config, [2025], force_refresh=True)

    assert cache_path.read_bytes() == b"last good"
    assert not list(tmp_path.glob("*.invalid.*"))


def test_validated_result_import_merges_without_losing_other_seasons(tmp_path):
    path = tmp_path / "tournament_results.parquet"
    bad_cache = pd.concat([_tournament_results(2024), _tournament_results(2025).assign(round=0)])
    save_parquet(bad_cache, path)
    original = path.read_bytes()

    tournament_scraper.save_validated_tournament_results(_tournament_results(2025), path)

    result = tournament_scraper.load_validated_tournament_results(path)
    assert result.groupby("season").size().to_dict() == {2024: 63, 2025: 63}
    backup, = tmp_path.glob("tournament_results.invalid.*.parquet")
    assert backup.read_bytes() == original
    with pytest.raises(TournamentDataError, match="complete tournament"):
        tournament_scraper.save_validated_tournament_results(_tournament_results(2025).iloc[:10], path)
    assert tournament_scraper.load_validated_tournament_results(path).equals(result)


def test_historical_field_reconstructs_matchups_and_walkover():
    results = _tournament_results(2025)
    results["walkover"] = False
    results.loc[0, ["walkover", "score_1", "score_2"]] = [True, 0, 0]
    shuffled = results.sample(frac=1, random_state=40)
    field = tournament_field_from_results(shuffled, 2025)

    assert field["slot"].tolist() == list(range(1, 65))
    assert list(zip(field["seed"][::2], field["seed"][1::2]))[:2] == [(1, 16), (8, 9)]
    assert len(field["region"].unique()) == 4
    assert validate_tournament_results(results)["walkover"].sum() == 1

    results.loc[32, "team_1_id"] = "unrelated-team"
    with pytest.raises(TournamentDataError, match="advancing teams"):
        validate_tournament_results(results)


def test_field_csv_accepts_expansion_slots_and_rejects_duplicate_teams():
    field = tournament_field_from_results(_tournament_results(2027), 2027)
    candidates = field.iloc[:12].copy()
    candidates["team_id"] += "-opening"
    pending = pd.concat([field, candidates], ignore_index=True)
    read = load_tournament_field(BytesIO(pending.to_csv(index=False).encode()), 2027)
    assert len(read) == 76
    assert read["slot"].duplicated().sum() == 12

    pending.loc[len(pending) - 1, "team_id"] = field.iloc[0]["team_id"]
    with pytest.raises(TournamentDataError, match="duplicate team ID"):
        load_tournament_field(BytesIO(pending.to_csv(index=False).encode()), 2027)


def test_parser_accepts_only_verified_tournament_results():
    competitors = [
        {"homeAway": "home", "team": {"id": "1", "displayName": "Alpha"}, "curatedRank": {"current": 1},
         "score": "80", "winner": True},
        {"homeAway": "away", "team": {"id": "2", "displayName": "Beta"}, "curatedRank": {"current": 16},
         "score": "60", "winner": False},
    ]
    event = {
        "id": "game-1",
        "date": "2025-03-21T18:00Z",
        "season": {"year": 2025},
        "status": {"type": {"completed": True}},
        "competitions": [{
            "competitors": competitors,
            "notes": [{"headline": "NCAA Men's Basketball Championship - Midwest Region - 1st Round"}],
        }],
    }
    parsed = tournament_scraper._parse_tournament_game(event, 2025)
    assert parsed["round"] == 1
    assert parsed["region"] == "Midwest"
    assert parsed["game_date"] == "2025-03-21T18:00Z"
    assert parsed["source"] == "ESPN scoreboard"

    event["status"]["type"]["completed"] = False
    assert tournament_scraper._parse_tournament_game(event, 2025) is None
    event["status"]["type"]["completed"] = True
    event["competitions"][0]["notes"][0]["headline"] = "NIT Championship - 1st Round"
    assert tournament_scraper._parse_tournament_game(event, 2025) is None


def test_atomic_parquet_failure_keeps_existing_file(tmp_path):
    path = tmp_path / "cache.parquet"
    path.write_bytes(b"last good")

    class InterruptedWrite:
        def to_parquet(self, pending, index):
            pending.write_bytes(b"partial data")
            raise OSError("write interrupted")

    with pytest.raises(OSError, match="write interrupted"):
        save_parquet(InterruptedWrite(), path)

    assert path.read_bytes() == b"last good"
    assert list(tmp_path.iterdir()) == [path]
