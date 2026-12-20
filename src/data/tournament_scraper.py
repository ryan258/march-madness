"""Collect complete historical NCAA men's tournament results from ESPN."""

import logging
import re
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pandas as pd

from src.config import Config
from src.data.espn_client import ESPNClient
from src.data.storage import data_exists, load_parquet, save_parquet
from src.data.tournament_field import TournamentDataError, validate_tournament_results

logger = logging.getLogger(__name__)

ROUND_NAMES = {
    0: "First Four",
    1: "First Round",
    2: "Second Round",
    3: "Sweet 16",
    4: "Elite Eight",
    5: "Final Four",
    6: "Championship",
}

# Historical scoreboard date windows. Selection Sunday feature cutoffs are separate.
TOURNAMENT_DATES = {
    2018: ("20180313", "20180402"),
    2019: ("20190319", "20190408"),
    2021: ("20210319", "20210405"),
    2022: ("20220317", "20220404"),
    2023: ("20230316", "20230403"),
    2024: ("20240319", "20240408"),
    2025: ("20250318", "20250407"),
}

_TOURNAMENT_HEADLINE = re.compile(
    r"\b(?:ncaa\s+(?:(?:division i|d-i)\s+)?"
    r"(?:(?:men(?:'s|’s)?)\s+)?(?:basketball\s+championship|tournament)"
    r"|men(?:'s|’s)\s+basketball\s+championship)\b"
)
_REGION = re.compile(r"\b(east|west|south|midwest)\s+region(?:al)?\b")


def load_validated_tournament_results(path: str | Path) -> pd.DataFrame:
    """Read cached results only when every cached season passes validation."""
    try:
        return validate_tournament_results(load_parquet(path))
    except (OSError, ValueError, ImportError) as exc:
        raise TournamentDataError(
            f"Tournament results at {path} are unavailable or invalid. {exc} "
            "Recover with a validated results refresh before training or generating historical brackets."
        ) from exc


def _load_cache(path: Path) -> tuple[dict[int, pd.DataFrame], bool]:
    if not data_exists(path):
        return {}, False
    try:
        cached = load_parquet(path)
    except (OSError, ValueError, ImportError) as exc:
        logger.warning("Cannot read tournament cache %s: %s", path, exc)
        return {}, True
    if cached.empty or "season" not in cached:
        return {}, True

    year = pd.to_numeric(cached["season"], errors="coerce")
    valid_year = year.notna() & year.mod(1).eq(0) & year.gt(0)
    has_invalid = not valid_year.all()
    valid_seasons = {}
    for season, rows in cached.loc[valid_year].groupby(year.loc[valid_year]):
        try:
            valid_seasons[int(season)] = validate_tournament_results(rows)
        except TournamentDataError as exc:
            has_invalid = True
            logger.warning("Rejecting cached tournament season %d: %s", season, exc)
    return valid_seasons, has_invalid


def _publish_cache(path: Path, seasons: dict[int, pd.DataFrame], has_invalid: bool) -> None:
    if has_invalid:
        backup = path.with_name(f"{path.stem}.invalid.{uuid4().hex}{path.suffix}")
        shutil.copy2(path, backup)
        logger.warning("Preserved the invalid tournament cache at %s", backup)
    combined = pd.concat([seasons[year] for year in sorted(seasons)], ignore_index=True)
    save_parquet(combined, path)


def save_validated_tournament_results(results: pd.DataFrame, path: str | Path) -> None:
    """Import complete seasons without discarding other valid cached seasons."""
    verified = validate_tournament_results(results)
    path = Path(path)
    cached, has_invalid = _load_cache(path)
    for season, rows in verified.groupby("season"):
        cached[int(season)] = rows
    _publish_cache(path, cached, has_invalid)


def scrape_tournament_results(
    config: Config, seasons: list[int] | None = None, force_refresh: bool = False
) -> pd.DataFrame:
    """Refresh requested seasons and publish only complete, validated results.

    Existing valid seasons survive a subset refresh or a provider failure. An
    invalid legacy cache is copied to a sibling backup before any replacement.
    """
    requested = sorted({int(s) for s in (config.seasons if seasons is None else seasons)} - {2020})
    if not requested:
        return pd.DataFrame()

    cache_path = config.tournament_data_path / "tournament_results.parquet"
    valid_seasons, has_invalid = _load_cache(cache_path)
    refresh = [s for s in requested if force_refresh or s not in valid_seasons]
    scrapeable = [s for s in refresh if s in TOURNAMENT_DATES]
    failed = [f"{s} (no scoreboard dates configured)" for s in refresh if s not in TOURNAMENT_DATES]
    updated = False
    if scrapeable:
        client = ESPNClient(config)
        for season in scrapeable:
            try:
                records = pd.DataFrame(_scrape_season(client, season))
                valid_seasons[season] = validate_tournament_results(records)
                updated = True
            except TournamentDataError as exc:
                failed.append(f"{season} ({exc})")

    if updated:
        _publish_cache(cache_path, valid_seasons, has_invalid)

    if failed:
        raise TournamentDataError(
            "Tournament refresh could not verify these seasons: " + "; ".join(failed) + ". "
            "Check the scoreboard windows and source results. Any available validated seasons were retained."
        )
    return pd.concat([valid_seasons[s] for s in requested], ignore_index=True)


def _scrape_season(client: ESPNClient, season: int) -> list[dict]:
    """Try the date window, then query each date if ESPN returned an incomplete window."""
    start_date, end_date = TOURNAMENT_DATES[season]
    games: dict[str, dict] = {}

    def collect(payload: dict | None) -> None:
        if not isinstance(payload, dict):
            return
        for event in payload.get("events", []) or []:
            game = _parse_tournament_game(event, season)
            if game is not None:
                games[game["game_id"]] = game

    collect(client.get_scoreboard(date=f"{start_date}-{end_date}", limit=300))
    try:
        validate_tournament_results(pd.DataFrame(list(games.values())))
    except TournamentDataError:
        day = datetime.strptime(start_date, "%Y%m%d").date()
        last_day = datetime.strptime(end_date, "%Y%m%d").date()
        while day <= last_day:
            collect(client.get_scoreboard(date=day.strftime("%Y%m%d"), limit=200))
            day += timedelta(days=1)

    logger.info("Found %d NCAA tournament game records for %d", len(games), season)
    return list(games.values())


def _parse_tournament_game(event: dict, season: int) -> dict | None:
    """Accept finished NCAA tournament games and explicit cancelled advancements."""
    try:
        competition = event["competitions"][0]
        round_num = _determine_round(event)
        if round_num is None:
            return None
        event_season = event.get("season", {}).get("year")
        if event_season is not None and int(event_season) != season:
            return None

        status = competition.get("status") or event.get("status", {})
        game_status = status.get("type", {})
        walkover = game_status.get("name") in {"STATUS_CANCELED", "STATUS_CANCELLED"}
        if not walkover and game_status.get("completed") is not True:
            return None

        competitors = competition["competitors"]
        if len(competitors) != 2 or not event.get("id"):
            return None
        t1, t2 = sorted(competitors, key=lambda team: team.get("homeAway") != "home")
        ids = [str(team["team"]["id"] or "").strip() for team in (t1, t2)]
        names = [str(team["team"]["displayName"] or "").strip() for team in (t1, t2)]
        if not all(ids) or not all(names) or ids[0] == ids[1]:
            return None
        seeds = [
            int(str(team.get("seed") or team.get("curatedRank", {}).get("current")))
            for team in (t1, t2)
        ]
        if any(not 1 <= seed <= 16 for seed in seeds):
            return None
        if walkover:
            winners = [team.get("winner") is True for team in (t1, t2)]
            if sum(winners) != 1:
                return None
            score_1, score_2, team_1_win = 0, 0, int(winners[0])
        else:
            score_1, score_2 = int(t1["score"]), int(t2["score"])
            if min(score_1, score_2) < 0 or score_1 == score_2:
                return None
            team_1_win = int(score_1 > score_2)
            if ("winner" in t1 and t1["winner"] != bool(team_1_win)) or (
                "winner" in t2 and t2["winner"] == bool(team_1_win)
            ):
                return None

        region = _REGION.search(" ".join(_tournament_headlines(event)))
        return {
            "season": season,
            "game_id": str(event["id"]),
            "game_date": competition.get("date") or event.get("date"),
            "source": "ESPN scoreboard",
            "round": round_num,
            "region": region.group(1).title() if region else None,
            "team_1_id": ids[0],
            "team_1_name": names[0],
            "seed_1": seeds[0],
            "score_1": score_1,
            "team_2_id": ids[1],
            "team_2_name": names[1],
            "seed_2": seeds[1],
            "score_2": score_2,
            "team_1_win": team_1_win,
            "walkover": walkover,
        }
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        logger.debug("Could not parse an NCAA tournament event")
        return None


def _tournament_headlines(event: dict) -> list[str]:
    notes = event["competitions"][0].get("notes", [])
    headlines = [str(note.get("headline", "")).casefold() for note in notes]
    return [headline for headline in headlines if _TOURNAMENT_HEADLINE.search(headline)]


def _determine_round(event: dict) -> int | None:
    """Parse tournament rounds from NCAA notes. Unknown events are ineligible."""
    for headline in _tournament_headlines(event):
        if "first four" in headline or "opening round" in headline:
            return 0
        if re.search(r"\b(?:first|1st) round\b|\bround of 64\b", headline):
            return 1
        if re.search(r"\b(?:second|2nd) round\b|\bround of 32\b", headline):
            return 2
        if re.search(r"\bsweet\s+(?:16|sixteen)\b|\bregional semifinal", headline):
            return 3
        if re.search(r"\belite\s+(?:8|eight)\b|\bregional final", headline):
            return 4
        if re.search(r"\bnational (?:championship|final)\b|\bchampionship game\b", headline):
            return 6
        if "final four" in headline or "national semifinal" in headline:
            return 5
        if re.search(r"\s-\s(?:championship|final)$", headline):
            return 6
    return None
