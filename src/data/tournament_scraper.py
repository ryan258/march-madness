"""Historical NCAA tournament bracket results scraper."""

import logging
from pathlib import Path

import pandas as pd

from src.config import Config
from src.data.espn_client import ESPNClient
from src.data.storage import data_exists, load_parquet, save_parquet

logger = logging.getLogger(__name__)

# NCAA tournament round mapping (ESPN group IDs / round numbers)
ROUND_NAMES = {
    1: "First Round",
    2: "Second Round",
    3: "Sweet 16",
    4: "Elite Eight",
    5: "Final Four",
    6: "Championship",
}

# March Madness date ranges by season (approximate tournament windows)
TOURNAMENT_DATES = {
    2018: ("20180313", "20180402"),
    2019: ("20190319", "20190408"),
    2021: ("20210319", "20210405"),
    2022: ("20220317", "20220404"),
    2023: ("20230316", "20230403"),
    2024: ("20240319", "20240408"),
    2025: ("20250318", "20250407"),
}


def scrape_tournament_results(
    config: Config, seasons: list[int] | None = None, force_refresh: bool = False
) -> pd.DataFrame:
    """Scrape historical tournament results from ESPN API.

    Returns DataFrame with columns:
        season, round, seed_1, team_1_id, team_1_name, score_1,
        seed_2, team_2_id, team_2_name, score_2, team_1_win
    """
    cache_path = config.tournament_data_path / "tournament_results.parquet"
    requested_seasons = sorted({int(s) for s in (seasons if seasons is not None else config.seasons)})
    scrapeable_seasons = [s for s in requested_seasons if s in TOURNAMENT_DATES]
    skipped_seasons = [s for s in requested_seasons if s not in TOURNAMENT_DATES]
    if skipped_seasons:
        logger.info(
            "Skipping seasons without configured tournament dates: %s",
            skipped_seasons,
        )

    cached_full = pd.DataFrame()
    cached_subset = pd.DataFrame()
    seasons_to_fetch = scrapeable_seasons

    if data_exists(cache_path) and not force_refresh:
        cached_full = load_parquet(cache_path)
        if "season" in cached_full.columns:
            season_vals = pd.to_numeric(cached_full["season"], errors="coerce")
            cached_full = cached_full.loc[season_vals.notna()].copy()
            cached_full["season"] = season_vals.loc[cached_full.index].astype(int)
            cached_subset = cached_full[cached_full["season"].isin(scrapeable_seasons)].copy()

            cached_seasons = set(cached_subset["season"].unique())
            seasons_to_fetch = [s for s in scrapeable_seasons if s not in cached_seasons]
            if not seasons_to_fetch:
                return cached_subset.reset_index(drop=True)
            logger.info(
                "Cached tournament results missing seasons %s; fetching incremental update",
                seasons_to_fetch,
            )
        else:
            return cached_full

    if not seasons_to_fetch and not cached_subset.empty:
        return cached_subset.reset_index(drop=True)

    client = ESPNClient(config)
    all_games: list[dict] = []
    for season in seasons_to_fetch:
        logger.info("Scraping tournament results for %d", season)
        games = _scrape_season(client, season)
        all_games.extend(games)

    fetched_df = pd.DataFrame(all_games) if all_games else pd.DataFrame()
    if fetched_df.empty and cached_subset.empty:
        logger.warning("No tournament results scraped")
        return pd.DataFrame()

    if not fetched_df.empty:
        if not cached_full.empty and not force_refresh:
            cache_out = pd.concat([cached_full, fetched_df], ignore_index=True)
        else:
            cache_out = fetched_df

        if "game_id" in cache_out.columns:
            cache_out = cache_out.drop_duplicates(subset=["season", "game_id"], keep="last")
        else:
            cache_out = cache_out.drop_duplicates()
        save_parquet(cache_out, cache_path)

    if fetched_df.empty:
        result = cached_subset
    elif cached_subset.empty:
        result = fetched_df
    else:
        result = pd.concat([cached_subset, fetched_df], ignore_index=True)
        if "game_id" in result.columns:
            result = result.drop_duplicates(subset=["season", "game_id"], keep="last")
        else:
            result = result.drop_duplicates()

    if "season" in result.columns:
        season_vals = pd.to_numeric(result["season"], errors="coerce")
        result = result.loc[season_vals.isin(scrapeable_seasons)]

    return result.reset_index(drop=True)


def _scrape_season(client: ESPNClient, season: int) -> list[dict]:
    """Scrape all tournament games for a single season."""
    games = []

    if season not in TOURNAMENT_DATES:
        logger.warning("No tournament dates configured for %d", season)
        return games

    start_date, end_date = TOURNAMENT_DATES[season]

    # Fetch postseason scoreboard
    data = client.get_scoreboard(
        date=f"{start_date}-{end_date}",
        limit=300,
    )
    if data is None:
        # Try fetching by individual dates
        data = client.get_season_scoreboard(season, season_type=3)

    if data is None:
        logger.warning("No scoreboard data for %d", season)
        return games

    events = data.get("events", [])
    for event in events:
        game = _parse_tournament_game(event, season)
        if game is not None:
            games.append(game)

    logger.info("Found %d tournament games for %d", len(games), season)
    return games


def _parse_tournament_game(event: dict, season: int) -> dict | None:
    """Parse a single tournament game event from ESPN API response."""
    try:
        competition = event["competitions"][0]
        competitors = competition["competitors"]

        if len(competitors) != 2:
            return None

        # Determine home/away (ESPN lists home first, away second)
        teams = {}
        for comp in competitors:
            key = "home" if comp.get("homeAway") == "home" else "away"
            seed_str = comp.get("curatedRank", {}).get("current", "0")
            try:
                seed = int(seed_str)
            except (ValueError, TypeError):
                seed = 0
            teams[key] = {
                "id": int(comp["team"]["id"]),
                "name": comp["team"].get("displayName", "Unknown"),
                "seed": seed,
                "score": int(comp.get("score", 0)),
                "winner": comp.get("winner", False),
            }

        # Use first competitor as team_1
        t1 = teams.get("home", teams.get("away"))
        t2 = teams.get("away", teams.get("home"))
        if t1 is None or t2 is None:
            return None

        # Determine round from notes or season type detail
        round_num = _determine_round(event)

        return {
            "season": season,
            "game_id": event.get("id", ""),
            "round": round_num,
            "seed_1": t1["seed"],
            "team_1_id": t1["id"],
            "team_1_name": t1["name"],
            "score_1": t1["score"],
            "seed_2": t2["seed"],
            "team_2_id": t2["id"],
            "team_2_name": t2["name"],
            "score_2": t2["score"],
            "team_1_win": int(t1["winner"]),
        }
    except (KeyError, IndexError, TypeError):
        logger.debug("Failed to parse event: %s", event.get("id", "unknown"))
        return None


def _determine_round(event: dict) -> int:
    """Determine tournament round number from ESPN event data."""
    # Check competition notes for round info
    notes = event.get("competitions", [{}])[0].get("notes", [])
    for note in notes:
        headline = note.get("headline", "").lower()
        if "championship" in headline and "final four" not in headline:
            return 6
        elif "final four" in headline or "semifinal" in headline:
            return 5
        elif "elite" in headline:
            return 4
        elif "sweet" in headline:
            return 3
        elif "second round" in headline:
            return 2
        elif "first round" in headline:
            return 1

    # Fallback: check status detail
    status = event.get("status", {}).get("type", {}).get("detail", "").lower()
    if "championship" in status:
        return 6

    return 0  # Unknown round
