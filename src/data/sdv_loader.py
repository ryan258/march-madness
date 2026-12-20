"""Bulk historical data loader using sportsdataverse with fallback."""

import logging
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests

from src.data.boxscores import normalize_boxscores
from src.data.storage import data_exists, load_parquet, save_parquet

logger = logging.getLogger(__name__)

# GitHub release base URL for fallback downloads
SDV_GITHUB_BASE = (
    "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
)
RELEASE_ASSETS = {
    "team_boxscore": ("espn_mens_college_basketball_team_boxscores", "team_box"),
    "player_boxscore": ("espn_mens_college_basketball_player_boxscores", "player_box"),
    "schedule": ("espn_mens_college_basketball_schedules", "mbb_schedule"),
}


def load_mbb_team_boxscores(
    seasons: list[int], cache_dir: str | Path, force_refresh: bool = False, *, allow_network: bool = True,
) -> pd.DataFrame:
    """Load team boxscore data for given seasons.

    Tries sportsdataverse first, falls back to direct parquet download.
    """
    requested_seasons = sorted({int(s) for s in seasons})
    cache_path = Path(cache_dir) / "team_boxscores.parquet"
    cached = pd.DataFrame()
    if data_exists(cache_path):
        logger.info("Loading cached team boxscores from %s", cache_path)
        try:
            cached = normalize_boxscores(load_parquet(cache_path))
        except (OSError, ValueError) as exc:
            logger.warning("Ignoring invalid boxscore cache at %s: %s", cache_path, exc)

    snapshots = {} if cached.empty else dict(tuple(cached.groupby("season")))
    changed = False
    for season in requested_seasons:
        previous = snapshots.get(season)
        if not allow_network or (previous is not None and not force_refresh):
            continue
        fetched = _load_season_boxscores(season)
        if fetched is None or fetched.empty:
            logger.warning("No usable boxscore refresh for season %d", season)
            continue
        if previous is not None and not _covers_previous_games(fetched, previous):
            logger.warning("Keeping cached boxscores for %d because the refresh omitted prior games", season)
            continue
        snapshots[season] = fetched
        changed = True

    if changed:
        save_parquet(pd.concat(list(snapshots.values()), ignore_index=True), cache_path)
    result = [snapshots[season] for season in requested_seasons if season in snapshots]
    return pd.concat(result, ignore_index=True) if result else pd.DataFrame()


def _covers_previous_games(fetched: pd.DataFrame, previous: pd.DataFrame) -> bool:
    columns = ["team_id", "game_date"]
    if all("game_id" in rows and rows["game_id"].notna().all() for rows in (fetched, previous)):
        columns = ["team_id", "game_id"]
    return len(fetched) >= len(previous) and set(previous[columns].itertuples(index=False, name=None)).issubset(
        fetched[columns].itertuples(index=False, name=None)
    )


def _load_season_boxscores(season: int) -> pd.DataFrame | None:
    """Load a single season's team boxscores."""
    try:
        from sportsdataverse.mbb import mbb_loaders

        df = _as_pandas(mbb_loaders.load_mbb_team_boxscore(seasons=[season]))
        rows = normalize_boxscores(df, season=season)
        if not rows.empty:
            return rows.assign(boxscore_source="sportsdataverse-python")
    except Exception as exc:
        logger.warning(
            "sportsdataverse load failed for %d, trying fallback: %s", season, exc
        )

    df = _fallback_download(season, "team_boxscore")
    if df is None:
        return None
    try:
        rows = normalize_boxscores(df, season=season)
    except ValueError as exc:
        logger.warning("Invalid fallback boxscores for %d: %s", season, exc)
        return None
    return rows.assign(boxscore_source="sportsdataverse-parquet")


def _fallback_download(season: int, data_type: str) -> pd.DataFrame | None:
    """Download parquet directly from sportsdataverse GitHub releases."""
    release, file_prefix = RELEASE_ASSETS[data_type]
    url = f"{SDV_GITHUB_BASE}/{release}/{file_prefix}_{season}.parquet"
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        return pd.read_parquet(BytesIO(response.content))
    except (OSError, ValueError) as exc:
        logger.warning("Fallback download failed for %s %d: %s", data_type, season, exc)
        return None


def _as_pandas(frame: object) -> pd.DataFrame:
    """Accept older pandas returns and current Polars returns."""
    if isinstance(frame, pd.DataFrame):
        return frame
    convert = getattr(frame, "to_pandas", None)
    return convert() if callable(convert) else pd.DataFrame()


def load_mbb_schedule(seasons: list[int], cache_dir: str | Path) -> pd.DataFrame:
    """Load schedule data for given seasons."""
    cache_path = Path(cache_dir) / "schedules.parquet"
    if data_exists(cache_path):
        return load_parquet(cache_path)

    frames = []
    for season in seasons:
        try:
            from sportsdataverse.mbb import mbb_loaders

            df = _as_pandas(mbb_loaders.load_mbb_schedule(seasons=[season]))
        except Exception:
            df = pd.DataFrame()
        if df.empty:
            df = _fallback_download(season, "schedule")
        if df is not None and not df.empty:
            frames.append(df)

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)
    save_parquet(result, cache_path)
    return result


def load_mbb_player_boxscores(
    seasons: list[int], cache_dir: str | Path
) -> pd.DataFrame:
    """Load player boxscore data for given seasons."""
    cache_path = Path(cache_dir) / "player_boxscores.parquet"
    if data_exists(cache_path):
        return load_parquet(cache_path)

    frames = []
    for season in seasons:
        try:
            from sportsdataverse.mbb import mbb_loaders

            df = _as_pandas(mbb_loaders.load_mbb_player_boxscore(seasons=[season]))
        except Exception:
            df = pd.DataFrame()
        if df.empty:
            df = _fallback_download(season, "player_boxscore")
        if df is not None and not df.empty:
            frames.append(df)

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)
    save_parquet(result, cache_path)
    return result
