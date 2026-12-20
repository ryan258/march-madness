"""Build dated team-season feature snapshots for bracket modeling."""

import hashlib
import logging
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from src.config import Config
from src.data.barttorvik_client import normalize_barttorvik_data
from src.data.boxscores import normalize_boxscores
from src.data.sdv_loader import load_mbb_team_boxscores
from src.data.storage import load_parquet, save_parquet
from src.features.advanced_metrics import compute_advanced_metrics
from src.features.efficiency import compute_efficiency
from src.features.momentum import compute_momentum
from src.features.strength_of_schedule import compute_strength_of_schedule
from src.features.upset_propensity import compute_upset_propensity

logger = logging.getLogger(__name__)

# Selection Sunday. Date-only cutoffs conservatively exclude that entire UTC day.
SELECTION_DATES = {
    2018: "2018-03-11", 2019: "2019-03-17", 2021: "2021-03-14", 2022: "2022-03-13",
    2023: "2023-03-12", 2024: "2024-03-17", 2025: "2025-03-16", 2026: "2026-03-15",
    2027: "2027-03-14",
}
FEATURE_SNAPSHOT_VERSION = 1


def build_features(
    config: Config,
    force: bool = False,
    *,
    cutoffs: Mapping[int, str | date | datetime | pd.Timestamp] | None = None,
    refresh_raw: bool = False,
    allow_network: bool = True,
) -> pd.DataFrame:
    """Build one pre-selection snapshot per season, using only dated source data."""
    season_cutoffs = _season_cutoffs(config, cutoffs)
    output_path = config.processed_data_path / "features.parquet"
    build_key = _build_key(config, season_cutoffs)
    if not force and not refresh_raw and output_path.is_file():
        try:
            cached = load_parquet(output_path)
        except (OSError, ValueError) as exc:
            logger.warning("Ignoring invalid feature cache at %s: %s", output_path, exc)
        else:
            cached = _usable_feature_seasons(cached)
            if not cached.empty and "feature_build_key" in cached:
                requested = cached.loc[cached["season"].isin(season_cutoffs)]
                keys = requested["feature_build_key"]
                if set(requested["season"]) == set(season_cutoffs) and keys.eq(build_key).fillna(False).all():
                    return requested.reset_index(drop=True)

    boxscores = load_mbb_team_boxscores(
        list(season_cutoffs), config.raw_data_path,
        force_refresh=refresh_raw, allow_network=allow_network,
    )
    if boxscores.empty:
        raise ValueError("No usable team boxscores. Load a local raw cache or refresh the source explicitly.")
    build_key = _build_key(config, season_cutoffs)
    rows = normalize_boxscores(boxscores)
    rows = rows.loc[rows["game_date"] < rows["season"].map(season_cutoffs)].copy()
    missing = set(season_cutoffs) - set(rows["season"])
    if missing:
        seasons = ", ".join(str(season) for season in sorted(missing))
        raise ValueError(f"No usable pre-cutoff boxscores for {seasons}. Check the raw cache or refresh the source.")

    key_columns = ["team_id", "season"]
    features = compute_efficiency(rows)
    for frame in (
        compute_momentum(rows),
        compute_strength_of_schedule(rows),
        compute_upset_propensity(rows, power_conferences=set(config.power_conferences)),
    ):
        features = features.merge(frame, on=key_columns, how="left", validate="one_to_one")

    latest = rows.sort_values("game_date", kind="stable").drop_duplicates(key_columns, keep="last")
    provenance = [column for column in ("team_name", "boxscore_source") if column in latest]
    latest = latest[key_columns + ["game_date", *provenance]].rename(columns={"game_date": "boxscore_last_game"})
    features = features.merge(latest, on=key_columns, validate="one_to_one")
    features["feature_cutoff"] = features["season"].map(season_cutoffs)

    advanced = [
        _load_advanced_snapshot(config, season, cutoff, rows)
        for season, cutoff in season_cutoffs.items()
    ]
    available = [frame for frame in advanced if not frame.empty]
    if available:
        features = features.merge(pd.concat(available, ignore_index=True), on=key_columns, how="left", validate="one_to_one")

    if build_key != _build_key(config, season_cutoffs):
        raise ValueError("Feature sources changed during the build. Retry once the data refresh is complete.")
    features["feature_build_key"] = build_key
    save_feature_snapshot(features, output_path)
    logger.info("Saved pre-selection features for %d team-seasons to %s", len(features), output_path)
    return features


def save_feature_snapshot(features: pd.DataFrame, path: str | Path) -> None:
    """Replace the incoming seasons and keep usable snapshots from other seasons."""
    path = Path(path)
    incoming = _usable_feature_seasons(features)
    if incoming.empty or len(incoming) != len(features):
        raise ValueError("Cannot save invalid or empty team-season feature snapshots.")
    if path.is_file():
        try:
            previous = _usable_feature_seasons(load_parquet(path))
        except (OSError, ValueError) as exc:
            logger.warning("Cannot preserve features at %s: %s", path, exc)
        else:
            if not previous.empty:
                retained = previous.loc[~previous["season"].isin(incoming["season"])]
                if not retained.empty:
                    incoming = pd.concat([retained, incoming], ignore_index=True)
    save_parquet(incoming.sort_values(["season", "team_id"], kind="stable"), path)


def _usable_feature_seasons(features: pd.DataFrame) -> pd.DataFrame:
    required = {"team_id", "season", "feature_cutoff", "boxscore_last_game"}
    if not required.issubset(features.columns):
        return pd.DataFrame()
    rows = features.reset_index(drop=True).copy()
    season = pd.to_numeric(rows["season"], errors="coerce")
    rows = rows.loc[season.notna() & season.mod(1).eq(0)].copy()
    rows["season"] = season.loc[rows.index].astype(int)
    rows["team_id"] = rows["team_id"].astype("string").str.strip()
    cutoff = pd.to_datetime(rows["feature_cutoff"], format="mixed", utc=True, errors="coerce")
    last_game = pd.to_datetime(rows["boxscore_last_game"], format="mixed", utc=True, errors="coerce")
    invalid = (
        rows["team_id"].isna() | rows["team_id"].eq("") | rows.duplicated(["season", "team_id"], keep=False)
        | cutoff.isna() | cutoff.ne(cutoff.dt.normalize()) | cutoff.dt.year.ne(rows["season"])
        | last_game.isna() | last_game.ge(cutoff)
    )
    invalid |= cutoff.groupby(rows["season"]).transform("nunique").ne(1)
    rows["feature_cutoff"] = cutoff
    rows["boxscore_last_game"] = last_game
    if "advanced_as_of" in rows:
        advanced = pd.to_datetime(rows["advanced_as_of"], format="mixed", utc=True, errors="coerce")
        invalid |= (rows["advanced_as_of"].notna() & advanced.isna()) | advanced.ge(cutoff)
        rows["advanced_as_of"] = advanced
    return rows.loc[~rows["season"].isin(rows.loc[invalid, "season"])].reset_index(drop=True)


def _season_cutoffs(config: Config, overrides: Mapping | None) -> dict[int, pd.Timestamp]:
    configured = {int(season): value for season, value in getattr(config, "feature_cutoffs", {}).items()}
    configured.update({int(season): value for season, value in (overrides or {}).items()})
    result = {}
    for season in sorted(set(config.seasons)):
        if season == 2020 and season not in configured:
            continue  # No 2020 NCAA tournament.
        default = SELECTION_DATES.get(season)
        value = configured.get(season, default)
        if value is None:
            raise ValueError(f"Set an explicit pre-tournament feature cutoff for season {season}.")
        cutoff = pd.to_datetime(value, utc=True)
        if pd.isna(cutoff) or cutoff.year != season:
            raise ValueError(f"Feature cutoff for {season} must be a valid date in that season's calendar year.")
        if cutoff != cutoff.normalize():
            raise ValueError(f"Feature cutoff for {season} must be midnight UTC to handle date-only boxscores safely.")
        if default is not None and cutoff > pd.Timestamp(default, tz="UTC"):
            raise ValueError(f"Feature cutoff for {season} must be no later than {default} UTC.")
        result[season] = cutoff
    if not result:
        raise ValueError("No seasons have a pre-tournament feature cutoff.")
    return result


def _build_key(config: Config, cutoffs: Mapping[int, pd.Timestamp]) -> str:
    def signature(path: Path) -> tuple[int, int] | None:
        try:
            info = path.stat()
        except FileNotFoundError:
            return None
        return info.st_mtime_ns, info.st_size

    boxscores = signature(config.raw_data_path / "team_boxscores.parquet")
    snapshots = [
        (season, cutoff.isoformat(), signature(config.external_data_path / f"barttorvik_{season}.parquet"))
        for season, cutoff in cutoffs.items()
    ]
    inputs = (FEATURE_SNAPSHOT_VERSION, boxscores, snapshots, sorted(config.power_conferences))
    return hashlib.sha256(repr(inputs).encode()).hexdigest()


def _load_advanced_snapshot(config: Config, season: int, cutoff: pd.Timestamp, boxscores: pd.DataFrame) -> pd.DataFrame:
    path = config.external_data_path / f"barttorvik_{season}.parquet"
    if not path.is_file():
        return pd.DataFrame()
    try:
        raw = load_parquet(path)
        if "as_of" not in raw:
            raise ValueError("no historical as_of date")
        as_of = pd.to_datetime(raw["as_of"], errors="coerce", format="mixed", utc=True)
        eligible = as_of[as_of < cutoff]
        if eligible.empty:
            raise ValueError("no dated snapshot before the feature cutoff")
        latest = eligible.max()
        team_lookup = None
        if "team_name" in boxscores:
            team_lookup = boxscores.loc[boxscores["season"].eq(season), ["team_id", "team_name"]].drop_duplicates()
        mapped = normalize_barttorvik_data(raw.loc[as_of.eq(latest)], season, team_lookup)
        if mapped.empty:
            raise ValueError("no team IDs matched")
        return compute_advanced_metrics(mapped).assign(advanced_as_of=latest)
    except (OSError, ValueError) as exc:
        logger.warning("Skipping advanced metrics for season %d from %s: %s", season, path, exc)
        return pd.DataFrame()
