"""Rate-limited Barttorvik API client for advanced team metrics."""

import logging
import math
import time
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.data.storage import load_parquet, save_parquet
from src.data.team_mapping import build_name_to_id_mapping, merge_barttorvik_with_ids, normalize_team_id

logger = logging.getLogger(__name__)

# Known list payload indexes in Barttorvik's historical JSON format.
_TEAM_NAME_IDX = 0
_CONF_IDX = 2
_BARTHAG_IDX = 3
_ADJ_O_IDX = 5
_ADJ_D_IDX = 6
_ADJ_TEMPO_IDX = 19
_LUCK_IDX = 41
_MIN_LIST_ENTRY_LEN = _LUCK_IDX + 1


class BarttorvikClient:
    """Barttorvik API client with retry logic and rate limiting."""

    RATE_LIMIT_SECONDS = 1.0
    MAX_RETRIES = 3

    def __init__(self):
        self.session = requests.Session()
        retry = Retry(
            total=self.MAX_RETRIES,
            backoff_factor=1.0,
            status_forcelist=[429, 500, 502, 503, 504],
        )
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self._last_request_time = 0.0

    def _rate_limit(self):
        elapsed = time.time() - self._last_request_time
        wait = self.RATE_LIMIT_SECONDS - elapsed
        if wait > 0:
            time.sleep(wait)
        self._last_request_time = time.time()

    def fetch_rankings(self, season: int) -> pd.DataFrame:
        """Fetch team rankings from Barttorvik for a given season.

        Returns DataFrame with columns:
            team_name, adj_o, adj_d, adj_tempo, barthag, luck, conf
        """
        self._rate_limit()
        url = "https://barttorvik.com/trank.php"
        params = {"year": season, "json": 1}
        try:
            resp = self.session.get(url, params=params, timeout=30)
            if resp.status_code == 404:
                logger.warning("404 for Barttorvik season %d", season)
                return pd.DataFrame()
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException:
            logger.exception("Barttorvik request failed for season %d", season)
            return pd.DataFrame()

        if not data:
            logger.warning("Empty response from Barttorvik for season %d", season)
            return pd.DataFrame()

        entries = data
        if isinstance(data, dict):
            # Defensive fallback in case endpoint changes from list -> dict wrapper.
            entries = data.get("teams") or data.get("data") or data.get("results") or []

        if not isinstance(entries, list):
            logger.warning(
                "Unexpected Barttorvik payload type for season %d: %s",
                season,
                type(entries).__name__,
            )
            return pd.DataFrame()

        rows = []
        skipped = 0
        for entry in entries:
            parsed = self._parse_entry(entry, season)
            if parsed is None or not parsed["team_name"].strip() or not all(
                parsed[key] is not None and parsed[key] > 0 for key in ("adj_o", "adj_d")
            ):
                skipped += 1
                continue
            rows.append(parsed)

        if skipped:
            logger.warning(
                "Skipped %d malformed Barttorvik entries for season %d",
                skipped,
                season,
            )

        df = pd.DataFrame(rows)
        df["season"] = season
        logger.info("Fetched %d teams from Barttorvik for season %d", len(df), season)
        return df

    def _parse_entry(self, entry: list | dict, season: int) -> dict | None:
        """Parse one ranking entry from Barttorvik list or dict payload."""
        if isinstance(entry, list):
            if len(entry) < _MIN_LIST_ENTRY_LEN:
                logger.warning(
                    "Barttorvik list entry too short for season %d (len=%d, expected>=%d)",
                    season,
                    len(entry),
                    _MIN_LIST_ENTRY_LEN,
                )
                return None
            return {
                "team_name": str(entry[_TEAM_NAME_IDX] or "").strip(),
                "adj_o": self._to_float(entry[_ADJ_O_IDX]),
                "adj_d": self._to_float(entry[_ADJ_D_IDX]),
                "adj_tempo": self._to_float(entry[_ADJ_TEMPO_IDX]),
                "barthag": self._to_float(entry[_BARTHAG_IDX]),
                "luck": self._to_float(entry[_LUCK_IDX]),
                "conf": str(entry[_CONF_IDX]),
            }

        if isinstance(entry, dict):
            return {
                "team_name": str(entry.get("team", "") or "").strip(),
                "adj_o": self._to_float(entry.get("adjoe", entry.get("adj_o"))),
                "adj_d": self._to_float(entry.get("adjde", entry.get("adj_d"))),
                "adj_tempo": self._to_float(entry.get("adj_tempo")),
                "barthag": self._to_float(entry.get("barthag")),
                "luck": self._to_float(entry.get("luck")),
                "conf": str(entry.get("conf", "")),
            }

        return None

    @staticmethod
    def _to_float(value: object) -> float | None:
        try:
            number = float(value)
            return number if math.isfinite(number) else None
        except (TypeError, ValueError):
            return None

    def fetch_and_cache(self, season: int, cache_dir: Path) -> pd.DataFrame:
        """Cache live rankings separately from manually dated historical snapshots."""
        cache_path = Path(cache_dir) / f"barttorvik_live_{season}.parquet"
        df = self.fetch_rankings(season)
        if df.empty:
            return df
        if cache_path.exists():
            try:
                previous = load_parquet(cache_path)
                previous_names = set(previous.get("team_name", ()))
            except (OSError, ValueError):
                logger.warning("Could not read live Barttorvik cache at %s", cache_path)
            else:
                if not previous_names.issubset(df["team_name"]):
                    logger.warning("Refusing to replace Barttorvik cache with a smaller team field")
                    return pd.DataFrame()
        df["fetched_at"] = pd.Timestamp.now(tz="UTC")
        save_parquet(df, cache_path)
        logger.info("Cached live Barttorvik data to %s", cache_path)
        return df

    @staticmethod
    def load_from_csv(path: str | Path | IO, *, season: int | None = None) -> pd.DataFrame:
        """Load Barttorvik data from CSV as fallback.

        Accepts a local path or an uploaded file. IDs or names identify teams.
        """
        if isinstance(path, (str, Path)) and not Path(path).exists():
            logger.warning("CSV file not found: %s", path)
            return pd.DataFrame()
        if hasattr(path, "seek"):
            path.seek(0)
        return _validate_rankings(pd.read_csv(path, dtype={"team_id": "string"}), season)


def _validate_rankings(data: pd.DataFrame, season: int | None) -> pd.DataFrame:
    rows = data.copy()
    required = {"adj_o", "adj_d"}
    missing = required - set(rows.columns)
    if missing:
        raise ValueError(f"Barttorvik data missing columns: {', '.join(sorted(missing))}")
    if "team_id" not in rows and "team_name" not in rows:
        raise ValueError("Barttorvik data must include team_id or team_name")
    if "team_name" in rows:
        rows["team_name"] = rows["team_name"].astype("string").str.strip().replace("", pd.NA)
    if "team_id" in rows:
        rows["team_id"] = rows["team_id"].map(normalize_team_id)
    identity = rows.get("team_id", pd.Series(None, index=rows.index, dtype="object")).notna()
    identity |= rows.get("team_name", pd.Series(None, index=rows.index, dtype="object")).notna()
    if not identity.all():
        raise ValueError("Every Barttorvik row needs a valid team ID or name")

    for column in ("adj_o", "adj_d", "adj_tempo", "luck"):
        if column not in rows:
            continue
        values = pd.to_numeric(rows[column], errors="coerce")
        valid = values.notna() & np.isfinite(values)
        if column != "luck":
            valid &= values > 0
        if column not in required:
            valid |= rows[column].isna()
        if not valid.all():
            raise ValueError(f"Barttorvik data contains invalid {column} values")
        rows[column] = values

    if "season" in rows:
        values = pd.to_numeric(rows["season"], errors="coerce")
        valid = values.notna() & values.between(1900, 2200) & (values % 1 == 0)
        if season is not None:
            valid &= values == season
        if not valid.all():
            raise ValueError("Barttorvik data contains an invalid or mismatched season")
        rows["season"] = values.astype(int)
    elif season is not None:
        rows["season"] = season
    if "as_of" in rows:
        date_values = pd.to_datetime(rows["as_of"], format="mixed", utc=True, errors="coerce")
        if date_values.isna().any():
            raise ValueError("Barttorvik as_of values must be valid dates")
        rows["as_of"] = date_values
    return rows


def normalize_barttorvik_data(
    data: pd.DataFrame, season: int, team_lookup: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Validate rankings and resolve aliases to stable, unique IDs for a season."""
    if data.empty:
        return pd.DataFrame()
    rows = _validate_rankings(data, season)
    snapshot_keys = ["season"] + (["as_of"] if "as_of" in rows else [])
    # Rank across the source field before excluding names that cannot be mapped.
    groups = rows.groupby(snapshot_keys)
    rows["adj_o_rank"] = groups["adj_o"].rank(ascending=False, method="min")
    rows["adj_d_rank"] = groups["adj_d"].rank(ascending=True, method="min")
    if "team_name" in rows and team_lookup is not None:
        mapping = build_name_to_id_mapping(team_lookup)
        rows = merge_barttorvik_with_ids(rows, mapping)
    if "team_id" not in rows:
        return pd.DataFrame()

    rows = rows.loc[rows["team_id"].notna()].copy()
    key = ["team_id", *snapshot_keys]
    if rows.duplicated(key).any():
        raise ValueError("Barttorvik data contains duplicate team IDs for the same snapshot")
    return rows.reset_index(drop=True)


# Backward-compatible alias for existing imports.
BarttovikClient = BarttorvikClient
