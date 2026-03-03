"""Rate-limited Barttorvik API client for advanced team metrics."""

import logging
import time
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.data.storage import save_parquet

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
            if parsed is None:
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
                "team_name": str(entry[_TEAM_NAME_IDX]),
                "adj_o": self._to_float(entry[_ADJ_O_IDX]),
                "adj_d": self._to_float(entry[_ADJ_D_IDX]),
                "adj_tempo": self._to_float(entry[_ADJ_TEMPO_IDX]),
                "barthag": self._to_float(entry[_BARTHAG_IDX]),
                "luck": self._to_float(entry[_LUCK_IDX]),
                "conf": str(entry[_CONF_IDX]),
            }

        if isinstance(entry, dict):
            return {
                "team_name": str(entry.get("team", "")),
                "adj_o": self._to_float(entry.get("adjoe", 0)),
                "adj_d": self._to_float(entry.get("adjde", 0)),
                "adj_tempo": self._to_float(entry.get("adj_tempo", 0)),
                "barthag": self._to_float(entry.get("barthag", 0)),
                "luck": self._to_float(entry.get("luck", 0)),
                "conf": str(entry.get("conf", "")),
            }

        return None

    @staticmethod
    def _to_float(value: object, default: float = 0.0) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def fetch_and_cache(self, season: int, cache_dir: Path) -> pd.DataFrame:
        """Fetch rankings and cache to parquet."""
        cache_path = cache_dir / f"barttorvik_{season}.parquet"
        df = self.fetch_rankings(season)
        if not df.empty:
            save_parquet(df, cache_path)
            logger.info("Cached Barttorvik data to %s", cache_path)
        return df

    @staticmethod
    def load_from_csv(path: Path) -> pd.DataFrame:
        """Load Barttorvik data from CSV as fallback.

        Validates required columns: adj_o, adj_d, luck, adj_tempo
        """
        path = Path(path)
        if not path.exists():
            logger.warning("CSV file not found: %s", path)
            return pd.DataFrame()

        df = pd.read_csv(path)
        required = {"adj_o", "adj_d", "luck", "adj_tempo"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"CSV missing required columns: {missing}")

        return df


# Backward-compatible alias for existing imports.
BarttovikClient = BarttorvikClient
