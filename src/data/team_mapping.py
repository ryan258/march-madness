"""Map Barttorvik team names to ESPN team IDs."""

import logging
import re
from collections import defaultdict

import pandas as pd

logger = logging.getLogger(__name__)

# Known mismatches between Barttorvik and ESPN naming
MANUAL_OVERRIDES = {
    "Connecticut": "UConn",
    "NC State": "North Carolina State",
    "North Carolina St.": "North Carolina State",
    "LSU": "Louisiana State",
    "SMU": "Southern Methodist",
    "UCF": "Central Florida",
    "UCSB": "UC Santa Barbara",
    "USC": "Southern California",
    "VCU": "Virginia Commonwealth",
    "UNI": "Northern Iowa",
    "UNCW": "UNC Wilmington",
    "ETSU": "East Tennessee State",
    "MTSU": "Middle Tennessee",
    "FDU": "Fairleigh Dickinson",
    "LIU": "Long Island University",
    "UMBC": "Maryland-Baltimore County",
    "SIU Edwardsville": "SIU-Edwardsville",
    "St. John's": "Saint John's",
    "St. Mary's": "Saint Mary's",
    "St. Peter's": "Saint Peter's",
    "St. Bonaventure": "Saint Bonaventure",
    "St. Thomas": "Saint Thomas",
    "Miami FL": "Miami",
    "Miami (FL)": "Miami",
    "Miami (OH)": "Miami (OH)",
}


def normalize_team_id(value: object) -> str | None:
    """Normalize a provider ID without conflating missing values and real teams."""
    if pd.isna(value):
        return None
    text = str(value).strip()
    uid = re.fullmatch(r"s:\d+~l:\d+~t:(\d+)", text)
    if uid:
        text = uid[1]
    numeric = re.fullmatch(r"(\d+)(?:\.0+)?", text)
    if numeric:
        value = int(numeric[1])
        return str(value) if value > 0 else None
    if text.casefold() in {"none", "null", "nan", "<na>"}:
        return None
    return text if re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", text) else None


def _normalize_name(name: str) -> str:
    """Normalize punctuation while retaining geographic qualifiers."""
    name = name.strip().casefold()
    name = re.sub(r"[’']", "", name)
    name = re.sub(r"[^\w]+", " ", name).strip()
    name = re.sub(r"^st ", "saint ", name)
    return re.sub(r"\bstate\b", "st", name)


def build_name_to_id_mapping(espn_teams_df: pd.DataFrame) -> dict[str, str]:
    """Build a mapping from team display names to ESPN team IDs.

    Args:
        espn_teams_df: DataFrame with columns 'team_id' and 'team_name'

    Returns:
        dict mapping normalized team names to ESPN team IDs
    """
    candidates = defaultdict(set)
    for _, row in espn_teams_df.iterrows():
        tid = normalize_team_id(row["team_id"])
        name = row["team_name"]
        if tid is None or pd.isna(name) or not str(name).strip():
            continue
        candidates[str(name).strip().casefold()].add(tid)
        candidates[_normalize_name(str(name))].add(tid)

    mapping = {name: next(iter(ids)) for name, ids in candidates.items() if len(ids) == 1}
    ambiguous = sorted(name for name, ids in candidates.items() if len(ids) > 1)
    if ambiguous:
        logger.warning("Ignored %d ambiguous team aliases: %s", len(ambiguous), ambiguous[:10])
    return mapping


def merge_barttorvik_with_ids(
    barttorvik_df: pd.DataFrame,
    mapping: dict[str, str],
) -> pd.DataFrame:
    """Add team_id column to Barttorvik data by matching team names.

    Logs warnings for unmatched teams.
    """
    df = barttorvik_df.copy()

    aliases = defaultdict(set)
    for source, target in MANUAL_OVERRIDES.items():
        aliases[_normalize_name(source)].add(_normalize_name(target))
        aliases[_normalize_name(target)].add(_normalize_name(source))

    def find_id(name: object) -> str | None:
        if pd.isna(name):
            return None
        raw = str(name).strip().casefold()
        normalized = _normalize_name(raw)
        direct = mapping.get(raw) or mapping.get(normalized)
        if direct is not None:
            return direct
        matched = {mapping[alias] for alias in aliases.get(normalized, ()) if alias in mapping}
        return next(iter(matched)) if len(matched) == 1 else None

    resolved = df["team_name"].map(find_id)
    if "team_id" in df:
        explicit = df["team_id"].map(normalize_team_id)
        conflict = explicit.notna() & resolved.notna() & explicit.ne(resolved)
        if conflict.any():
            raise ValueError("Barttorvik team ID disagrees with the known team name")
        df["team_id"] = explicit.fillna(resolved)
    else:
        df["team_id"] = resolved

    unmatched = df[df["team_id"].isna()]
    if not unmatched.empty:
        logger.warning(
            "Could not match %d Barttorvik teams: %s",
            len(unmatched),
            unmatched["team_name"].tolist()[:10],
        )

    return df
