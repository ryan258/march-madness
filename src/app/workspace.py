"""Local field, bracket, and saved-run helpers for the Streamlit app."""

import hashlib
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd

from src.data.public_picks import field_pick_percentages
from src.model.bracket import BracketTeam
from src.model.predict import predict_matchup


def file_signature(path: Path) -> tuple[int, int, int] | None:
    """Use the underlying file identity and revision as an app cache key."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_mtime_ns, stat.st_size


def file_digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def field_path(directory: Path, season: int) -> Path:
    return directory / f"field_{season}.csv"


def save_field(directory: Path, season: int, field: pd.DataFrame) -> Path:
    path = field_path(directory, season)
    _write_atomic(path, field.to_csv(index=False))
    return path


def save_run(directory: Path, run: dict) -> Path:
    """Persist a full result before the user leaves the current app session."""
    now = datetime.now(timezone.utc)
    filename = f"{run['season']}-{now:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}.json"
    path = directory / filename
    record = {**run, "schema_version": 1, "saved_at": now.isoformat(timespec="seconds")}
    _write_atomic(path, json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return path


def load_run(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        run = json.load(file)
    if not isinstance(run, dict) or run.get("schema_version") != 1:
        raise ValueError("This file is not a supported saved bracket.")
    required = {"season", "strategy", "saved_at", "picks", "play_ins", "provenance"}
    if not required <= run.keys() or not isinstance(run["picks"], list) or not run["picks"]:
        raise ValueError("This saved bracket is incomplete.")
    if not isinstance(run["play_ins"], list) or not isinstance(run["provenance"], dict):
        raise ValueError("This saved bracket has invalid play-in or source data.")
    pick_fields = {"slot", "round", "team_1", "team_2", "winner", "win_prob", "ev", "advance_prob"}
    if any(not isinstance(pick, dict) or not pick_fields <= pick.keys() for pick in run["picks"]):
        raise ValueError("This saved bracket has an incomplete pick.")
    return run


def _write_atomic(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".tmp-", delete=False
        ) as file:
            temporary = Path(file.name)
            file.write(contents)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def team_labels(features: pd.DataFrame, field: pd.DataFrame | None) -> pd.DataFrame:
    """Build a searchable lookup using validated field names when available."""
    lookup = features[["team_id"]].copy()
    lookup["team_id"] = lookup["team_id"].astype(str)
    lookup["team_name"] = (
        features["team_name"].astype("string").str.strip().replace("", pd.NA)
        if "team_name" in features else pd.NA
    )
    if field is not None:
        field_names = field.set_index("team_id")["team_name"]
        lookup["team_name"] = lookup["team_id"].map(field_names).fillna(lookup["team_name"])
        lookup["seed"] = lookup["team_id"].map(field.set_index("team_id")["seed"])
    else:
        lookup["seed"] = pd.NA
    lookup["team_name"] = lookup["team_name"].fillna("Team " + lookup["team_id"])
    return lookup.set_index("team_id")


def build_field_teams(
    field: pd.DataFrame,
    features: pd.DataFrame,
    model,
    ownership: pd.DataFrame | None = None,
    *,
    include_ownership: bool = False,
) -> tuple[list[BracketTeam], list[dict], dict[str, set[int]]]:
    """Resolve pending slots with head-to-head predictions and record the choices."""
    by_id = features.assign(team_id=features["team_id"].astype(str)).set_index("team_id")
    missing = field[~field["team_id"].isin(by_id.index)]
    if not missing.empty:
        examples = ", ".join(missing["team_name"].head(5))
        raise ValueError(f"Features are missing for {len(missing)} field teams ({examples}). Build features for this season.")

    teams = []
    play_ins = []
    for slot, candidates in field.groupby("slot", sort=True):
        options = []
        for candidate in candidates.itertuples(index=False):
            row = by_id.loc[candidate.team_id].dropna().to_dict()
            viable = row.get("champion_viable")
            options.append(BracketTeam(
                candidate.team_id, candidate.team_name, int(candidate.seed),
                row, champion_viable=None if viable is None else bool(viable),
            ))
        winner = options[0]
        if len(options) == 2:
            first, second = options
            probability = predict_matchup(
                model,
                {**first.features, "seed": first.seed},
                {**second.features, "seed": second.seed},
            )
            winner = first if probability >= 0.5 else second
            play_ins.append({
                "slot": f"PI-S{slot}", "round": 0,
                "team_1": str(first), "team_2": str(second), "winner": str(winner),
                "team_1_id": first.team_id, "team_2_id": second.team_id,
                "winner_id": winner.team_id,
                "win_prob": probability if winner is first else 1 - probability,
            })
        teams.append(winner)

    supplied = {}
    if include_ownership:
        field_teams = [(team.team_id, team.name, team.seed) for team in teams]
        estimates, supplied = field_pick_percentages(field_teams, ownership)
        for team in teams:
            team.public_pick_pct = estimates[team.team_id]
    return teams, play_ins, supplied


def matchup_rows(features: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    merged = features.assign(team_id=features["team_id"].astype(str)).drop(
        columns=["team_name", "seed"], errors="ignore"
    )
    return merged.join(labels, on="team_id", validate="one_to_one")


def usable_tempo(team: BracketTeam) -> bool:
    try:
        value = float(team.features.get("adj_tempo"))
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(value) and value > 0


def picks_csv(run: dict) -> str:
    """Return both play-in projections and main-bracket picks as spreadsheet-safe CSV."""
    rows = [{"type": "Play-in projection", **pick} for pick in run["play_ins"]]
    rows.extend({"type": "Bracket pick", **pick} for pick in run["picks"])
    table = pd.DataFrame(rows)
    for column in table.select_dtypes(include=["object", "string"]):
        table[column] = table[column].map(_spreadsheet_cell)
    return table.to_csv(index=False)


def _spreadsheet_cell(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value
