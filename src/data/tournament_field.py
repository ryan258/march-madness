"""Validate official bracket slots and recover the main field from historical results."""

from collections.abc import Mapping
from pathlib import Path
from typing import BinaryIO, TextIO

import pandas as pd

FIELD_COLUMNS = ("season", "slot", "region", "team_id", "team_name", "seed")
ROUND_COUNTS = {1: 32, 2: 16, 3: 8, 4: 4, 5: 2, 6: 1}
RESULT_COLUMNS = (
    "season", "game_id", "round", "team_1_id", "team_1_name", "seed_1", "score_1",
    "team_2_id", "team_2_name", "seed_2", "score_2", "team_1_win",
)
REGIONAL_QUARTERS = (
    frozenset({1, 8, 9, 16}),
    frozenset({4, 5, 12, 13}),
    frozenset({2, 7, 10, 15}),
    frozenset({3, 6, 11, 14}),
)
REGIONAL_HALVES = (
    REGIONAL_QUARTERS[0] | REGIONAL_QUARTERS[1],
    REGIONAL_QUARTERS[2] | REGIONAL_QUARTERS[3],
)


class TournamentDataError(ValueError):
    """A tournament field or result does not satisfy its local data contract."""


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], label: str) -> None:
    missing = set(columns) - set(frame.columns)
    if missing:
        raise TournamentDataError(f"{label} is missing columns: {', '.join(sorted(missing))}.")


def _required_text(values: pd.Series) -> pd.Series:
    cleaned = values.astype("string").str.strip()
    if cleaned.isna().any() or cleaned.eq("").any():
        raise TournamentDataError(f"{values.name} cannot be blank.")
    return cleaned


def _required_int(values: pd.Series, minimum: int, maximum: int | None = None) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    valid = numeric.notna() & numeric.mod(1).eq(0) & numeric.ge(minimum)
    if maximum is not None:
        valid &= numeric.le(maximum)
    if not valid.all():
        limit = f"{minimum}–{maximum}" if maximum is not None else f"{minimum} or greater"
        raise TournamentDataError(f"{values.name} must contain whole numbers in the range {limit}.")
    return numeric.astype(int)


def _opening_game_count(season: int) -> int:
    return 12 if season >= 2027 else 4


def _validate_field(field: pd.DataFrame, season: int) -> pd.DataFrame:
    field = field.loc[:, list(FIELD_COLUMNS)].copy()
    if field.empty:
        raise TournamentDataError(f"No bracket field for {season}.")
    field["slot"] = _required_int(field["slot"], 1, 64)
    field["seed"] = _required_int(field["seed"], 1, 16)
    for name in ("region", "team_id", "team_name"):
        field[name] = _required_text(field[name])
    if field["team_id"].duplicated().any():
        raise TournamentDataError(f"Field for {season} contains a duplicate team ID.")

    slots = field.groupby("slot", sort=True)
    sizes = slots.size()
    if sizes.index.tolist() != list(range(1, 65)) or sizes.gt(2).any():
        raise TournamentDataError(f"Field for {season} must fill all 64 slots with one or two teams per slot.")
    if sizes.eq(2).sum() > _opening_game_count(season):
        raise TournamentDataError(f"Field for {season} has too many opening-round matchups.")
    if slots[["region", "seed"]].nunique().gt(1).any().any():
        raise TournamentDataError("The teams sharing an opening-round slot must have the same seed and region.")

    main = slots.first().reset_index()
    region_names: set[str] = set()
    for offset in range(0, 64, 16):
        block = main.iloc[offset:offset + 16]
        regions = block["region"].str.casefold().unique()
        if len(regions) != 1 or regions[0] in region_names:
            raise TournamentDataError("Each 16-slot block must have one distinct region.")
        region_names.add(regions[0])
        seeds = block["seed"].tolist()
        if sorted(seeds) != list(range(1, 17)) or any(
            seeds[i] + seeds[i + 1] != 17 for i in range(0, 16, 2)
        ):
            raise TournamentDataError("Each region must use seeds 1–16 and standard first-round seed pairings.")
        quarters = {frozenset(seeds[i:i + 4]) for i in range(0, 16, 4)}
        halves = {frozenset(seeds[i:i + 8]) for i in (0, 8)}
        if quarters != set(REGIONAL_QUARTERS) or halves != set(REGIONAL_HALVES):
            raise TournamentDataError("Slot order does not preserve the NCAA regional bracket paths.")

    return field.sort_values("slot", kind="stable").reset_index(drop=True)


def load_tournament_field(source: str | Path | TextIO | BinaryIO, season: int) -> pd.DataFrame:
    """Read an official local CSV field. Adjacent slots face off in round one."""
    try:
        field = pd.read_csv(source, dtype="string", keep_default_na=False)
    except (OSError, TypeError, ValueError) as exc:
        raise TournamentDataError(f"Could not read tournament field CSV. {exc}") from exc
    _require_columns(field, FIELD_COLUMNS, "Tournament field")
    field["season"] = _required_int(field["season"], 1)
    return _validate_field(field[field["season"].eq(season)], season)


def _validated_season(
    results: pd.DataFrame, season: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check result labels and reconstruct a verified historical field."""
    results = results.copy()
    for col in ("game_id", "team_1_id", "team_1_name", "team_2_id", "team_2_name"):
        results[col] = _required_text(results[col])
    for col in ("seed_1", "seed_2"):
        results[col] = _required_int(results[col], 1, 16)
    for col in ("score_1", "score_2"):
        results[col] = _required_int(results[col], 0)
    results["round"] = _required_int(results["round"], 0, 6)
    results["team_1_win"] = _required_int(results["team_1_win"], 0, 1)
    if results["game_id"].duplicated().any():
        raise TournamentDataError(f"{season} contains duplicate tournament game IDs.")

    if "game_date" in results:
        dates = pd.to_datetime(results["game_date"], format="mixed", errors="coerce", utc=True)
        supplied = results["game_date"].notna()
        if (supplied & (dates.isna() | dates.dt.year.ne(season))).any():
            raise TournamentDataError(f"{season} has an invalid or out-of-season game_date.")
        results["game_date"] = dates
    if "source" in results:
        results["source"] = results["source"].astype("string").str.strip()
        if results["source"].eq("").any():
            raise TournamentDataError(f"{season} has a blank results source.")

    if "walkover" in results:
        walkovers = results["walkover"].fillna(False).astype("string").str.casefold()
        if not walkovers.isin(("true", "false", "0", "1")).all():
            raise TournamentDataError(f"{season} contains an invalid walkover flag.")
        results["walkover"] = walkovers.isin(("true", "1"))
    else:
        results["walkover"] = False

    regular = results.loc[~results["walkover"]]
    winner_from_score = regular["score_1"].gt(regular["score_2"]).astype(int)
    if regular["score_1"].eq(regular["score_2"]).any() or not winner_from_score.eq(regular["team_1_win"]).all():
        raise TournamentDataError(f"{season} contains tied scores or conflicting winner labels.")
    walkover_scores = results.loc[results["walkover"], ["score_1", "score_2"]]
    if walkover_scores.ne(0).any().any():
        raise TournamentDataError(f"{season} walkovers must use 0–0 and an explicit advancing team.")

    counts = results["round"].value_counts().to_dict()
    opening_count = counts.pop(0, 0)
    if counts != ROUND_COUNTS or opening_count not in (0, _opening_game_count(season)):
        observed = results["round"].value_counts().sort_index().to_dict()
        raise TournamentDataError(f"{season} does not contain a complete tournament. Observed round counts {observed}.")

    game_tree: dict[int, dict[str, Mapping]] = {}
    entrants: dict[int, set[str]] = {}
    team_seeds: dict[str, int] = {}
    for round_num, rows in results.groupby("round", sort=True):
        games: dict[str, Mapping] = {}
        round_teams: set[str] = set()
        for game in rows.to_dict("records"):
            for position in (1, 2):
                team_id = game[f"team_{position}_id"]
                seed = game[f"seed_{position}"]
                if team_id in round_teams or team_seeds.setdefault(team_id, seed) != seed:
                    raise TournamentDataError(f"{season} has duplicate entrants or inconsistent seeds in round {round_num}.")
                round_teams.add(team_id)
            winner = game["team_1_id"] if game["team_1_win"] else game["team_2_id"]
            games[winner] = game
        game_tree[round_num] = games
        entrants[round_num] = round_teams

    for round_num in range(2, 7):
        if set(game_tree[round_num - 1]) != entrants[round_num]:
            raise TournamentDataError(f"{season} advancing teams disagree with round {round_num} results.")
    if opening_count:
        opening = game_tree[0]
        losers = entrants[0] - set(opening)
        if not opening.keys() <= entrants[1] or losers & entrants[1] or any(
            game["seed_1"] != game["seed_2"] for game in opening.values()
        ):
            raise TournamentDataError(f"{season} opening-round games disagree with the main field.")

    def ordered_first_round(round_num: int, game: Mapping) -> list[dict]:
        sides = sorted((1, 2), key=lambda side: (game[f"seed_{side}"], game[f"team_{side}_id"]))
        if round_num == 1:
            region = game.get("region")
            return [
                {
                    "season": season,
                    "region": str(region).strip() if pd.notna(region) else "",
                    "team_id": game[f"team_{side}_id"],
                    "team_name": game[f"team_{side}_name"],
                    "seed": game[f"seed_{side}"],
                }
                for side in sides
            ]
        first_round = []
        for side in sides:
            next_game = game_tree[round_num - 1][game[f"team_{side}_id"]]
            first_round.extend(ordered_first_round(round_num - 1, next_game))
        return first_round

    final = next(iter(game_tree[6].values()))
    field_rows = ordered_first_round(6, final)
    for offset in range(0, 64, 16):
        block = field_rows[offset:offset + 16]
        regions = {row["region"] for row in block if row["region"]}
        if len(regions) > 1:
            raise TournamentDataError(f"{season} regional names disagree with the game tree.")
        region = next(iter(regions), f"Region {offset // 16 + 1}")
        for index, row in enumerate(block, start=offset + 1):
            row.update(slot=index, region=region)
    return results, _validate_field(pd.DataFrame(field_rows), season)


def validate_tournament_results(results: pd.DataFrame) -> pd.DataFrame:
    """Normalize and validate complete seasons. Reject partial seasons and invalid labels."""
    _require_columns(results, RESULT_COLUMNS, "Tournament results")
    if results.empty:
        raise TournamentDataError("Tournament results contain no completed seasons.")
    results = results.copy()
    results["season"] = _required_int(results["season"], 1)
    seasons = [_validated_season(rows, season)[0] for season, rows in results.groupby("season")]
    return pd.concat(seasons, ignore_index=True)


def tournament_field_from_results(results: pd.DataFrame, season: int) -> pd.DataFrame:
    """Return the 64 main-field entrants in a topology consistent with completed results."""
    _require_columns(results, RESULT_COLUMNS, "Tournament results")
    season_values = _required_int(results["season"], 1)
    selected = results.loc[season_values.eq(season)].copy()
    if selected.empty:
        raise TournamentDataError(f"No validated tournament results for {season}.")
    selected["season"] = season
    return _validated_season(selected, season)[1]
