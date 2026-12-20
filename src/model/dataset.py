"""Build and validate matchup differences for fitting and inference."""

import logging
import math
from collections.abc import Mapping

import pandas as pd

logger = logging.getLogger(__name__)

FEATURE_DIFF_SPECS = [
    ("efficiency_ratio", "efficiency_diff"),
    ("off_efficiency", "off_efficiency_diff"),
    ("def_efficiency", "def_efficiency_diff"),
    ("momentum", "momentum_diff"),
    ("sos", "sos_diff"),
    ("upset_propensity", "upset_diff"),
    ("adj_o", "adj_o_diff"),
    ("adj_d", "adj_d_diff"),
    ("adj_tempo", "adj_tempo_diff"),
    ("luck", "luck_diff"),
]

FEATURE_COLS = [feature for feature, _ in FEATURE_DIFF_SPECS]
DIFF_COLS = [
    "efficiency_diff", "off_efficiency_diff", "def_efficiency_diff",
    "momentum_diff", "sos_diff", "upset_diff", "seed_diff",
    "adj_o_diff", "adj_d_diff", "adj_tempo_diff", "luck_diff",
]
MATCHUP_COLUMNS = DIFF_COLS + ["team_1_win", "season", "round", "game_id", "is_mirrored"]


def build_matchup_diffs(
    team_1_features: Mapping[str, object],
    team_2_features: Mapping[str, object],
    seed_1: object = 8,
    seed_2: object = 8,
) -> dict[str, float]:
    """Compute the same finite deltas for training and prediction.

    A metric contributes zero difference when either side lacks a finite value.
    Zero is also the midpoint of a training set with both game orientations.
    """
    diffs = {
        diff: _difference(team_1_features.get(feature), team_2_features.get(feature))
        for feature, diff in FEATURE_DIFF_SPECS
    }
    diffs["seed_diff"] = _difference(seed_1, seed_2)
    return diffs


def _to_float(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _difference(left: object, right: object) -> float:
    first, second = _to_float(left), _to_float(right)
    if first is None or second is None:
        return 0.0
    value = first - second
    return value if math.isfinite(value) else 0.0


def _integers(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if not (numeric.notna() & numeric.mod(1).eq(0)).all():
        raise ValueError(f"{values.name} must contain whole numbers.")
    return numeric.astype(int)


def build_matchup_dataset(
    tournament_results: pd.DataFrame,
    features: pd.DataFrame,
    *,
    require_complete: bool = False,
) -> pd.DataFrame:
    """Join game outcomes to team features and keep a game ID through augmentation."""
    if tournament_results.empty or features.empty:
        return pd.DataFrame(columns=MATCHUP_COLUMNS)

    feature_rows = features.copy()
    feature_rows["team_id"] = feature_rows["team_id"].astype("string").str.strip()
    feature_rows["season"] = _integers(feature_rows["season"])
    if feature_rows["team_id"].isna().any() or feature_rows["team_id"].eq("").any():
        raise ValueError("Feature rows need a team ID.")
    if feature_rows.duplicated(["season", "team_id"]).any():
        raise ValueError("Feature data has duplicate team IDs within a season. Rebuild features.")
    feature_rows = feature_rows.set_index(["season", "team_id"]).to_dict("index")

    results = tournament_results.copy()
    results["season"] = _integers(results["season"])
    results["round"] = _integers(results["round"])
    if "walkover" in results:
        walkovers = results["walkover"].astype("string").str.strip().str.lower().fillna("")
        if not walkovers.isin(["", "false", "true", "0", "1"]).all():
            raise ValueError("Walkover must be true or false.")
        results = results.loc[~walkovers.isin(["true", "1"])]
    if not results["round"].between(0, 6).all():
        raise ValueError("Tournament rounds must be numbered 0 through 6.")
    if "game_id" not in results:
        # Programmatic callers may provide already validated games without provider IDs.
        results["game_id"] = [
            "/".join(sorted((str(first).strip(), str(second).strip())))
            for first, second in zip(results["team_1_id"], results["team_2_id"])
        ]
    results["game_id"] = results["game_id"].astype("string").str.strip()
    if (
        results["game_id"].isna().any()
        or results["game_id"].eq("").any()
        or results.duplicated(["season", "game_id"]).any()
    ):
        raise ValueError("Each game needs a unique ID within its season.")

    matched = []
    missing_teams = set()
    for game in results.to_dict("records"):
        season = game["season"]
        key_1 = (season, str(game["team_1_id"]).strip())
        key_2 = (season, str(game["team_2_id"]).strip())
        if key_1 == key_2:
            raise ValueError(f"Game {game['game_id']} must have two different teams.")
        team_1 = feature_rows.get(key_1)
        team_2 = feature_rows.get(key_2)
        if team_1 is None or team_2 is None:
            missing_teams.update(key for key in (key_1, key_2) if key not in feature_rows)
            continue
        winner = _to_float(game["team_1_win"])
        if winner not in (0, 1):
            raise ValueError(f"Game {game['game_id']} needs a binary winner label.")
        seed_1 = _to_float(game.get("seed_1"))
        seed_2 = _to_float(game.get("seed_2"))
        if any(seed is not None and seed not in range(1, 17) for seed in (seed_1, seed_2)):
            raise ValueError(f"Game {game['game_id']} has a seed outside 1–16.")
        matched.append({
            **build_matchup_diffs(team_1, team_2, seed_1, seed_2),
            "team_1_win": int(winner),
            "season": season,
            "round": game["round"],
            "game_id": game["game_id"],
            "is_mirrored": False,
        })

    if missing_teams:
        example = ", ".join(f"{season}/{team}" for season, team in sorted(missing_teams)[:8])
        message = (
            f"Features cover {len(matched)}/{len(results)} games. "
            f"Missing {len(missing_teams)} team-season rows, including {example}."
        )
        if require_complete:
            raise ValueError(message)
        logger.warning(message)

    originals = pd.DataFrame(matched, columns=MATCHUP_COLUMNS)
    mirrored = originals.copy()
    mirrored[DIFF_COLS] = -mirrored[DIFF_COLS]
    mirrored["team_1_win"] = 1 - mirrored["team_1_win"]
    mirrored["is_mirrored"] = True
    dataset = pd.concat([originals, mirrored], ignore_index=True)
    dataset.attrs["coverage"] = {"matched_games": len(matched), "requested_games": len(results)}
    return dataset
