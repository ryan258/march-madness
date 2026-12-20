"""Inference on new matchups."""

import numpy as np
import pandas as pd

from src.model.dataset import DIFF_COLS, build_matchup_diffs


def symmetric_probabilities(model, values: np.ndarray) -> np.ndarray:
    """Return complementary team-one probabilities for a batch of differences."""
    if list(getattr(model, "classes_", [0, 1])) != [0, 1]:
        raise ValueError("Model classes must be 0 and 1. Retrain the selected model.")
    probabilities = np.asarray(model.predict_proba(np.concatenate([values, -values])))
    if probabilities.shape != (2 * len(values), 2):
        raise ValueError("The model did not return one probability per outcome.")
    forward, reverse = np.split(probabilities[:, 1], 2)
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("The trained model returned an invalid probability.")
    return (forward + (1 - reverse)) / 2


def predict_matchup(
    model,
    team_1_features: dict | pd.Series,
    team_2_features: dict | pd.Series,
) -> float:
    """Return a matchup probability that complements when the teams are swapped."""
    expected = getattr(model, "n_features_in_", len(DIFF_COLS))
    if expected != len(DIFF_COLS):
        raise ValueError(f"Model expects {expected} inputs. Retrain for the current {len(DIFF_COLS)}.")
    diffs = build_matchup_diffs(
        team_1_features,
        team_2_features,
        seed_1=team_1_features.get("seed"),
        seed_2=team_2_features.get("seed"),
    )
    values = np.array([[diffs[column] for column in DIFF_COLS]])
    return float(symmetric_probabilities(model, values)[0])


def predict_all_matchups(
    model,
    features: pd.DataFrame,
    team_ids: list[str],
    seeds: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Predict possible pairs among teams with available features."""
    columns = ["team_1_id", "team_2_id", "team_1_win_prob"]
    if features.empty:
        return pd.DataFrame(columns=columns)
    seeds = seeds or {}
    feature_rows = features.copy()
    feature_rows["team_id"] = feature_rows["team_id"].astype(str)
    if "season" in feature_rows:
        feature_rows = feature_rows.sort_values("season", kind="stable")
    feature_rows = feature_rows.drop_duplicates("team_id", keep="last")
    rows = feature_rows.set_index("team_id").to_dict("index")
    ids = [str(team_id) for team_id in team_ids]
    results = []
    for i, first in enumerate(ids):
        for second in ids[i + 1:]:
            if first not in rows or second not in rows:
                continue
            first_features, second_features = rows[first].copy(), rows[second].copy()
            first_features["seed"] = seeds.get(first, first_features.get("seed"))
            second_features["seed"] = seeds.get(second, second_features.get("seed"))
            results.append({
                "team_1_id": first,
                "team_2_id": second,
                "team_1_win_prob": predict_matchup(model, first_features, second_features),
            })
    return pd.DataFrame(results, columns=columns)
