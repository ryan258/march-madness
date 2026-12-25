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
