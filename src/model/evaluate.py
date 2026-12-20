"""Held-out season evaluation and calibration."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from src.data.tournament_field import tournament_field_from_results
from src.model.bracket import BracketBuilder, BracketTeam
from src.model.dataset import DIFF_COLS
from src.model.predict import symmetric_probabilities
from src.model.train import fit_logistic, fit_xgboost

logger = logging.getLogger(__name__)


def _metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(labels, probabilities >= 0.5)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "auc": float(roc_auc_score(labels, probabilities)) if len(np.unique(labels)) > 1 else None,
    }


class _SeedOnlyBracketModel:
    def __init__(self, model):
        self.model = model

    def predict_proba(self, values: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(values[:, [DIFF_COLS.index("seed_diff")]])


def _score_historical_brackets(
    results: pd.DataFrame,
    features: pd.DataFrame,
    season: int,
    model,
    seed_baseline,
    round_points: dict[int, int] | None,
) -> dict[str, int]:
    field = tournament_field_from_results(results, season)
    by_team = features.loc[features["season"].eq(season)].set_index("team_id").to_dict("index")
    teams = [
        BracketTeam(row.team_id, row.team_name, row.seed, by_team[row.team_id])
        for row in field.itertuples(index=False)
    ]
    games = results.loc[results["season"].eq(season) & results["round"].gt(0)]
    winners = games["team_1_id"].where(games["team_1_win"].eq(1), games["team_2_id"])
    actual = set(zip(games["round"], winners))

    def score(bracket_model) -> int:
        picks = BracketBuilder(bracket_model, round_points).build_bracket(teams)
        return sum(pick["points"] for pick in picks if (pick["round"], pick["winner_id"]) in actual)

    return {
        "bracket_points": score(model),
        "baseline_bracket_points": score(_SeedOnlyBracketModel(seed_baseline)),
    }


def _evaluate(
    dataset: pd.DataFrame,
    model_type: str,
    chronological: bool,
    results_data: pd.DataFrame | None = None,
    features: pd.DataFrame | None = None,
    round_points: dict[int, int] | None = None,
) -> dict:
    fit = {"logistic": fit_logistic, "xgboost": fit_xgboost}[model_type]
    seasons = sorted(dataset["season"].unique())
    if len(seasons) < 2:
        raise ValueError("Evaluation needs at least two complete seasons.")
    if (results_data is None) != (features is None):
        raise ValueError("Bracket evaluation needs both historical results and dated features.")

    results = []
    labels, predictions, baseline_predictions = [], [], []
    for season in seasons[1:] if chronological else seasons:
        season_values = dataset["season"]
        training = dataset.loc[season_values < season if chronological else season_values != season]
        test = dataset.loc[(season_values == season) & ~dataset["is_mirrored"]]
        y = test["team_1_win"].to_numpy()

        model = fit(training)
        model_probability = symmetric_probabilities(model, test[DIFF_COLS].to_numpy())

        seed_baseline = LogisticRegression(max_iter=1000, random_state=42)
        seed_baseline.fit(training[["seed_diff"]].to_numpy(), training["team_1_win"])
        baseline_probability = symmetric_probabilities(seed_baseline, test[["seed_diff"]].to_numpy())

        results.append({
            "season": int(season),
            "training_seasons": sorted(int(year) for year in training["season"].unique()),
            "n_games": len(test),
            **_metrics(y, model_probability),
            "baseline": _metrics(y, baseline_probability),
        })
        if results_data is not None:
            results[-1].update(_score_historical_brackets(
                results_data, features, int(season), model, seed_baseline, round_points,
            ))
        labels.extend(y)
        predictions.extend(model_probability)
        baseline_predictions.extend(baseline_probability)

    y_true = np.asarray(labels)
    y_prob = np.asarray(predictions)
    observed, predicted = calibration_curve(y_true, y_prob, n_bins=10)
    report = {
        "method": "walk_forward" if chronological else "leave_one_season_out",
        "n_games": len(y_true),
        "per_season": results,
        "aggregate": _metrics(y_true, y_prob),
        "baseline": _metrics(y_true, np.asarray(baseline_predictions)),
        "calibration": [
            {"predicted": float(x), "observed": float(y)}
            for x, y in zip(predicted, observed)
        ],
        "y_true": y_true,
        "y_prob": y_prob,
    }
    if results_data is not None:
        report.update(
            bracket_scope="Main draw with actual Opening Round entrants and configured scoring.",
            mean_bracket_points=float(np.mean([row["bracket_points"] for row in results])),
            mean_baseline_bracket_points=float(np.mean([row["baseline_bracket_points"] for row in results])),
        )
    return report


def walk_forward_cv(
    dataset: pd.DataFrame,
    model_type: str = "logistic",
    *,
    results: pd.DataFrame | None = None,
    features: pd.DataFrame | None = None,
    round_points: dict[int, int] | None = None,
) -> dict:
    """Test each season once using earlier seasons and count each game once."""
    return _evaluate(dataset, model_type, True, results, features, round_points)


def leave_one_season_out_cv(dataset: pd.DataFrame) -> dict:
    """Diagnostic season holdout that may train on seasons after the test season."""
    return _evaluate(dataset, "logistic", chronological=False)


def plot_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_path: str | Path,
    n_bins: int = 10,
) -> None:
    """Save a calibration plot for callers who prefer an image."""
    from matplotlib.figure import Figure

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    observed, predicted = calibration_curve(y_true, y_prob, n_bins=n_bins)
    fig = Figure(figsize=(12, 5), layout="constrained")
    calibration, histogram = fig.subplots(1, 2)
    calibration.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    calibration.plot(predicted, observed, "s-", label="Model")
    calibration.set(
        xlabel="Mean predicted probability", ylabel="Observed win rate", title="Calibration",
    )
    calibration.legend()
    histogram.hist(y_prob, bins=20, edgecolor="black")
    histogram.set(xlabel="Predicted probability", ylabel="Count", title="Predictions")
    fig.savefig(output_path, dpi=150)
    logger.info("Saved calibration plot to %s", output_path)
