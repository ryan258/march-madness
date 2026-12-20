"""Fit matchup models and save their ordered feature schema and provenance."""

import hashlib
import json
import logging
import platform
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.model.dataset import DIFF_COLS

logger = logging.getLogger(__name__)


def _logistic_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])


def _fit_inputs(dataset: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if dataset.empty:
        raise ValueError("No validated matchup rows are available for fitting.")
    X = dataset[DIFF_COLS].to_numpy(dtype=float)
    y = dataset["team_1_win"].to_numpy()
    if not np.isfinite(X).all() or set(y) != {0, 1}:
        raise ValueError("Training needs finite matchup differences and both outcome classes.")
    return X, y


def _tuning_folds(dataset: pd.DataFrame, cv_folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    seasons = sorted(dataset["season"].unique())
    if cv_folds < 2:
        raise ValueError("Use at least two tuning folds.")
    if len(seasons) > 1:
        season = dataset["season"].to_numpy()
        return [
            (np.flatnonzero(season < year), np.flatnonzero(season == year))
            for year in seasons[1:][-cv_folds:]
        ]

    groups = dataset["game_id"]
    n_groups = groups.nunique()
    if n_groups < 2:
        return []
    return list(GroupKFold(n_splits=min(cv_folds, n_groups)).split(dataset, groups=groups))


def fit_logistic(dataset: pd.DataFrame, cv_folds: int = 5) -> Pipeline:
    """Tune on whole earlier seasons or, for one season, on grouped games."""
    X, y = _fit_inputs(dataset)
    folds = _tuning_folds(dataset, cv_folds)
    pipeline = _logistic_pipeline()
    if not folds:
        return pipeline.fit(X, y)
    grid = GridSearchCV(
        pipeline,
        {"clf__C": [0.01, 0.1, 1.0, 10.0]},
        cv=folds,
        scoring="neg_log_loss",
        error_score="raise",
    )
    grid.fit(X, y)
    logger.info("Best logistic C: %s", grid.best_params_["clf__C"])
    return grid.best_estimator_


def fit_xgboost(dataset: pd.DataFrame):
    """Fit the optional XGBoost alternative without changing files."""
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ValueError("Install the optional XGBoost dependency to use this model.") from exc

    X, y = _fit_inputs(dataset)
    model = XGBClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.1,
        random_state=42, eval_metric="logloss", n_jobs=1,
    )
    return model.fit(X, y)


def save_model(
    model,
    dataset: pd.DataFrame,
    model_dir: str | Path,
    model_type: str,
    metadata: dict | None = None,
) -> Path:
    """Store provenance with the model and provide a digest-checked sidecar."""
    filenames = {"logistic": "bracket_model.joblib", "xgboost": "bracket_model_xgb.joblib"}
    model_path = Path(model_dir) / filenames[model_type]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = model_path.with_suffix(".joblib.json")

    manifest = {
        **(metadata or {}),
        "schema_version": 1,
        "model_type": model_type,
        "feature_columns": DIFF_COLS,
        "training_seasons": sorted(int(season) for season in dataset["season"].unique()),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "coverage": dataset.attrs.get("coverage", {}),
    }
    model.march_madness_manifest_ = manifest
    with TemporaryDirectory(dir=model_path.parent, prefix=".model-") as pending:
        pending_model = Path(pending) / model_path.name
        pending_manifest = Path(pending) / manifest_path.name
        joblib.dump(model, pending_model)
        with pending_model.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        sidecar = {**manifest, "model_sha256": digest}
        pending_manifest.write_text(json.dumps(sidecar, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        pending_model.replace(model_path)
        pending_manifest.replace(manifest_path)
    return model_path


def train_logistic(
    dataset: pd.DataFrame,
    model_dir: str | Path,
    cv_folds: int = 5,
    *,
    metadata: dict | None = None,
) -> Pipeline:
    """Train and save the default logistic model."""
    model = fit_logistic(dataset, cv_folds)
    save_model(model, dataset, model_dir, "logistic", metadata)
    return model


def train_xgboost(
    dataset: pd.DataFrame,
    model_dir: str | Path,
    *,
    metadata: dict | None = None,
):
    """Train and save the optional XGBoost model."""
    model = fit_xgboost(dataset)
    save_model(model, dataset, model_dir, "xgboost", metadata)
    return model
