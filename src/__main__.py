"""Local commands for preparing data, checking status, and launching the app."""

import argparse
import hashlib
import logging
import os
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import yaml

from src.config import Config
from src.data.storage import load_parquet
from src.data.tournament_field import validate_tournament_results
from src.data.tournament_scraper import load_validated_tournament_results, scrape_tournament_results
from src.features.builder import SELECTION_DATES, build_features
from src.model.dataset import build_matchup_dataset
from src.model.evaluate import plot_calibration, walk_forward_cv
from src.model.train import train_logistic, train_xgboost


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, dtype={"team_id": str, "team_1_id": str, "team_2_id": str, "game_id": str})
    return load_parquet(path)


def _snapshot_cutoffs(
    features: pd.DataFrame, results: pd.DataFrame, *, demo_mode: bool = False,
) -> dict[str, str]:
    for column in ("feature_cutoff", "boxscore_last_game"):
        if column not in features:
            raise ValueError(f"Features are missing {column}. Rebuild dated features before training.")
    cutoffs = pd.to_datetime(features["feature_cutoff"], format="mixed", utc=True, errors="coerce")
    last_games = pd.to_datetime(features["boxscore_last_game"], format="mixed", utc=True, errors="coerce")
    if cutoffs.isna().any() or last_games.isna().any() or last_games.ge(cutoffs).any():
        raise ValueError("Every feature row needs a valid cutoff and an earlier last boxscore date.")
    if cutoffs.ne(cutoffs.dt.normalize()).any() or cutoffs.dt.year.ne(features["season"]).any():
        raise ValueError("Feature cutoffs must be at midnight UTC in the same season's calendar year.")
    if not demo_mode:
        latest = pd.to_datetime(features["season"].map(SELECTION_DATES), utc=True)
        if cutoffs.gt(latest).any():
            raise ValueError("Use a feature cutoff no later than midnight UTC on Selection Sunday.")

    advanced_columns = [col for col in ("adj_o", "adj_d", "adj_tempo", "luck") if col in features]
    has_advanced = features[advanced_columns].notna().any(axis=1)
    source_dates = features.get("advanced_as_of", pd.Series(pd.NaT, index=features.index))
    advanced_dates = pd.to_datetime(source_dates, format="mixed", utc=True, errors="coerce")
    missing_date = (has_advanced | source_dates.notna()) & advanced_dates.isna()
    if missing_date.any() or advanced_dates.ge(cutoffs).any():
        raise ValueError("Advanced features need valid snapshot dates before the feature cutoff.")
    season_cutoffs = cutoffs.groupby(features["season"])
    if season_cutoffs.nunique().ne(1).any():
        raise ValueError("Each training season needs exactly one feature cutoff.")
    by_season = season_cutoffs.first()
    if "game_date" not in results:
        raise ValueError("Training results need a game_date for every game to verify the feature cutoff.")
    game_dates = pd.to_datetime(results["game_date"], format="mixed", utc=True, errors="coerce")
    matching_cutoff = results["season"].map(by_season)
    if game_dates.isna().any() or matching_cutoff.isna().any() or game_dates.lt(matching_cutoff).any():
        raise ValueError("Results need valid game dates on or after the corresponding feature cutoff.")
    return {str(int(season)): value.isoformat() for season, value in by_season.items()}


def _fit(
    config: Config, features: pd.DataFrame, results: pd.DataFrame, model_type: str,
) -> pd.DataFrame:
    features = features.copy()
    seasons = pd.to_numeric(features["season"], errors="coerce")
    if not (seasons.between(1900, 2200) & seasons.mod(1).eq(0)).all():
        raise ValueError("Feature seasons must be whole ending years.")
    features["season"] = seasons.astype(int)
    training_features = features.loc[features["season"].isin(results["season"])].copy()
    training_features["team_id"] = training_features["team_id"].astype("string").str.strip()
    core_columns = ("off_efficiency", "def_efficiency", "efficiency_ratio", "momentum")
    missing = set(core_columns) - set(training_features.columns)
    if missing:
        raise ValueError(f"Features are missing required metrics: {', '.join(sorted(missing))}.")
    for column in core_columns:
        values = pd.to_numeric(training_features[column], errors="coerce")
        if values.isna().any() or values.isin([float("inf"), float("-inf")]).any():
            raise ValueError(f"Features need finite {column} values.")
        training_features[column] = values
    feature_cutoffs = _snapshot_cutoffs(training_features, results, demo_mode=config.demo_mode)
    dataset = build_matchup_dataset(results, training_features, require_complete=True)
    if dataset.empty:
        raise ValueError("No tournament outcomes matched the dated features.")
    metadata = {
        "feature_cutoffs": feature_cutoffs,
        "demo_mode": config.demo_mode,
        "tournament_sources": sorted(str(value) for value in results["source"].dropna().unique())
        if "source" in results else [],
    }

    if dataset["season"].nunique() >= 2:
        report = walk_forward_cv(
            dataset, model_type=model_type, results=results,
            features=training_features, round_points=config.round_points,
        )
        labels, probabilities = report.pop("y_true"), report.pop("y_prob")
        metadata["evaluation"] = report
        key = hashlib.sha256(labels.tobytes() + probabilities.tobytes()).hexdigest()[:16]
        image = f"calibration_{model_type}_{key}.png"
        try:
            plot_calibration(labels, probabilities, config.models_path / image)
        except ImportError:
            logging.info("Calibration values saved in the model manifest. Install matplotlib for a PNG.")
        else:
            metadata["calibration_image"] = image
        print(
            f"Held-out games {report['n_games']}. "
            f"Model log loss {report['aggregate']['log_loss']:.3f}. "
            f"Seed baseline {report['baseline']['log_loss']:.3f}."
        )
    else:
        print("Training covers one season. Held-out season evaluation needs at least two.")

    train = {"logistic": train_logistic, "xgboost": train_xgboost}[model_type]
    train(dataset, config.models_path, metadata=metadata)
    print(f"Saved {model_type} model and provenance in {config.models_path}.")
    return training_features


def _prepare(config: Config, args: argparse.Namespace) -> None:
    if args.seasons:
        config = replace(config, seasons=args.seasons)
    requested = set(config.seasons) - {2020}
    if not requested:
        raise ValueError("Select at least one season with tournament games.")
    results_path = config.tournament_data_path / "tournament_results.parquet"
    if args.results:
        results = validate_tournament_results(_read_table(args.results))
    elif args.refresh:
        results = scrape_tournament_results(config, force_refresh=True)
    else:
        results = load_validated_tournament_results(results_path)

    results = results.loc[results["season"].isin(requested)].copy()
    missing_seasons = requested - set(results["season"].unique())
    if missing_seasons:
        raise ValueError(f"Validated tournament results are missing for {sorted(missing_seasons)}.")

    if args.features:
        features = _read_table(args.features)
    else:
        features = build_features(config, refresh_raw=args.refresh, allow_network=args.refresh)
    fitted_features = _fit(config, features, results, args.model)

    if args.results:
        from src.data.tournament_scraper import save_validated_tournament_results

        save_validated_tournament_results(results, results_path)
    if args.features:
        from src.features.builder import save_feature_snapshot

        output = config.processed_data_path / "features.parquet"
        if args.features.resolve() != output.resolve():
            save_feature_snapshot(fitted_features.drop(columns="feature_build_key", errors="ignore"), output)


def _status(config: Config) -> None:
    path = config.tournament_data_path / "tournament_results.parquet"
    try:
        results = load_validated_tournament_results(path)
    except (ValueError, OSError) as error:
        print(error)
    else:
        print(f"Validated tournaments for {sorted(results['season'].unique().tolist())}.")
    feature_path = config.processed_data_path / "features.parquet"
    print(f"Features {'available' if feature_path.is_file() else 'missing'} at {feature_path}.")
    models = sorted(path.name for path in config.models_path.glob("*.joblib"))
    print(f"Models {', '.join(models) if models else 'missing'}.")
    print(f"Fields in {config.field_data_path}. Saved brackets in {config.runs_path}.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.yaml")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="Inspect local artifacts.")
    commands.add_parser("app", help="Launch Streamlit on localhost.")
    commands.add_parser("demo", help="Create an isolated synthetic offline example.")
    features = commands.add_parser("features", help="Build dated features from cached boxscores.")
    features.add_argument("--refresh", action="store_true", help="Fetch boxscores for configured seasons.")
    prepare = commands.add_parser("prepare", help="Validate inputs, evaluate, and train the model.")
    prepare.add_argument("--seasons", type=int, nargs="+", help="Train on these complete historical seasons.")
    prepare.add_argument("--results", type=Path, help="Import validated historical results CSV or Parquet.")
    prepare.add_argument("--features", type=Path, help="Use an already dated feature CSV or Parquet.")
    prepare.add_argument("--model", choices=("logistic", "xgboost"), default="logistic")
    prepare.add_argument("--refresh", action="store_true", help="Fetch tournament results and raw boxscores.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        config = Config.load(args.config)
        if args.command == "status":
            _status(config)
        elif args.command == "app":
            from streamlit.web.cli import main as streamlit_main

            os.environ["MARCH_MADNESS_CONFIG"] = str(args.config.resolve())
            app = Path(__file__).resolve().parent / "app" / "streamlit_app.py"
            streamlit_main.main(
                args=[
                    "run", str(app), "--server.address", "127.0.0.1",
                    "--server.headless", "true", "--browser.gatherUsageStats", "false",
                ],
                standalone_mode=False,
            )
        elif args.command == "demo":
            from src.demo import make_demo

            demo_config, demo_features, demo_results = make_demo(args.config)
            _fit(Config.load(demo_config), demo_features, demo_results, "logistic")
            print(f"Synthetic demo is ready. Open with python -m src --config {str(demo_config)!r} app")
        elif args.command == "features":
            result = build_features(config, refresh_raw=args.refresh, allow_network=args.refresh)
            print(f"Prepared {len(result)} dated team-season feature rows.")
        else:
            _prepare(config, args)
    except (ImportError, KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as error:
        print(f"March Madness: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
