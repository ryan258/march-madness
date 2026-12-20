"""Local Streamlit app for NCAA men's tournament predictions."""

import hashlib
import io
import json
import os
import pickle
import sys
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app.workspace import (
    build_field_teams, field_path, file_digest, file_signature, load_run,
    matchup_rows, picks_csv, save_field, save_run, team_labels, usable_tempo,
)
from src.app.pool_panel import render_pool_comparison
from src.config import Config
from src.data.barttorvik_client import BarttorvikClient, normalize_barttorvik_data
from src.data.public_picks import PublicPicksLoader
from src.data.storage import load_parquet
from src.data.team_mapping import normalize_team_id
from src.data.tournament_field import load_tournament_field, tournament_field_from_results
from src.data.tournament_scraper import load_validated_tournament_results
from src.features.advanced_metrics import compute_advanced_metrics
from src.model.bracket import BracketBuilder, LeverageBracketBuilder
from src.model.dataset import DIFF_COLS
from src.model.predict import predict_matchup
from src.model.tiebreaker import predict_championship_total

ROUND_NAMES = {
    1: "First Round", 2: "Second Round", 3: "Sweet 16",
    4: "Elite Eight", 5: "Final Four", 6: "Championship",
}
METRIC_LABELS = {
    "efficiency_ratio": "Efficiency ratio",
    "off_efficiency": "Offensive efficiency",
    "def_efficiency": "Defensive efficiency",
    "momentum": "Momentum",
    "sos": "Opponent-weighted margin",
    "upset_propensity": "Upset propensity",
    "adj_o": "Adjusted offense",
    "adj_d": "Adjusted defense",
    "adj_tempo": "Adjusted tempo",
    "luck": "Luck",
}
STRATEGIES = {"pure_ev": "Pure EV", "leverage": "Leverage", "hybrid": "Hybrid"}
ARTIFACT_ERRORS = (
    OSError, ValueError, TypeError, KeyError, ImportError, EOFError, AttributeError,
    pickle.UnpicklingError, yaml.YAMLError,
)


@st.cache_data
def load_config(path: Path, signature: tuple[int, int, int]) -> Config:
    return Config.load(path)


@st.cache_data
def load_features(path: Path, signature: tuple[int, int, int]) -> pd.DataFrame:
    features = load_parquet(path)
    if not {"team_id", "season"} <= set(features.columns):
        raise ValueError("Features need team_id and season columns.")
    features["team_id"] = features["team_id"].astype("string").str.strip()
    features["season"] = pd.to_numeric(features["season"], errors="raise").astype(int)
    if features["team_id"].isna().any() or features["team_id"].eq("").any():
        raise ValueError("Feature data contains missing team IDs.")
    if features.duplicated(["team_id", "season"]).any():
        raise ValueError("Feature data contains duplicate team-season rows.")
    return features


@st.cache_data
def load_tournament_results(path: Path, signature: tuple[int, int, int]) -> pd.DataFrame:
    return load_validated_tournament_results(path)


@st.cache_resource
def load_model(path: Path, signature: tuple[int, int, int]):
    model = joblib.load(path)
    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError("The selected model does not provide predict_proba.")
    if getattr(model, "n_features_in_", len(DIFF_COLS)) != len(DIFF_COLS):
        raise ValueError("The model has a different feature count. Retrain it with the current pipeline.")
    return model


@st.cache_data
def _artifact_digest(path: Path, signature: tuple[int, int, int]) -> str:
    digest = file_digest(path)
    if file_signature(path) != signature:
        raise ValueError(f"{path.name} changed while loading. Try again.")
    return digest


def _read_manifest(model_path: Path, model_digest: str, model) -> tuple[dict, str | None]:
    path = model_path.with_name(model_path.name + ".json")
    sidecar_error = None
    if path.is_file():
        try:
            with path.open(encoding="utf-8") as file:
                manifest = json.load(file)
            if not isinstance(manifest, dict) or manifest.get("model_sha256") != model_digest:
                raise ValueError("Model metadata does not match the model file.")
            _check_manifest(manifest)
            return manifest, None
        except (OSError, ValueError) as error:
            sidecar_error = error
    embedded = getattr(model, "march_madness_manifest_", None)
    if embedded is not None:
        _check_manifest(embedded)
        return embedded, "Using the training record embedded in the model. Its separate metadata file is missing or stale."
    if sidecar_error is not None:
        raise ValueError(f"{sidecar_error} Retrain this model to replace both files.")
    return {}, None


def _check_manifest(manifest):
    if not isinstance(manifest, dict) or manifest.get("feature_columns") != DIFF_COLS:
        raise ValueError("Model metadata uses an incompatible feature order.")
    if not isinstance(manifest.get("training_seasons", []), list):
        raise ValueError("Model metadata contains invalid training seasons.")


def _feature_cutoff(features: pd.DataFrame) -> str | None:
    if "feature_cutoff" not in features or features.empty:
        return None
    dates = pd.to_datetime(features["feature_cutoff"], utc=True, errors="coerce")
    if dates.isna().any() or dates.nunique() != 1:
        raise ValueError("This season must have one valid feature cutoff. Rebuild its features.")
    return dates.iloc[0].isoformat()


def _select_field(config: Config, season: int) -> tuple[pd.DataFrame | None, dict]:
    local_path = field_path(config.field_data_path, season)
    st.subheader("Tournament field")
    with st.expander("Import or replace the field CSV"):
        st.caption(
            "Required columns are season, slot, region, team_id, team_name, and seed. "
            "Use slots 1–64 in bracket order and team IDs that match your features. "
            "An unresolved Opening Round game uses two rows in the same slot."
        )
        with st.form("field_import"):
            upload = st.file_uploader(f"Field CSV for {season}", type="csv")
            submit = st.form_submit_button("Validate and save field")
        if submit:
            if upload is None:
                st.warning("Choose a field CSV first.")
            else:
                try:
                    field = load_tournament_field(io.BytesIO(upload.getvalue()), season)
                    save_field(config.field_data_path, season, field)
                    st.success(f"Saved the {season} field.")
                except ARTIFACT_ERRORS as error:
                    st.error(f"Field could not be saved. {error}")

    if local_path.is_file():
        try:
            contents = local_path.read_bytes()
            field = load_tournament_field(io.BytesIO(contents), season)
            slots = field["slot"].nunique()
            st.write(f"{season} imported field · {slots} slots · {len(field) - slots} pending play-ins")
            return field, {
                "kind": "Imported field", "filename": local_path.name, "sha256": hashlib.sha256(contents).hexdigest(),
            }
        except ARTIFACT_ERRORS as error:
            st.error(f"Saved field could not be read. Import a corrected field CSV. {error}")
            return None, {}

    results_path = config.tournament_data_path / "tournament_results.parquet"
    try:
        signature = file_signature(results_path)
        if signature is not None:
            results = load_tournament_results(results_path, signature)
            if season in results["season"].unique():
                field = tournament_field_from_results(results, season)
                st.write(f"{season} historical replay · 64 main-draw entrants after the actual Opening Round")
                return field, {
                    "kind": "Historical field", "filename": results_path.name,
                    "opening_round": "Actual results",
                    "sha256": _artifact_digest(results_path, signature),
                }
    except ARTIFACT_ERRORS as error:
        st.warning(f"Historical results are unavailable. Import a field CSV or rebuild the results. {error}")
    st.info(f"Import the {season} field to generate a bracket.")
    return None, {}


def main():
    st.set_page_config(page_title="March Madness Predictor", layout="wide")
    st.title("March Madness Bracket Predictor")
    config_path = Path(os.environ.get("MARCH_MADNESS_CONFIG", PROJECT_ROOT / "config.yaml")).resolve()
    try:
        signature = file_signature(config_path)
        if signature is None:
            raise FileNotFoundError(config_path)
        config = load_config(config_path, signature)
    except ARTIFACT_ERRORS as error:
        st.error(f"Configuration could not be loaded. Check config.yaml. {error}")
        return
    demo_mode = getattr(config, "demo_mode", False)
    if demo_mode:
        st.warning("Synthetic demo. Teams, results, and predictions are for exploring the workflow.")

    feature_path = config.processed_data_path / "features.parquet"
    features = pd.DataFrame()
    model = None
    manifest = {}
    feature_signature = None
    model_signature = None
    with st.sidebar:
        st.header("Settings")
        try:
            feature_signature = file_signature(feature_path)
            if feature_signature is not None:
                features = load_features(feature_path, feature_signature)
            if features.empty:
                st.warning("No features are available. Run the prepare command from the repository.")
                st.code("python -m src prepare", language="bash")
        except ARTIFACT_ERRORS as error:
            st.error(f"Features could not be loaded. Rebuild them. {error}")

        feature_seasons = set(features["season"].unique()) if not features.empty else set()
        saved_seasons = {
            int(path.stem.removeprefix("field_"))
            for path in config.field_data_path.glob("field_*.csv")
            if path.stem.removeprefix("field_").isdigit()
        }
        seasons = sorted(set(config.seasons) | feature_seasons | saved_seasons | {date.today().year + 1}, reverse=True)
        default_season = max(saved_seasons or feature_seasons or set(config.seasons) or set(seasons))
        season = int(st.selectbox("Season ending year", seasons, index=seasons.index(default_season)))
        model_files = sorted(config.models_path.glob("*.joblib"), key=lambda path: (path.name != "bracket_model.joblib", path.name))
        model_path = st.selectbox("Model", model_files, format_func=lambda path: path.name)
        if model_path is None:
            st.info("Train a model to generate predictions.")
        else:
            try:
                model_signature = file_signature(model_path)
                if model_signature is None:
                    raise FileNotFoundError(model_path)
                model_digest = _artifact_digest(model_path, model_signature)
                loaded_model = load_model(model_path, model_signature)
                manifest, notice = _read_manifest(model_path, model_digest, loaded_model)
                model = loaded_model
                if not manifest:
                    st.warning("Legacy model. Training seasons and evaluation are unavailable.")
                elif notice:
                    st.warning(notice)
            except ARTIFACT_ERRORS as error:
                st.error(f"Model could not be loaded. {error}")

        saved_runs = sorted(config.runs_path.glob("*.json"), reverse=True)
        saved_path = st.selectbox(
            "Open a saved bracket", [None, *saved_runs],
            format_func=lambda path: path.stem if path else "Choose a saved run",
        )

    if saved_path is not None:
        with st.expander("Saved bracket", expanded=True):
            _show_saved_run(saved_path, "archive")

    season_features = features[features["season"] == season] if not features.empty else features
    cutoff = None
    latest_boxscore = None
    if season_features.empty:
        st.info(f"No feature rows for {season}. You can import a field or open a saved bracket now.")
    else:
        try:
            cutoff = _feature_cutoff(season_features)
        except ValueError as error:
            st.error(str(error))
            season_features = pd.DataFrame()
        if cutoff:
            st.caption(f"{len(season_features)} feature rows from before {cutoff}.")
            if "boxscore_last_game" in season_features:
                timestamps = pd.to_datetime(
                    season_features["boxscore_last_game"], format="mixed", utc=True, errors="coerce",
                )
                latest = timestamps.max()
                if pd.notna(latest):
                    latest_boxscore = latest.isoformat()
                    st.caption(f"Latest boxscore used {latest_boxscore}.")
        elif not season_features.empty:
            st.warning("The feature artifact has no verified cutoff. Rebuild it to enable bracket generation.")
    if season in manifest.get("training_seasons", []):
        st.warning(f"The selected model trained on {season}. Predictions for this season are an in-sample replay.")

    field, field_source = _select_field(config, season)
    labels = team_labels(season_features, field) if not season_features.empty else pd.DataFrame()
    provenance = {
        "field": field_source,
        "model": model_path.name if model_path else None,
        "model_type": manifest.get("model_type"),
        "trained_at": manifest.get("trained_at"),
        "training_seasons": manifest.get("training_seasons"),
        "feature_cutoff": cutoff,
        "boxscore_last_game": latest_boxscore,
        "round_points": config.round_points,
        "synthetic_demo": demo_mode,
    }
    artifacts = ((feature_path, feature_signature), (model_path, model_signature))

    bracket, stats, matchup, performance, pool = st.tabs([
        "Bracket View", "Team Stats", "Matchup Explorer", "Model Performance", "Pool Optimizer",
    ])
    with bracket:
        render_bracket_tab(config, season, season_features, field, model, provenance, artifacts)
    with stats:
        render_team_stats_tab(season_features, labels)
    with matchup:
        render_matchup_tab(season_features, model, labels)
    with performance:
        render_model_performance_tab(config, model, manifest)
    with pool:
        render_pool_optimizer_tab(
            config, season, season_features, field, labels, model, provenance, artifacts,
        )


def render_bracket_tab(config, season, features, field, model, provenance, artifacts):
    st.header("Bracket View")
    if field is not None and model is not None and not features.empty and provenance["feature_cutoff"]:
        if st.button("Generate bracket", key="generate_pure"):
            _generate(
                config, season, features, field, model, "pure_ev", provenance, artifacts,
                key="pure",
            )
    else:
        st.info("Generate picks using a validated field, dated features, and a trained model.")
    _show_recent_run(config, "pure")


def render_team_stats_tab(features: pd.DataFrame, labels: pd.DataFrame):
    st.header("Team Stats")
    if features.empty:
        st.info("No feature data is available for this season.")
        return
    rows = matchup_rows(features, labels)
    search = st.text_input("Search by team name, ID, or seed", key="team_search").strip()
    if search:
        term = search.removeprefix("#")
        matches = rows["team_name"].str.contains(search, case=False, regex=False)
        matches |= rows["team_id"].str.contains(search, regex=False)
        if term.isdecimal() and len(term) <= 2:
            matches |= rows["seed"].eq(int(term)).fillna(False)
        rows = rows[matches]

    metrics = [column for column in METRIC_LABELS if column in rows and rows[column].notna().any()]
    sort_options = ["team_name", "seed", *metrics]
    sort = st.selectbox(
        "Sort by", sort_options,
        format_func=lambda value: METRIC_LABELS.get(value, {"team_name": "Team name", "seed": "Seed"}.get(value, value)),
    )
    ascending = st.checkbox("Ascending order", value=True)
    visible = rows[["team_name", "seed", "team_id", *metrics]].sort_values(sort, ascending=ascending)
    st.dataframe(
        visible.rename(columns={"team_name": "Team", "seed": "Seed", "team_id": "Team ID", **METRIC_LABELS}),
        use_container_width=True, hide_index=True,
    )
    st.caption(f"{len(visible)} matching teams.")
    if metrics and st.checkbox("Show a feature distribution"):
        column = st.selectbox("Feature", metrics, format_func=METRIC_LABELS.get)
        distribution = rows[column].value_counts(bins=20, sort=False)
        distribution.index = distribution.index.map(str)
        st.bar_chart(distribution.rename("Team count"))
        st.dataframe(
            rows[column].describe().rename(METRIC_LABELS[column]).to_frame(),
            use_container_width=True,
        )


def render_matchup_tab(features: pd.DataFrame, model, labels: pd.DataFrame):
    st.header("Matchup Explorer")
    if len(features) < 2 or model is None:
        st.info("Load team features and a trained model to compare matchups.")
        return
    rows = matchup_rows(features, labels).sort_values("team_name").set_index("team_id")

    def label(team_id):
        row = rows.loc[team_id]
        seed = f" · seed {int(row['seed'])}" if pd.notna(row["seed"]) else ""
        return f"{row['team_name']}{seed} · ID {team_id}"

    left, right = st.columns(2)
    team_1 = left.selectbox("First team", rows.index, format_func=label, key="t1")
    team_2 = right.selectbox("Second team", rows.index, index=1, format_func=label, key="t2")
    if team_1 == team_2:
        st.info("Choose two different teams.")
        return
    first, second = rows.loc[team_1], rows.loc[team_2]
    first_values, second_values = first.dropna().to_dict(), second.dropna().to_dict()
    if "seed" not in first_values or "seed" not in second_values:
        first_values.pop("seed", None)
        second_values.pop("seed", None)
        st.caption("Seed is unavailable for this comparison. The model uses an equal seed for both teams.")
    try:
        probability = predict_matchup(model, first_values, second_values)
    except ARTIFACT_ERRORS as error:
        st.error(f"Matchup could not be calculated. {error}")
        return
    left.metric(label(team_1), f"{probability:.1%}")
    right.metric(label(team_2), f"{1 - probability:.1%}")
    cols = [col for col in METRIC_LABELS if col in rows]
    comparison = pd.DataFrame({
        "Feature": [METRIC_LABELS[col] for col in cols],
        label(team_1): [first[col] for col in cols],
        label(team_2): [second[col] for col in cols],
    })
    st.dataframe(comparison, use_container_width=True, hide_index=True)
    if cols and st.checkbox("Show feature percentiles"):
        comparable = [col for col in cols if pd.notna(first[col]) and pd.notna(second[col])]
        if comparable:
            percentiles = (rows[comparable].rank(pct=True) * 100).loc[[team_1, team_2]]
            percentiles = percentiles.rename(index=label, columns=METRIC_LABELS).T
            st.caption("Percentiles show the relative size of each value within this season.")
            st.dataframe(percentiles.round(1), use_container_width=True)


def render_model_performance_tab(config: Config, model, manifest: dict):
    st.header("Model Performance")
    if model is None:
        st.info("Select a compatible trained model.")
        return
    evaluation = manifest.get("evaluation") or {}
    aggregate = evaluation.get("aggregate")
    if aggregate:
        table = pd.DataFrame({"Model": aggregate, "Seed baseline": evaluation.get("baseline") or {}})
        st.subheader("Held-out results")
        if evaluation.get("method"):
            st.caption(evaluation["method"])
        st.dataframe(table, use_container_width=True)
        if evaluation.get("per_season"):
            season_table = pd.DataFrame(evaluation["per_season"]).rename(columns={
                "bracket_points": "Model bracket points",
                "baseline_bracket_points": "Seed bracket points",
            })
            st.dataframe(season_table, use_container_width=True, hide_index=True)
        if evaluation.get("bracket_scope"):
            st.caption(evaluation["bracket_scope"])
        model_points = evaluation.get("mean_bracket_points")
        seed_points = evaluation.get("mean_baseline_bracket_points")
        if model_points is not None and seed_points is not None:
            first, second = st.columns(2)
            first.metric("Mean model bracket points", f"{model_points:.1f}")
            second.metric("Mean seed bracket points", f"{seed_points:.1f}")
    else:
        st.info("No held-out metrics are recorded for the selected model.")

    calibration = pd.DataFrame(evaluation.get("calibration") or [])
    image = manifest.get("calibration_image")
    if {"predicted", "observed"} <= set(calibration.columns):
        st.subheader("Calibration")
        calibration["Perfect calibration"] = calibration["predicted"]
        st.line_chart(calibration.set_index("predicted")[["observed", "Perfect calibration"]])
        st.dataframe(calibration[["predicted", "observed"]], use_container_width=True, hide_index=True)
    elif isinstance(image, str) and Path(image).name == image:
        image_path = config.models_path / image
        if image_path.is_file():
            st.image(str(image_path), caption="Calibration plot for the selected model's recorded evaluation.")

    classifier = getattr(model, "named_steps", {}).get("clf")
    coefficients = getattr(classifier, "coef_", [])
    if len(coefficients) == 1 and len(coefficients[0]) == len(DIFF_COLS):
        importance = pd.DataFrame({"Feature": DIFF_COLS, "Coefficient": coefficients[0]})
        importance = importance.sort_values("Coefficient", key=lambda values: values.abs(), ascending=False)
        st.subheader("Selected model coefficients")
        st.dataframe(importance, use_container_width=True, hide_index=True)


def render_pool_optimizer_tab(
    config, season, features, field, labels, model, provenance, artifacts,
):
    st.header("Pool Optimizer")
    st.caption("Leverage and Hybrid balance expected points with estimated public ownership.")
    if field is None or model is None or features.empty or not provenance["feature_cutoff"]:
        st.info("Generate picks using a validated field, dated features, and a trained model.")
        _show_recent_run(config, "pool")
        render_pool_comparison(config, season)
        return

    options = list(STRATEGIES)
    strategy = st.selectbox(
        "Strategy", options, format_func=STRATEGIES.get,
        index=options.index(config.pool.strategy) if config.pool.strategy in options else 1,
    )
    first, second = st.columns(2)
    pool_size = int(first.number_input("Pool entries", min_value=1, value=config.pool.pool_size))
    luck = float(second.number_input(
        "Luck fade threshold", min_value=0.0, value=max(config.pool.luck_fade_threshold, 0.0), step=0.5,
    ))
    champion_filter = st.checkbox("Prefer a viable champion", value=config.pool.champion_filter)
    compare_with_ev = st.checkbox("Compare with Pure EV", value=False, disabled=strategy == "pure_ev")
    with st.expander("Optional public picks and Barttorvik rankings"):
        public_upload = st.file_uploader("Public picks CSV", type="csv", key="public_upload")
        st.caption(
            "Use team_id or team_name, plus numeric round_1 through round_6 columns. "
            "Percentages describe picks to win each main-draw game. Blank values use seed estimates."
        )
        bart_upload = st.file_uploader("Barttorvik rankings CSV", type="csv", key="bart_upload")
        st.caption("A dated CSV can update bracket features. Its as_of date must precede the feature cutoff.")
        if st.button("Fetch latest Barttorvik rankings"):
            try:
                with st.spinner("Fetching Barttorvik rankings…"):
                    rankings = BarttorvikClient().fetch_and_cache(season, config.external_data_path)
                if rankings.empty:
                    st.warning("No rankings were returned. Try a rankings CSV.")
                else:
                    st.session_state["barttorvik_fetch"] = (season, rankings)
                    st.success(f"Fetched {len(rankings)} ranking rows.")
            except ARTIFACT_ERRORS as error:
                st.error(f"Rankings could not be fetched. {error}")
        fetched = st.session_state.get("barttorvik_fetch")
        if fetched and fetched[0] == season:
            st.caption("Fetched rankings are available for inspection. The source supplies no verified as-of date.")
            columns = [col for col in ("team_name", "adj_o", "adj_d", "adj_tempo", "luck") if col in fetched[1]]
            st.dataframe(fetched[1][columns], use_container_width=True, hide_index=True)

    strategy_settings = {
        "champion_filter": champion_filter,
        "luck_fade_threshold": luck,
        "early_round_chalk_threshold": config.pool.early_round_chalk_threshold,
        "upset_leverage_threshold": config.pool.upset_leverage_threshold,
    }
    if st.button("Generate pool bracket", key="generate_pool"):
        try:
            pool_features, public, sources = _pool_inputs(
                features, labels, season, provenance,
                public_upload if strategy != "pure_ev" else None, bart_upload,
            )
            settings = {**strategy_settings, "pool_size": pool_size, "compare_with_pure_ev": compare_with_ev}
            _generate(
                config, season, pool_features, field, model, strategy, sources,
                artifacts, key="pool", settings=settings, ownership=public,
            )
        except ARTIFACT_ERRORS as error:
            st.error(f"Pool inputs could not be used. {error}")

    def simulation_inputs():
        if any(file_signature(path) != signature for path, signature in artifacts):
            raise ValueError("An input artifact changed while loading. Run the simulation again to use the new files.")
        feature_hash, model_hash = (_artifact_digest(*artifact) for artifact in artifacts)
        pool_features, public, sources = _pool_inputs(
            features, labels, season, provenance, public_upload, bart_upload,
        )
        return pool_features, public, {
            **sources, "features_sha256": feature_hash, "model_sha256": model_hash,
            "strategy_settings": strategy_settings,
        }

    def run_comparison(rules, guess, trials, saved_path):
        from src.app.pool_workflow import compare_pool_strategies

        pool_features, public, sources = simulation_inputs()
        extra_candidates = []
        if saved_path is not None:
            candidate, pick_source = _saved_pool_candidate(
                saved_path, season, sources["field"], guess,
            )
            extra_candidates.append(candidate)
            sources["additional_entry"] = pick_source
        comparison = compare_pool_strategies(
            field, pool_features, model, rules, ownership=public, tiebreak_guess=guess,
            trials=trials, extra_candidates=extra_candidates, **strategy_settings,
        )
        return comparison, sources

    def run_search(rules, guess, trials, _saved_path):
        from src.app.pool_workflow import search_pool_strategies

        pool_features, public, sources = simulation_inputs()
        result = search_pool_strategies(
            field, pool_features, model, rules, ownership=public, tiebreak_guess=guess,
            trials=trials, **strategy_settings,
        )
        return result, sources

    render_pool_comparison(config, season, run_comparison, run_search)
    _show_recent_run(config, "pool")


def _saved_pool_candidate(path, season, active_field, guess):
    from src.model.pool_simulation import PoolCandidate

    saved = load_run(path)
    saved_field = saved["provenance"].get("field") or {}
    active_sha = active_field.get("sha256")
    if saved["season"] != season or not active_sha or saved_field.get("sha256") != active_sha:
        raise ValueError("The saved bracket needs the same season and tournament field as this comparison.")
    model_type = saved["provenance"].get("model_type")
    if model_type in {"seed_only", "seed_only_logistic"}:
        label = "Saved seed-only baseline"
    else:
        strategy = STRATEGIES.get(saved["strategy"])
        label = f"Saved {strategy}" if strategy else "Saved bracket"
    saved_guess = (saved.get("settings") or {}).get("championship_total_guess") if guess is None else None
    candidate = PoolCandidate(label, saved["picks"], tiebreak_guess=saved_guess)
    model_fields = (
        "model", "model_type", "model_sha256", "training_seasons",
        "feature_cutoff", "features_sha256", "synthetic_demo",
    )
    return candidate, {
        "name": label, "filename": path.name, "sha256": file_digest(path),
        "model_provenance": {
            key: saved["provenance"][key] for key in model_fields if key in saved["provenance"]
        },
    }


def _pool_inputs(features, labels, season, provenance, public_upload, bart_upload):
    public = None
    sources = dict(provenance)
    if public_upload is not None:
        data = public_upload.getvalue()
        public = PublicPicksLoader.load_from_csv(io.BytesIO(data))
        sources["public_picks"] = {
            "filename": public_upload.name, "sha256": hashlib.sha256(data).hexdigest(),
        }
    if bart_upload is not None:
        data = bart_upload.getvalue()
        rankings = BarttorvikClient.load_from_csv(io.BytesIO(data), season=season)
        features, matched, as_of = _overlay_rankings(
            rankings, features, labels, season, sources["feature_cutoff"],
        )
        sources["barttorvik_override"] = {
            "filename": bart_upload.name, "sha256": hashlib.sha256(data).hexdigest(),
            "teams_matched": matched, "as_of": as_of,
        }
    return features, public, sources


def _overlay_rankings(rankings, features, labels, season, cutoff):
    if cutoff is None or "as_of" not in rankings:
        raise ValueError("The rankings and features need as-of dates to combine them.")
    dates = pd.to_datetime(rankings["as_of"], utc=True, errors="coerce")
    eligible = dates[dates < pd.Timestamp(cutoff)]
    if eligible.empty:
        raise ValueError("No Barttorvik snapshot predates the feature cutoff. Use an earlier dated CSV.")
    as_of = eligible.max()
    rankings = rankings.loc[dates == as_of]
    normalized = normalize_barttorvik_data(rankings, season, team_lookup=labels.reset_index())
    if normalized.empty:
        raise ValueError("No Barttorvik rows matched known team IDs. Check the ranking names or team_id column.")
    advanced = compute_advanced_metrics(normalized).set_index("team_id")
    features = features.copy()
    feature_ids = features["team_id"].map(normalize_team_id)
    known = feature_ids.isin(advanced.index)
    if not known.any():
        raise ValueError("None of the Barttorvik team IDs match feature rows for this season.")
    for col in ("adj_o", "adj_d", "adj_tempo", "luck", "champion_viable"):
        if col in advanced:
            values = feature_ids.map(advanced[col])
            dtype = "boolean" if col == "champion_viable" else "Float64"
            if col not in features:
                features[col] = pd.Series(pd.NA, index=features.index, dtype=dtype)
            else:
                features[col] = features[col].astype(dtype)
            supplied = values.notna()
            features.loc[supplied, col] = values.loc[supplied]
    return features, int(known.sum()), as_of.isoformat()


def _generate(
    config, season, features, field, model, strategy, provenance, artifacts,
    *, key, settings=None, ownership=None,
):
    try:
        with st.spinner("Generating bracket…"):
            settings = settings or {}
            if any(file_signature(path) != signature for path, signature in artifacts):
                raise ValueError("An input artifact changed during this run. Generate again to use the new files.")
            features_hash, model_hash = (_artifact_digest(*artifact) for artifact in artifacts)
            teams, play_ins, supplied = build_field_teams(
                field, features, model, ownership, include_ownership=strategy != "pure_ev",
            )
            if ownership is not None and not any(supplied.values()):
                st.warning("No public-pick values matched the projected field. Using seed estimates.")
            pure_builder = BracketBuilder(model, config.round_points)
            builder = pure_builder
            if strategy != "pure_ev":
                builder = LeverageBracketBuilder(
                    model, pool_size=settings["pool_size"], round_points=config.round_points,
                    champion_filter=settings["champion_filter"],
                    luck_fade_threshold=settings["luck_fade_threshold"], strategy=strategy,
                    early_round_chalk_threshold=settings["early_round_chalk_threshold"],
                    upset_leverage_threshold=settings["upset_leverage_threshold"],
                )
            picks = builder.build_bracket(teams)
            champion_analysis = []
            if supplied:
                chances = builder.advancement_probabilities(teams)
                for team in teams:
                    public_pct = team.public_pick_pct[6]
                    chance = chances[team.team_id][6]
                    champion_analysis.append({
                        "Team": str(team), "Model title chance": chance, "Public title pick": public_pct / 100,
                        "Leverage": chance / max(public_pct / 100, 0.01),
                        "Public source": "CSV" if 6 in supplied[team.team_id] else "Seed estimate",
                        "Viability": {True: "Viable", False: "Below cutoff", None: "Unknown"}[team.champion_viable],
                    })
                champion_analysis.sort(key=lambda row: row["Model title chance"], reverse=True)
            finalists = {picks[-1]["team_1_id"], picks[-1]["team_2_id"]}
            final_teams = [team for team in teams if team.team_id in finalists]
            tiebreaker = {
                "total": predict_championship_total(*(team.features for team in final_teams)),
                "uses_tempo": sum(usable_tempo(team) for team in final_teams),
            } if len(final_teams) == 2 else None
            comparison = []
            if strategy != "pure_ev" and settings.get("compare_with_pure_ev"):
                pure_picks = {pick["slot"]: pick for pick in pure_builder.build_bracket(teams)}
                comparison = [
                    {"Slot": pick["slot"], "Pure EV": pure_picks[pick["slot"]]["winner"],
                     STRATEGIES[strategy]: pick["winner"]}
                    for pick in picks if pick["winner_id"] != pure_picks[pick["slot"]]["winner_id"]
                ]
            run = {
                "season": season, "strategy": strategy, "picks": picks, "play_ins": play_ins,
                "field_slots": field.to_dict(orient="records"),
                "comparison": comparison, "champion_analysis": champion_analysis, "tiebreaker": tiebreaker,
                "settings": settings,
                "provenance": {
                    **provenance, "features_sha256": features_hash, "model_sha256": model_hash,
                    "public_picks_matches": sum(bool(rounds) for rounds in supplied.values()),
                },
            }
    except ARTIFACT_ERRORS as error:
        st.error(f"Bracket could not be generated. {error}")
        return

    st.session_state[f"recent_{key}"] = (None, run)
    _save_recent_run(config, key, run)


def _save_recent_run(config, key, run):
    try:
        path = save_run(config.runs_path, run)
        st.session_state[f"recent_{key}"] = (path, load_run(path))
        st.success(f"Saved bracket {path.stem}.")
    except ARTIFACT_ERRORS as error:
        st.warning(f"Generated bracket could not be saved. Download the CSV or retry. {error}")


def _show_recent_run(config, key):
    result = st.session_state.get(f"recent_{key}")
    if result:
        path, run = result
        if path is None and st.button("Retry saving bracket", key=f"save_{key}"):
            _save_recent_run(config, key, run)
        _render_run(run, key, path.stem if path else "unsaved")


def _show_saved_run(path, key):
    try:
        run = load_run(path)
        _render_run(run, key, path.stem)
    except ARTIFACT_ERRORS as error:
        st.error(f"Saved bracket could not be opened. {error}")


def _render_run(run, key, file_stem):
    picks = run["picks"]
    strategy = STRATEGIES.get(run["strategy"], run["strategy"])
    st.subheader(f"{run['season']} · {strategy}")
    st.metric("Champion pick", picks[-1]["winner"])
    if run["provenance"].get("synthetic_demo"):
        st.warning("This bracket was generated from synthetic demo data.")
    field_source = run["provenance"].get("field") or {}
    if field_source.get("kind") == "Historical field":
        st.caption("Historical replay uses the actual main-draw entrants after the Opening Round.")
    training_seasons = run["provenance"].get("training_seasons")
    if training_seasons is None:
        st.caption("The model’s training seasons are unknown.")
    elif run["season"] in training_seasons:
        st.warning(f"In-sample replay. The model trained on {run['season']}.")
    st.caption(f"Saved at {run['saved_at']}" if "saved_at" in run else f"Run {file_stem}")
    st.download_button(
        "Download bracket CSV", data=picks_csv(run), file_name=f"{file_stem}.csv",
        mime="text/csv", key=f"download_{key}",
    )

    round_option = st.selectbox(
        "Show picks", [0, *ROUND_NAMES],
        format_func=lambda value: ROUND_NAMES.get(value, "All rounds"), key=f"round_{key}",
    )
    table = pd.DataFrame([pick for pick in picks if not round_option or pick["round"] == round_option])
    table["win_prob"] = table["win_prob"].map("{:.1%}".format)
    table["advance_prob"] = table["advance_prob"].map("{:.1%}".format)
    visible = {
        "slot": "Game", "team_1": "Team 1", "team_2": "Team 2", "winner": "Pick",
        "win_prob": "Matchup win", "advance_prob": "Round win", "ev": "Expected points",
        "pick_reason": "Reason",
    }
    table = table[[column for column in visible if column in table]].rename(columns=visible)
    st.dataframe(table, use_container_width=True, hide_index=True)

    if run["play_ins"]:
        st.caption("Main-draw probabilities assume the projected Opening Round winners advance.")
        with st.expander("Projected Opening Round winners"):
            for game in run["play_ins"]:
                st.write(f"{game['slot']}: {game['winner']} · {game['win_prob']:.1%} matchup win")
    if tiebreaker := run.get("tiebreaker"):
        st.metric("Championship total tiebreaker", f"{tiebreaker['total']} points")
        if tiebreaker["uses_tempo"] < 2:
            st.caption(f"Uses league-average tempo for {2 - tiebreaker['uses_tempo']} finalist(s).")
    if rows := run.get("champion_analysis"):
        with st.expander("Championship leverage analysis"):
            analysis = pd.DataFrame(rows)
            for col in ("Model title chance", "Public title pick"):
                analysis[col] = analysis[col].map("{:.1%}".format)
            st.dataframe(analysis, use_container_width=True, hide_index=True)
            st.caption("Leverage divides model title chance by public ownership, with a 1% floor.")
    if run.get("settings", {}).get("compare_with_pure_ev") and run["strategy"] != "pure_ev":
        with st.expander("Comparison with Pure EV"):
            if comparison := run.get("comparison"):
                st.dataframe(pd.DataFrame(comparison), use_container_width=True, hide_index=True)
            else:
                st.write("The strategies picked the same winners in every slot.")
    with st.expander("Run inputs"):
        st.json(run["provenance"])
        if run.get("settings"):
            st.json(run["settings"])


if __name__ == "__main__":
    main()
