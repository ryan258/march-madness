# Layer contracts

## Data

`src/data` owns provider adapters, normalization, CSV intake, tournament validation, and Parquet I/O. An unavailable provider may return no data. Invalid user inputs or incomplete tournament results raise a validation error with enough information to recover. Raw cache refresh preserves a valid prior season when the incoming data omits prior games. Tournament results pass round, seed, label, and progression checks before becoming training data. A field is a separate slot-ordered input for generating picks.

## Features

`src/features` builds one row per `(season, team_id)` using dated boxscores before the cutoff. The table records the feature cutoff and each team's last included game. Optional advanced statistics come from an eligible dated snapshot and retain their provenance. Joins validate team-season uniqueness. Missing optional metrics remain missing.

## Models

`src/model` constructs one labeled row per played game and a mirrored row with reversed differences and label. Both retain the game ID. The CLI requires feature coverage for every eligible result. Inference uses the same ordered differences and treats a metric as neutral when either side lacks a finite value. The expected-points builder takes resolved teams in slot order and chooses compatible picks from their advancement probabilities. Leverage and Hybrid adjust the scoring objective using public pick estimates.

## App and CLI

`src/__main__.py` coordinates preparation, training, inspection, and launch. `src/app` handles local inputs, loaded artifacts, file-revision-aware caches, results display, and saved runs. It projects a winner for each unresolved opening-round matchup before passing 64 distinct main-draw teams to the bracket builder. Downloads include stable team IDs and slot identifiers.

See [data sources](../data-sources.md), [state](state.md), and [execution context](execution-context.md).
