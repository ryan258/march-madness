# Model training and evaluation

## Training inputs

`python -m src prepare` validates completed tournaments and dated feature snapshots. Each feature row has a cutoff and the last boxscore date used, which must be earlier than the cutoff. The command also checks that game dates fall on or after the cutoff. It requires feature coverage for both teams in every played game. Walkovers inform field topology and are excluded from fitting.

A matchup uses ten statistical differences plus seed difference, always calculated as team one minus team two. When either team's metric is unavailable or nonfinite, the difference for that metric is zero. The dataset retains season and game ID. The training set adds a reversed row with the opposite outcome and differences for each game.

## Models

The default is standardized logistic regression. The tuning grid considers `C` of 0.01, 0.1, 1.0, and 10.0 and scores log loss. With multiple training seasons, tuning holds out later years from earlier training years. With only one training season, folds group both orientations of the same game. `prepare --model xgboost` fits the optional boosted-tree classifier.

Inference averages the forward probability with the complement of the reverse probability. Swapping the teams therefore swaps the probabilities. An artifact with an incompatible input count needs retraining. New artifacts also carry the ordered feature names.

## Evidence in Model Performance

The walk-forward report trains and tunes on years strictly before each evaluated year. The seed-only baseline is a logistic model fitted within the same fold. The report counts unique games and stores accuracy, log loss, Brier score, AUC where defined, and calibration values. A single training year can produce a model but cannot produce a held-out-season report.

The report also scores a Pure EV bracket for each held-out season and a seed-only bracket on the same field. Both use the actual Opening Round entrants into the main draw and the configured scoring. Game metrics can include played Opening Round games when results contain them.

The results describe the snapshots that were evaluated. Historical bracket generation with a model trained on that season is labeled in-sample. The separate `leave_one_season_out_cv()` helper is useful for diagnostic comparisons and can use years on both sides of the test season.

The final model is saved under `models/`, with training seasons, feature cutoffs, source, coverage, evaluation, and feature order embedded in the object. The adjacent JSON includes a model digest. The app can recover the embedded report if the sidecar is missing or stale. A calibration PNG is written when Matplotlib is available. If the model was trained before metadata was added, the app identifies it as a legacy model.

## Targeted checks

```bash
python -m pytest -q tests/test_dataset_diffs.py tests/test_workflow_integrity.py
```
