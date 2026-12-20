# Architecture decisions

## Files and local operation

Use Parquet for tables, CSV for field and ownership intake, JSON for saved bracket records, and Joblib for models generated locally. The launcher binds Streamlit to localhost. The command-line entry point keeps data preparation available independently of the UI.

## Separate result labels from bracket slots

The field defines who can meet and when. Historical outcomes provide training labels. Completed results can reconstruct a field for replay. A field import can be used before any game completes. The slot validator checks the four region trees, and a historical result also checks that winners advance into the next round.

## Symmetric matchup differences

Both model fitting and inference use the same ordered eleven differences. Mirrored rows preserve game identity. Grouping by game or season keeps mirrors together. A missing metric on either team contributes a neutral difference. This avoids borrowing a value from a future season.

## Time-ordered evaluation

Each held-out season uses earlier years for fitting and tuning. Evaluate each actual game once and compare against a seed-only logistic model. Store the result with the model it describes. Keep the all-other-seasons evaluation as a diagnostic Python API.

## Fixed-field probabilities and compatible picks

Combine independent subtrees using the matchup model to get each team's marginal win probability at every slot. For each potential winner of a slot, retain the best compatible set of picks below that slot. This supports exact expected-points selection for a resolved field. Ownership modes reuse the topology and use a different scoring objective.
