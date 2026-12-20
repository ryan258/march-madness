# Execution context and recovery

## Work locally

- Use `python -m src status` to check for missing files and rejected tournament results.
- Run `python -m src demo` for an isolated synthetic example. It prints the app launch command for that workspace.
- Use `python -m src features` to rebuild from local boxscores or `python -m src prepare` to validate results and train. Add `--refresh` when fetching fresh inputs. The app also offers an explicit live Barttorvik fetch for inspection.

## Handle failures at the boundary

- Provider requests may time out, return incomplete data, or change schema. Validate fetched rows before saving them. ESPN date-window fallback can retrieve individual days, and sportsdataverse can fall back to release assets.
- Invalid CSVs, inconsistent identities, and partial tournament seasons get actionable errors. Use a verified local import when a provider cannot supply a complete season. See the [input schemas](../data-sources.md).
- Parquet replacements write a temporary file in the destination directory and replace the destination after a successful write. Keep the existing verified data available through a failed refresh. Tournament imports retain a copy of invalid files they replace.
- Confirm dated sources precede the feature cutoff. Check the saved model manifest for ordered features, training seasons, and held-out evaluation where available. The app flags legacy artifacts with missing provenance.
- An unavailable optional XGBoost dependency produces an explicit error when selected. The default Logistic Regression workflow uses the core requirements.

## Resume and verify

Saved bracket runs retain their inputs, picks, and projections. Reopen them from the sidebar or download their CSV. During changes, run targeted tests against the affected local workflow. Use synthetic inputs to exercise validation and recovery. Treat a successful offline run as verification of the local pipeline. Provider compatibility needs its own live check.
