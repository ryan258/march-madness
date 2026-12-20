# State and recovery

| File | Owner and purpose |
| --- | --- |
| `data/raw/team_boxscores.parquet` | Normalized provider boxscores for building features. A refresh retains valid seasons that were outside the request or could not be refreshed. |
| `data/tournaments/tournament_results.parquet` | Validated completed brackets. A replacement preserves valid unrelated seasons and backs up an invalid predecessor. |
| `data/processed/features.parquet` | Team-season snapshots. The builder checks the configured cutoff and the signature of input files before reusing output. |
| `data/external/` | Provider files and optional dated Barttorvik inputs. |
| `models/*.joblib` | Trusted local model objects with embedded training metadata. The JSON sidecar adds a digest to bind it to the model bytes. |
| `data/fields/field_<season>.csv` | Validated field imports. |
| `data/runs/*.json` | Full generated results, including pick and slot IDs, timestamps, strategy, inputs, and any opening-round projections. |

The app caches file-backed objects by path and file signature. A replacement becomes visible on rerun. Saved results remain tied to the original run provenance and can reopen after a restart. Run and field writes use temporary files and replacement. Parquet and model writes also publish completed files through replacement. An interrupted model update can recover its training metadata from the embedded record.

The tournament and raw caches are shared per workspace. Run one intentional refresh per workspace at a time. Back up the field and saved run for any bracket you want to keep. Keep generated files separate from versioned fixtures.
