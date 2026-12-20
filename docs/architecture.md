# Architecture

The app is a local Streamlit process backed by files in the project workspace. `python -m src` is the command entry point. `config.yaml` controls storage, seasons, feature cutoffs, scoring, and pool defaults.

## One run through the system

| Stage | Responsibility |
| --- | --- |
| **Provider adapters** | `src/data/` fetches or imports boxscores, completed tournament outcomes, dated advanced metrics, and public picks. Normalize source-specific names and IDs at the boundary. |
| **Tournament field** | `tournament_field.py` validates a local 64-slot bracket CSV or reconstructs a historical field from complete results. The same topology feeds both bracket modes. Prospective fields can include unresolved opening-round games. |
| **Feature snapshots** | `src/features/` restricts boxscores to each season's cutoff and produces a team-season table. Optional dated advanced metrics join on the same identity. Input signatures determine whether a generated cache can be reused. |
| **Matchup model** | `dataset.py` joins each outcome to both teams, computes ordered differences, and retains a game ID on mirrored training rows. `train.py` fits a classifier and saves its provenance. `evaluate.py` scores held-out seasons and a seed-only baseline. |
| **Bracket probabilities** | `bracket.py` computes round win probabilities across all possible opponents in each node. It then selects compatible picks for expected points or a public-ownership heuristic. |
| **Presentation** | `streamlit_app.py` handles the five views. `workspace.py` assembles the validated field for the model, tracks source files, and saves and exports runs. |

The feature snapshot and the tournament field serve different purposes. Historical results can supply training labels and reconstruct a completed field. A separate field file lets a model trained on prior seasons score a new tournament. The app labels projections that resolve a pending slot and historical runs where the model saw that season during training.

## Local files and failure boundaries

See [boundaries](architecture/boundaries.md) for module contracts, [state](architecture/state.md) for persistence and invalidation, [decisions](architecture/arch-decisions.md) for the choices behind the model and bracket engine, and [execution](architecture/execution-context.md) for recovery behavior.
