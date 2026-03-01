# State — Orthogonality Map
> See also: [boundaries.md](boundaries.md) | [execution-context.md](execution-context.md) | [arch-decisions.md](arch-decisions.md)

## Principle: No module should produce side effects in another module's state.

## Stateful Stores

### 1. Filesystem (Primary State)
- `data/raw/team_boxscores.parquet` — cached sportsdataverse output
- `data/processed/features.parquet` — merged feature matrix, keyed on `(team_id, season)`
- `data/tournaments/tournament_results.parquet` — scraped ESPN tournament games
- `data/external/barttorvik_{season}.parquet` — per-season advanced metrics
- `models/bracket_model.joblib` — trained LogisticRegression pipeline
- `models/bracket_model_xgb.joblib` — optional XGBoost model
- `models/calibration.png` — LOSO-CV calibration plot
- **Rule**: each file is written by exactly one module, read by many. No concurrent writers.

### 2. Streamlit Cache (Session State)
- `@st.cache_data` — serializable objects (DataFrames, config). Invalidates on argument hash change.
- `@st.cache_resource` — non-serializable objects (trained model). Lives for process lifetime.
- **Rule**: never manually clear cache; rely on argument-based invalidation.
- **Rule**: no `st.session_state` keys are used — all UI state is derived from widget values.

### 3. In-Memory Mutable Objects
- `BracketTeam.reach_prob: dict` — mutated in-place during `build_bracket()` traversal
  - **Hazard**: object cannot be reused across bracket runs without full reconstruction
  - **Mitigation**: UI creates fresh `BracketTeam` list per bracket generation
- `ESPNClient._last_request_time: float` — rate limiter timestamp, instance-scoped
  - **Safe**: client is instantiated per-use, no shared instance

### 4. Configuration (Read-Only After Load)
- `Config` dataclass loaded once via `Config.load()` from `config.yaml`
- Contains `ESPNConfig`, `PoolConfig`, resolved `Path` objects
- **Rule**: never mutate Config after construction. Treat as frozen.

## Orthogonality Rules
- Changing a feature formula must not require changes in `predict.py` (`.get(key, 0)` absorbs new/missing features)
- Changing the UI must not require changes in any `src/model/` or `src/features/` module
- Changing the data source (ESPN -> other API) requires only `src/data/` changes if output DataFrame schema is preserved
- Adding a new feature: add module in `src/features/`, register in `builder.py`, add column name to `FEATURE_COLS` in `dataset.py`
- Barttorvik is fully optional — its absence imputes zeros, model degrades gracefully

## Mutation Safety Checklist
- [ ] Does this change write to a parquet file? Verify no other module writes the same file.
- [ ] Does this change mutate a `BracketTeam`? Ensure fresh objects per bracket run.
- [ ] Does this change add a feature column? Update `FEATURE_COLS` in `dataset.py`.
- [ ] Does this change alter Config? It must go through `config.yaml`, never runtime mutation.
