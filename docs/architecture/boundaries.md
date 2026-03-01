# Boundaries — Design by Contract
> See also: [state.md](state.md) | [execution-context.md](execution-context.md) | [arch-decisions.md](arch-decisions.md)

## Layer Contracts

### Data Layer (`src/data/`)
- **Inputs**: season integers, ESPN team IDs (int), date strings
- **Outputs**: `pd.DataFrame` or `None`
- **Contract**: every public function returns `pd.DataFrame()` (empty) on failure, never raises
- **CONTRACT VIOLATION**: `BarttovikClient.load_from_csv()` raises `ValueError` on missing columns — callers must wrap in try/except to maintain the no-raise guarantee
- `ESPNClient._get()` returns `None` on 404 (logged as warning), `None` on any `RequestException`
- All fetched data is cached to parquet before returning — callers may get stale data on re-run
- `team_mapping.py` bridges Barttorvik names to ESPN IDs; match priority: exact > manual override > normalized

### Feature Layer (`src/features/`)
- **Input contract**: `pd.DataFrame` with columns `team_id`, `season`, plus sport-specific stats
- **Output contract**: `pd.DataFrame` keyed on `(team_id, season)` with named metric columns
- `builder.py` is the sole orchestrator — it calls all four feature modules and merges results
- Missing columns handled via `_find_col()` — tries multiple candidate names before defaulting
- Imputation order: season-grouped median > global median > zero fill
- `champion_viable` is boolean, never imputed numerically — defaults to `False`

### Model Layer (`src/model/`)
- **dataset.py input**: features.parquet + tournament_results.parquet
- **dataset.py output**: matchup DataFrame with 11 diff columns + `team_1_win` label
- **Symmetry invariant**: every row is duplicated with signs flipped — dataset size = 2x game count
- **predict_matchup() contract**: takes model + two feature dicts, returns `float` in [0, 1]
- All feature lookups use `.get(key, 0)` — safe for partial feature dicts
- **BracketBuilder contract**: list of `BracketTeam` objects, count must be power of 2
- `BracketTeam.reach_prob` is mutated in-place during `build_bracket()` — objects are single-use

### Presentation Layer (`src/app/`)
- **Only consumer, never producer** of business logic — imports from all other layers
- Must never contain computational formulas or ML logic
- Caching: `@st.cache_data` for DataFrames, `@st.cache_resource` for model objects
- Pads non-power-of-2 team lists with BYE teams before passing to BracketBuilder
- Constructs fresh `BracketTeam` lists per bracket run (never reuses mutated objects)

## Cross-Layer Rules
- Layers communicate via `pd.DataFrame` (in-memory) or parquet files (persisted)
- No shared global state between modules; no singletons
- Config is read-only after `Config.load()` — never mutated at runtime
- `config.yaml` is the single source of truth for paths, seasons, scoring, pool settings
