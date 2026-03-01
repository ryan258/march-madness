# Execution Context — Pragmatic Paranoia

## Principle: Assume every external call will fail. Every dataset will be incomplete.

## Error Handling Patterns

### Pattern 1: Network Calls Return None on Failure
- `ESPNClient._get()` and `BarttovikClient._get()` catch all `RequestException`
- 404 → `None` (logged as warning, not error)
- Any other failure → `None` (logged with `logger.exception`)
- **Rule**: every caller of `_get()` must check `if result is None` before proceeding

### Pattern 2: Data Loaders Return Empty DataFrame
- `sdv_loader`, `tournament_scraper`, `barttorvik_client` all return `pd.DataFrame()` on failure
- **Rule**: callers must check `df.empty` before merge/compute operations
- **Rule**: never raise exceptions from data loading — the pipeline must degrade, not crash

### Pattern 3: Division-by-Zero Guards
- `compute_possessions()` → `.clip(lower=1)` on possessions count
- `LeverageBracketBuilder` → `public_pct` floored at `0.01` before division
- `LeverageBracketBuilder` → `expected_sharers` floored at `1.0`
- **Rule**: any new division operation must floor the denominator to a safe minimum

### Pattern 4: Missing Feature Absorption
- `predict_matchup()` uses `.get(key, 0)` for all 11 feature lookups
- A model trained on 8 features will still work when given 11 (extras ignored by model)
- A model trained on 11 features will still work when given 8 (missing diffs = 0)
- **Rule**: never assume feature completeness at prediction time

### Pattern 5: Import Guards for Optional Dependencies
- `train_xgboost()` wraps `from xgboost import XGBClassifier` in try/except
- Returns `None` if xgboost unavailable
- **Rule**: optional dependencies must be import-guarded, never top-level imports

### Pattern 6: Column Name Resilience
- `_find_col(df, candidates)` tries exact match, then case-insensitive match
- Used in all four feature modules to absorb upstream schema changes
- **Rule**: never hardcode a single column name when the source is an external API

## Execution Flow

### Pipeline Sequence (data → features → model → bracket)
1. `espn_client` / `sdv_loader` / `barttorvik_client` → raw parquets (cached)
2. `builder.py` orchestrates all feature modules → `features.parquet`
3. `dataset.py` merges features + tournament results → matchup DataFrame
4. `train.py` fits model → `bracket_model.joblib`
5. `predict.py` + `bracket.py` → bracket picks

### Streamlit Execution
- Entry: `streamlit run src/app/streamlit_app.py`
- `sys.path` is manually prepended with project root at startup
- Caching: `@st.cache_data` (DataFrames) / `@st.cache_resource` (model)
- Model loaded once per process, never reloaded unless filename changes
- Each "Generate Bracket" click constructs fresh `BracketTeam` objects (avoids stale `reach_prob`)

### Matplotlib Backend
- `evaluate.py` sets `matplotlib.use("Agg")` before any plot import
- **Rule**: never use interactive matplotlib backends in this codebase

## Defensive Checklist for New Code
- [ ] External call? Wrap in try/except, return `None` or empty DataFrame
- [ ] Division? Floor denominator to safe minimum
- [ ] Column access? Use `_find_col()` or `.get()` with default
- [ ] New dependency? Import-guard if optional; add to `requirements.txt` if required
- [ ] Mutating `BracketTeam`? Ensure single-use per bracket run
- [ ] Writing a file? Verify `Path.parent.mkdir(parents=True, exist_ok=True)` first
