# Architectural Decisions — ETC (Easier to Change)
> See also: [boundaries.md](boundaries.md) | [state.md](state.md) | [execution-context.md](execution-context.md)

## Core Decisions

### 1. Diff-Based Features, Not Raw Features
- Model input is the **difference** between two teams' metrics, not the raw values
- Makes model scale-invariant and naturally expresses relative matchup strength
- **ETC**: add a new feature by computing it per-team, then the diff is automatic in `dataset.py`

### 2. Symmetry Augmentation
- Every training row is duplicated with signs flipped and label inverted
- Eliminates positional bias (team_1 vs team_2 ordering is arbitrary)
- Doubles effective training data from sparse tournament games
- **ETC**: no special handling needed when adding matchups — augmentation is automatic

### 3. Leave-One-Season-Out CV (LOSO)
- Standard k-fold would leak temporal information across seasons
- Each fold holds out an entire season, trains on all others
- **ETC**: adding a new season requires zero code changes — just append to `config.seasons`

### 4. Parquet Cache at Every Pipeline Stage
- Every data fetch and computation step checks `data_exists()` before re-running
- `force=True` parameter bypasses cache for full rebuild
- **ETC**: swap a data source by changing the fetch function; cached downstream stages remain valid

### 5. Barttorvik as Optional Enrichment
- Advanced metrics (`adj_o`, `adj_d`, `tempo`, `luck`) come from Barttorvik, not ESPN
- If absent, features impute to zero (neutral matchup contribution)
- **ETC**: replace Barttorvik with any source that produces the same 4 columns

### 6. Strategy Pattern for Bracket Builders
- `BracketBuilder` (pure EV) and `LeverageBracketBuilder` (pool-optimized) share the same interface
- Both accept `list[BracketTeam]` and produce identical output structure
- **ETC**: add a new strategy by subclassing; UI dropdown already supports it

### 7. `_find_col()` Column Name Resolution
- Feature modules try multiple candidate column names (camelCase, snake_case, abbreviations)
- Absorbs upstream schema drift from sportsdataverse version changes
- **ETC**: when the upstream API renames a column, add the new name to the candidates list

## Workarounds

| Issue | Mitigation | Change scope |
|-------|-----------|--------------|
| ESPN API undocumented | Retry + backoff on 429/5xx; keyword-scan fallback for round detection | `espn_client.py`, `tournament_scraper.py` |
| sportsdataverse failures | Direct parquet download from GitHub releases; empty DataFrame on total failure | `sdv_loader.py` |
| Non-power-of-2 brackets | Pad with BYE teams (seed 16, empty features) | `streamlit_app.py` |
| Hardcoded constants (`ROUND_WEIGHTS`, `SEED_DEFAULTS`, `TOURNAMENT_DATES`, `MANUAL_OVERRIDES`) | Kept in source near usage; move to `config.yaml` only if they need seasonal updates | Per-module |
