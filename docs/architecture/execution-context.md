# Execution Context — Pragmatic Paranoia
> See also: [boundaries.md](boundaries.md) | [state.md](state.md) | [tech-stack.md](tech-stack.md)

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
- `predict_matchup()` uses `.get(key, 0)` for 10 of 11 features; seed uses `.get("seed", 8)`
- A model trained on fewer features still works — missing diffs default to 0 (neutral)
- **Rule**: never assume feature completeness at prediction time; always use `.get()` with a sensible default

### Pattern 5: Import Guards for Optional Dependencies
- `train_xgboost()` wraps `from xgboost import XGBClassifier` in try/except
- Returns `None` if xgboost unavailable
- **Rule**: optional dependencies must be import-guarded, never top-level imports

### Pattern 6: Column Name Resilience
- `_find_col(df, candidates)` tries exact match, then case-insensitive match
- Used in all four feature modules to absorb upstream schema changes
- **Rule**: never hardcode a single column name when the source is an external API

## Defensive Checklist for New Code
> See also: [boundaries.md](boundaries.md) for layer contracts, [state.md](state.md) for mutation rules
- [ ] External call? Wrap in try/except, return `None` or empty DataFrame
- [ ] Division? Floor denominator to safe minimum
- [ ] Column access? Use `_find_col()` or `.get()` with default
- [ ] New dependency? Import-guard if optional; add to `requirements.txt` if required
- [ ] Mutating `BracketTeam`? Ensure single-use per bracket run
- [ ] Writing a file? Verify `Path.parent.mkdir(parents=True, exist_ok=True)` first
