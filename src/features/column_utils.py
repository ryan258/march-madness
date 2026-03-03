"""Shared helpers for resolving columns across source schemas."""

import pandas as pd


def find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Return the first matching column name from candidate aliases."""
    for candidate in candidates:
        if candidate in df.columns:
            return candidate

    lower_cols = {col.lower(): col for col in df.columns}
    for candidate in candidates:
        match = lower_cols.get(candidate.lower())
        if match is not None:
            return match

    return None
