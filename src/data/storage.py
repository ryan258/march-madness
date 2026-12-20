"""Parquet read/write helpers."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd


def save_parquet(df: pd.DataFrame, path: str | Path) -> None:
    """Replace the destination after successfully writing the complete file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as temp:
        pending = Path(temp.name)
    try:
        df.to_parquet(pending, index=False)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def load_parquet(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def data_exists(path: str | Path) -> bool:
    return Path(path).exists()
