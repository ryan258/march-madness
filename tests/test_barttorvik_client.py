"""Tests for Barttorvik client parsing and compatibility."""

import sys
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.barttorvik_client import BarttorvikClient, BarttovikClient, normalize_barttorvik_data


def _make_list_entry() -> list:
    entry = [0] * 42
    entry[0] = "Sample Team"
    entry[2] = "B12"
    entry[3] = "0.950"
    entry[5] = "118.1"
    entry[6] = "94.4"
    entry[19] = "68.8"
    entry[41] = "1.2"
    return entry


def test_typo_alias_is_back_compatible():
    assert BarttovikClient is BarttorvikClient


def test_parse_short_list_entry_returns_none():
    client = BarttorvikClient()
    parsed = client._parse_entry(["too-short"], season=2025)
    assert parsed is None


def test_parse_list_entry_uses_expected_schema():
    client = BarttorvikClient()
    parsed = client._parse_entry(_make_list_entry(), season=2025)
    assert parsed is not None
    assert parsed["team_name"] == "Sample Team"
    assert parsed["conf"] == "B12"
    assert parsed["adj_o"] == 118.1
    assert parsed["adj_d"] == 94.4
    assert parsed["adj_tempo"] == 68.8
    assert parsed["barthag"] == 0.95
    assert parsed["luck"] == 1.2


def test_fetch_rankings_skips_malformed_entries(monkeypatch):
    client = BarttorvikClient()
    client._rate_limit = lambda: None  # avoid sleep during tests

    resp = MagicMock()
    resp.status_code = 200
    resp.raise_for_status.return_value = None
    resp.json.return_value = [_make_list_entry(), ["bad"]]
    monkeypatch.setattr(client.session, "get", lambda *args, **kwargs: resp)

    df = client.fetch_rankings(2025)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1
    assert df.iloc[0]["team_name"] == "Sample Team"
    assert int(df.iloc[0]["season"]) == 2025


def test_uploaded_csv_and_ambiguous_names():
    upload = BytesIO(b"team_name,adj_o,adj_d,as_of\nMiami,112,92,2025-03-01\nMiami (OH),101,104,2025-03-01\n")
    upload.seek(5)
    rows = BarttorvikClient.load_from_csv(upload, season=2025)
    lookup = pd.DataFrame({"team_name": ["Miami", "Miami", "Miami (OH)"], "team_id": ["1", "2", "2"]})
    mapped = normalize_barttorvik_data(rows, 2025, lookup)
    assert mapped["team_id"].tolist() == ["2"]
    assert mapped["adj_o_rank"].tolist() == [2]
    assert mapped.loc[0, "as_of"] == pd.Timestamp("2025-03-01", tz="UTC")


def test_uploaded_csv_rejects_invalid_metrics_and_mismatched_season():
    invalid = BytesIO(b"team_id,adj_o,adj_d\n1,inf,100\n")
    with pytest.raises(ValueError, match="invalid adj_o"):
        BarttorvikClient.load_from_csv(invalid, season=2025)
    mismatched = BytesIO(b"team_id,adj_o,adj_d,season\n1,112,100,2024\n")
    with pytest.raises(ValueError, match="mismatched season"):
        BarttorvikClient.load_from_csv(mismatched, season=2025)
