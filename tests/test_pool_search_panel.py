"""Exercise the pool-search form and its independent evaluation report offline."""

import json

from streamlit.testing.v1 import AppTest

from src.app.workspace import load_run


def test_pool_search_panel_saves_search_pick_and_reopens_report(tmp_path):
    setup = f"""
from pathlib import Path
from types import SimpleNamespace

from src.app.pool_panel import render_pool_comparison

config = SimpleNamespace(
    runs_path=Path({str(tmp_path)!r}),
    pool=SimpleNamespace(pool_size=7),
    round_points={{1: 3, 2: 6, 3: 12, 4: 24, 5: 48, 6: 96}},
)
"""
    script = """
import numpy as np

from src.app.pool_workflow import search_pool_strategies
from src.demo import demo_tables
from src.model.dataset import DIFF_COLS

class FixtureModel:
    def predict_proba(self, values):
        probability = np.clip(0.5 - values[:, DIFF_COLS.index("seed_diff")] * 0.025, 0.01, 0.99)
        return np.column_stack((1 - probability, probability))

fields, features, _ = demo_tables()
field = fields[fields["season"].eq(2025)]
snapshot = features[features["season"].eq(2025)]

def compare(*args):
    raise AssertionError("Search should use its own callback")

def search(rules, guess, trials, saved_path):
    assert saved_path is None
    result = search_pool_strategies(
        field, snapshot, FixtureModel(), rules, tiebreak_guess=guess, trials=trials,
    )
    return result, {"synthetic_demo": True, "field": {"sha256": "fixture-field"}}

render_pool_comparison(config, 2025, compare, search)
"""
    app = AppTest.from_string(setup + script, default_timeout=30).run()
    assert not app.exception
    next(widget for widget in app.number_input if widget.label == "Simulated tournaments").set_value(40)
    next(widget for widget in app.button if widget.label == "Search for best first-place odds").click().run()
    assert not app.exception
    assert not app.error
    [report_path] = (tmp_path / "pool-comparisons").glob("pool-search-*.json")
    report = json.loads(report_path.read_text())
    assert report["schema_version"] == 2
    assert report["kind"] == "search"
    assert report["seed"] != report["evaluation_seed"]
    assert report["candidates_searched"] >= report["champions_searched"] > 3
    assert {estimate["name"] for estimate in report["estimates"]} == {
        report["recommended_name"], report["baseline_name"],
    }
    assert report["search_leaderboard"][0]["name"] == report["recommended_name"]
    assert any(metric.label == "Search pick for champion" for metric in app.metric)

    next(widget for widget in app.button if widget.label == "Save this bracket").click().run()
    [bracket_path] = tmp_path.glob("*.json")
    bracket = load_run(bracket_path)
    assert len(bracket["picks"]) == 63
    assert bracket["provenance"]["search_candidate"] == report["recommended_name"]

    restarted = AppTest.from_string(setup + "\nrender_pool_comparison(config, 2025)").run()
    next(widget for widget in restarted.selectbox if widget.label == "Saved comparison").select(report_path).run()
    assert not restarted.exception
    assert any(metric.label == "Search pick for champion" for metric in restarted.metric)
