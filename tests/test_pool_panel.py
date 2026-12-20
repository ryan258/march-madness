"""Exercise the pool comparison form, report archive, and candidate save offline."""

import json

import pytest
from streamlit.testing.v1 import AppTest

from src.app.streamlit_app import _saved_pool_candidate
from src.app.workspace import load_run


def test_pool_comparison_saves_report_and_selected_candidate(tmp_path):
    setup = f"""
from pathlib import Path
from types import SimpleNamespace

from src.app.pool_panel import render_pool_comparison

config = SimpleNamespace(
    runs_path=Path({str(tmp_path)!r}),
    pool=SimpleNamespace(pool_size=8),
    round_points={{1: 1}},
)
"""
    model = """
import numpy as np

from src.app.streamlit_app import _saved_pool_candidate
from src.app.pool_workflow import compare_pool_strategies
from src.demo import demo_tables
from src.model.dataset import DIFF_COLS

class FixtureModel:
    def predict_proba(self, values):
        probability = np.clip(0.5 - values[:, DIFF_COLS.index("seed_diff")] * 0.025, 0.01, 0.99)
        return np.column_stack((1 - probability, probability))

fields, features, _ = demo_tables()
field = fields[fields["season"].eq(2025)]
snapshot = features[features["season"].eq(2025)]

def compare(rules, guess, trials, saved_path):
    sources = {"synthetic_demo": True, "field": {"sha256": "fixture-field"}}
    extra = []
    if saved_path is not None:
        candidate, pick_source = _saved_pool_candidate(saved_path, 2025, sources["field"], guess)
        extra.append(candidate)
        sources["additional_entry"] = pick_source
    result = compare_pool_strategies(
        field, snapshot, FixtureModel(), rules, tiebreak_guess=guess, trials=trials,
        extra_candidates=extra,
    )
    return result, sources

render_pool_comparison(config, 2025, compare)
"""
    app = AppTest.from_string(setup + model, default_timeout=30).run()
    assert not app.exception
    next(widget for widget in app.number_input if widget.label == "Total entries including yours").set_value(7)
    next(widget for widget in app.number_input if widget.label == "Simulated tournaments").set_value(40)
    next(widget for widget in app.selectbox if widget.label == "Tie rule").select("closest_total")
    next(widget for widget in app.checkbox if widget.label == "Use my championship total guess").check()
    next(widget for widget in app.number_input if widget.label == "Your championship total guess").set_value(149)
    app.number_input(key="pool_comparison_round_6").set_value(7)
    next(widget for widget in app.button if widget.label == "Compare strategies").click().run()
    assert not app.exception
    assert not app.error

    [report_path] = (tmp_path / "pool-comparisons").glob("*.json")
    report = json.loads(report_path.read_text())
    assert report["rules"]["pool_size"] == 7
    assert report["rules"]["tiebreaker"] == "closest_total"
    assert report["rules"]["round_points"] == {"1": 1, "2": 10, "3": 10, "4": 10, "5": 10, "6": 7}
    assert report["trials"] == 40
    assert {candidate["tiebreak_guess"] for candidate in report["candidates"]} == {149}
    assert {estimate["name"] for estimate in report["estimates"]} == {"Pure EV", "Leverage", "Hybrid"}

    next(widget for widget in app.selectbox if widget.label == "Bracket to download").select("Hybrid")
    next(widget for widget in app.button if widget.label == "Save this bracket").click().run()
    assert not app.exception
    [bracket_path] = tmp_path.glob("*.json")
    bracket = load_run(bracket_path)
    assert bracket["strategy"] == "hybrid"
    assert len(bracket["picks"]) == 63
    assert bracket["settings"]["championship_total_guess"] == 149
    assert bracket["picks"][-1]["championship_total_guess"] == 149
    with pytest.raises(ValueError, match="same season and tournament field"):
        _saved_pool_candidate(bracket_path, 2025, {"sha256": "different-field"}, None)

    restarted = AppTest.from_string(setup + "\nrender_pool_comparison(config, 2025)").run()
    next(widget for widget in restarted.selectbox if widget.label == "Saved comparison").select(report_path).run()
    assert not restarted.exception
    assert any(widget.label == "Bracket to download" for widget in restarted.selectbox)

    app.run()
    next(widget for widget in app.selectbox if widget.label == "Also compare a saved bracket").select(bracket_path)
    next(widget for widget in app.number_input if widget.label == "Your championship total guess").set_value(152)
    next(widget for widget in app.button if widget.label == "Compare strategies").click().run()
    assert not app.exception
    assert not app.error
    [new_path] = set((tmp_path / "pool-comparisons").glob("*.json")) - {report_path}
    updated = json.loads(new_path.read_text())
    assert updated["provenance"]["additional_entry"]["filename"] == bracket_path.name
    saved_candidate = next(item for item in updated["candidates"] if item["name"] == "Saved Hybrid")
    assert saved_candidate["tiebreak_guess"] == 152
