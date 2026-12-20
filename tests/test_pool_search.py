"""Focused checks for candidate coverage and separation of search and evaluation."""

import numpy as np

from src.model import pool_search
from src.model.bracket import BracketBuilder, BracketTeam
from src.model.pool_simulation import PoolEstimate, PoolRules


class EvenModel:
    def predict_proba(self, rows):
        return np.full((len(rows), 2), 0.5)


def _field():
    return [
        BracketTeam("a", "Twin", 1, {}, {1: 75.0, 2: 40.0}),
        BracketTeam("b", "Underdog", 16, {}, {1: 25.0, 2: 10.0}),
        BracketTeam("c", "Twin", 1, {}, {1: 70.0, 2: 35.0}),
        BracketTeam("d", "Challenger", 16, {}, {1: 30.0, 2: 15.0}),
    ]


def test_search_covers_every_champion_and_preserves_pure_ev_baseline():
    field = _field()
    model = EvenModel()
    rules = PoolRules(6, {1: 10, 2: 20})
    expected = BracketBuilder(model, rules.round_points).build_bracket(_field())

    report = pool_search.search_pool(field, model, rules, trials=35, seed=11)

    assert report.baseline.picks == expected
    assert report.champions_searched == len(field)
    assert report.candidates_searched < 3 * (len(field) + 1)
    assert len(report.leaderboard) == len(field)
    assert len({estimate.name for estimate in report.leaderboard}) == len(field)
    assert all(" — " in estimate.name for estimate in report.leaderboard)
    assert field[0].reach_prob == {1: 1.0}
    assert report == pool_search.search_pool(field, model, rules, trials=35, seed=11)


def test_independent_evaluation_reports_the_search_choice_even_if_it_loses(monkeypatch):
    calls = []

    def simulate(field, model, candidates, rules, *, trials, seed):
        calls.append((seed, candidates, trials))
        if seed == 42:
            estimates = []
            for candidate in candidates:
                share = 0.8 if candidate.picks[-1]["winner_id"] == "d" else 0.4
                estimates.append(PoolEstimate(candidate.name, share, 0.0, share, 10.0))
            return estimates
        baseline, recommended = candidates
        return [
            PoolEstimate(baseline.name, 0.7, 0.0, 0.7, 10.0),
            PoolEstimate(recommended.name, 0.3, 0.0, 0.3, 10.0),
        ]

    monkeypatch.setattr(pool_search, "simulate_pool", simulate)
    rules = PoolRules(30, {1: 10, 2: 20}, tiebreaker="closest_total")
    report = pool_search.search_pool(_field(), EvenModel(), rules, tiebreak_guess=142, trials=20, seed=42)

    assert report.recommended.picks[-1]["winner_id"] == "d"
    assert report.recommended_evaluation.first_place_share == 0.3
    assert report.baseline_evaluation.first_place_share == 0.7
    assert calls[-1][1] == [report.baseline, report.recommended]
    assert all(call[0] == report.search_seed == 42 for call in calls[:-1])
    assert calls[-1][0] == report.evaluation_seed != report.search_seed
    assert all(call[2] == 20 for call in calls)
    searched = [candidate for _, candidates, _ in calls[:-1] for candidate in candidates]
    assert all(candidate.tiebreak_guess == 142 for candidate in searched)
    signatures = {tuple(pick["winner_id"] for pick in candidate.picks) for candidate in searched}
    assert len(signatures) == report.candidates_searched


def test_equal_search_shares_keep_the_pure_ev_baseline():
    rules = PoolRules(1, {1: 10, 2: 20}, tiebreaker="closest_total")
    report = pool_search.search_pool(_field(), EvenModel(), rules, trials=10)
    assert report.recommended is report.baseline
    assert report.baseline.tiebreak_guess == 144
    assert report.recommended_evaluation == report.baseline_evaluation
