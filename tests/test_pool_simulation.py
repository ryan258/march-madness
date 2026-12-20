"""Focused deterministic checks for pool simulation and coherent opponent ownership."""

import numpy as np
import pytest

from src.model.bracket import BracketTeam
from src.model.dataset import DIFF_COLS
from src.model.pool_simulation import (
    PoolCandidate,
    PoolEstimate,
    PoolRules,
    _draw_opponent_round,
    _ownership_distributions,
    simulate_pool,
)


class SeedFavorite:
    def predict_proba(self, values):
        seed_diffs = values[:, DIFF_COLS.index("seed_diff")]
        chances = np.select([seed_diffs < 0, seed_diffs > 0], [1.0, 0.0], default=0.5)
        return np.column_stack((1 - chances, chances))


class CoinFlip:
    def predict_proba(self, values):
        return np.full((len(values), 2), 0.5)


def _two_teams():
    return [
        BracketTeam("a", "A", 1, {}, {1: 100}),
        BracketTeam("b", "B", 2, {}, {1: 0}),
    ]


def _pick(slot, winner):
    return {"slot": slot, "winner_id": winner}


def test_each_candidate_is_a_separate_entry_in_shared_draws():
    teams = _two_teams()
    a = PoolCandidate("A", [_pick("R1G1", "a")])
    b = PoolCandidate("B", [_pick("R1G1", "b")])
    rules = PoolRules(4, {1: 10})

    assert simulate_pool(teams, SeedFavorite(), [a, b], rules, trials=25) == [
        PoolEstimate("A", 0, 1, 0.25, 10),
        PoolEstimate("B", 0, 0, 0, 0),
    ]
    with_both = simulate_pool(teams, CoinFlip(), [b, a], rules, trials=300, seed=9)
    assert with_both == simulate_pool(teams, CoinFlip(), [b, a], rules, trials=300, seed=9)
    assert with_both[1:] == simulate_pool(teams, CoinFlip(), [a], rules, trials=300, seed=9)
    assert 0 < with_both[0].outright_first < 1
    assert teams[0].public_pick_pct == {1: 100}


def test_closest_integer_total_resolves_scores_and_splits_residual_ties():
    teams = _two_teams()
    pick = [_pick("R1G1", "a")]
    rules = PoolRules(4, {1: 10}, "closest_total", 144.4, 0, 0)
    guesses = [PoolCandidate("Exact", pick, 144), PoolCandidate("One off", pick, 145)]

    assert simulate_pool(teams, SeedFavorite(), guesses, rules, trials=25) == [
        PoolEstimate("Exact", 0, 1, 0.25, 10),
        PoolEstimate("One off", 0, 0, 0, 10),
    ]

    spread = PoolRules(4, {1: 10}, "closest_total", 144, 0, 10)
    exact = simulate_pool(teams, SeedFavorite(), guesses[:1], spread, trials=300, seed=8)[0]
    assert 0 < exact.outright_first < 1
    assert 0 < exact.tied_first < 1
    assert exact.outright_first + exact.tied_first == pytest.approx(1)
    assert exact.outright_first < exact.first_place_share < 1


def test_rule_changes_keep_common_tournament_and_opponent_draws():
    public = [(80, 60), (20, 5), (55, 10), (45, 25)]
    teams = [
        BracketTeam(str(i), str(i), i + 1, {}, {1: early, 2: title})
        for i, (early, title) in enumerate(public)
    ]
    picks = [_pick("R1G1", "0"), _pick("R1G2", "2"), _pick("R2G1", "0")]
    entries = [PoolCandidate("Candidate", picks, 144)]
    points = {1: 10, 2: 20}
    split = simulate_pool(teams, CoinFlip(), entries, PoolRules(8, points), trials=310, seed=29)[0]
    closest = simulate_pool(
        teams, CoinFlip(), entries, PoolRules(8, points, "closest_total", 144, 0, 0),
        trials=310, seed=29,
    )[0]
    larger = simulate_pool(teams, CoinFlip(), entries, PoolRules(700, points), trials=310, seed=29)[0]
    assert closest == split
    assert larger.mean_score == split.mean_score


def test_custom_round_scoring_and_incompatible_picks():
    teams = [
        BracketTeam("a", "A", 1, {}, {1: 100, 2: 0}),
        BracketTeam("b", "B", 4, {}, {1: 0, 2: 0}),
        BracketTeam("c", "C", 2, {}, {1: 100, 2: 100}),
        BracketTeam("d", "D", 3, {}, {1: 0, 2: 0}),
    ]
    first = [_pick("R1G1", "a"), _pick("R1G2", "c")]
    rules = PoolRules(2, {1: 3, 2: 20})
    candidates = [
        PoolCandidate("Favorite", [*first, _pick("R2G1", "a")]),
        PoolCandidate("Other finalist", [*first, _pick("R2G1", "c")]),
    ]

    assert simulate_pool(teams, SeedFavorite(), candidates, rules, trials=12) == [
        PoolEstimate("Favorite", 1, 0, 1, 26),
        PoolEstimate("Other finalist", 0, 1, 0.5, 6),
    ]
    with pytest.raises(ValueError, match="incompatible pick at R2G1"):
        impossible = PoolCandidate("Impossible", [*first, _pick("R2G1", "b")])
        simulate_pool(teams, SeedFavorite(), [impossible], rules, trials=12)


def test_top_down_draw_preserves_marginals_and_coherent_brackets():
    public = [(80, 60), (20, 5), (55, 10), (45, 25)]
    teams = [
        BracketTeam(str(i), str(i), i + 1, {}, {1: early, 2: title})
        for i, (early, title) in enumerate(public)
    ]
    early_cdf, title_cdf = _ownership_distributions(teams, 2)
    rng = np.random.default_rng(4)
    sample = (200, 100)
    title = _draw_opponent_round(title_cdf, None, sample, rng)
    early = _draw_opponent_round(early_cdf, title, sample, rng)

    assert np.any(early == title, axis=2).all()
    assert np.bincount(early.ravel(), minlength=4) / np.prod(sample) == pytest.approx(
        [early / 100 for early, _ in public], abs=0.012,
    )
    assert np.bincount(title.ravel(), minlength=4) / np.prod(sample) == pytest.approx(
        [title / 100 for _, title in public], abs=0.012,
    )


def test_ownership_rounding_and_single_entry():
    teams = [
        BracketTeam("a", "A", 1, {}, {1: 49.75, 2: 50}),
        BracketTeam("b", "B", 4, {}, {1: 50.25, 2: 0}),
        BracketTeam("c", "C", 2, {}, {1: 100, 2: 50}),
        BracketTeam("d", "D", 3, {}, {1: 0, 2: 0}),
    ]
    cdf = _ownership_distributions(teams, 2)
    assert all(np.isfinite(round_cdf).all() and np.all(round_cdf[:, -1] == 1) for round_cdf in cdf)
    teams[0].public_pick_pct[2] = 51
    with pytest.raises(ValueError, match="cannot increase"):
        _ownership_distributions(teams, 2)

    a, b = _two_teams()
    a.public_pick_pct = {}
    candidate = PoolCandidate("Alone", [_pick("R1G1", "a")], 143)
    rules = PoolRules(1, {1: 10}, "closest_total")
    assert simulate_pool([a, b], SeedFavorite(), [candidate], rules, trials=12) == [
        PoolEstimate("Alone", 1, 0, 1, 10),
    ]


def test_invalid_settings_fail_before_draws():
    teams = _two_teams()
    candidate = PoolCandidate("Candidate", [_pick("R1G1", "a")])
    with pytest.raises(ValueError, match="pool size|Pool size"):
        simulate_pool(teams, SeedFavorite(), [candidate], PoolRules(0, {1: 10}))
    with pytest.raises(ValueError, match="nonnegative integer points"):
        simulate_pool(teams, SeedFavorite(), [candidate], PoolRules(2, {}))
    with pytest.raises(ValueError, match="championship total guess"):
        simulate_pool(teams, SeedFavorite(), [candidate], PoolRules(2, {1: 10}, "closest_total"))
    teams[1].public_pick_pct[1] = 2
    with pytest.raises(ValueError, match="must total 100%"):
        simulate_pool(teams, SeedFavorite(), [candidate], PoolRules(2, {1: 10}))
