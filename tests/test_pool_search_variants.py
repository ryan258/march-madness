"""Verify champion-preserving one-slot refinements and base-model repricing."""

from copy import deepcopy

import numpy as np
import pytest

from src.model.bracket import BracketBuilder, BracketTeam
from src.model.dataset import DIFF_COLS
from src.model.pool_search_variants import refine_champion_paths
from src.model.pool_simulation import PoolCandidate, PoolRules, simulate_pool


class SeedModel:
    def __init__(self):
        self.calls = 0

    def predict_proba(self, rows):
        self.calls += 1
        chance = 0.5 - 0.02 * rows[:, DIFF_COLS.index("seed_diff")]
        return np.column_stack([1 - chance, chance])


def _left_winners(teams):
    picks = []
    remaining = teams
    round_num = 1
    while len(remaining) > 1:
        for i, (left, right) in enumerate(zip(remaining[::2], remaining[1::2]), 1):
            picks.append({
                "slot": f"R{round_num}G{i}",
                "round": round_num,
                "team_1_id": left.team_id,
                "team_2_id": right.team_id,
                "winner_id": left.team_id,
                "win_prob": -1,
                "advance_prob": -1,
                "ev": -1,
                "strategy_score": -1,
                "leverage": -1,
                "pick_reason": "stale",
            })
        remaining = remaining[::2]
        round_num += 1
    return picks


def test_refinement_preserves_champion_and_reprices_under_base_model():
    seeds = [1, 2, 1, 8, 2, 3, 4, 6, 1, 2, 9, 10, 5, 6, 7, 8]
    teams = [BracketTeam(str(i), f"Team {i}", seed, {}) for i, seed in enumerate(seeds)]
    original = _left_winners(teams)
    before = deepcopy(original)
    points = {1: 10, 2: 20, 3: 40, 4: 80}
    model = SeedModel()
    finalists = [PoolCandidate("Top", original), PoolCandidate("Same champion", original)]

    variants = refine_champion_paths(teams, model, points, finalists)

    assert model.calls == 16 * 15 // 2
    assert len(variants) == 5
    assert [family for family, _ in variants if family.startswith("Alternate R1")] == [
        "Alternate R1G6", "Alternate R1G8",
    ]
    assert original == before
    for family, picks in variants:
        changed = family.removeprefix("Alternate ")
        assert [p["slot"] for p, prior in zip(picks, original) if p["winner_id"] != prior["winner_id"]] == [changed]
        assert picks[-1]["winner_id"] == original[-1]["winner_id"]
        assert all(not {"leverage", "pick_reason"} & p.keys() for p in picks)

    _, picks = variants[0]
    by_slot = {pick["slot"]: pick for pick in picks}
    parent = by_slot["R2G3"]
    assert (parent["team_1_id"], parent["team_2_id"], parent["winner_id"]) == ("8", "11", "8")
    assert parent["win_prob"] == pytest.approx(0.68)
    probabilities = BracketBuilder(model, points).advancement_probabilities(teams)
    for pick in picks:
        round_num = pick["round"]
        assert pick["advance_prob"] == probabilities[pick["winner_id"]][round_num]
        assert pick["ev"] == pick["strategy_score"] == points[round_num] * pick["advance_prob"]

    # The simulator independently validates the candidates' complete topology.
    estimates = simulate_pool(
        teams, model, [PoolCandidate(family, picks) for family, picks in variants],
        PoolRules(1, points), trials=2,
    )
    assert len(estimates) == len(variants)


def test_two_team_field_has_no_non_title_flips():
    teams = [BracketTeam(str(i), f"Team {i}", i + 1, {}) for i in range(2)]
    picks = _left_winners(teams)
    assert refine_champion_paths(teams, SeedModel(), {1: 10}, [PoolCandidate("Top", picks)]) == []
