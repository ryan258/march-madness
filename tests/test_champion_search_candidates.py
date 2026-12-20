"""Check champion-conditioned plans and the ordinary bracket rule boundary."""

import numpy as np
import pytest

from src.model.bracket import BracketBuilder, BracketTeam, LeverageBracketBuilder


class CoinFlip:
    def __init__(self):
        self.calls = 0

    def predict_proba(self, differences):
        self.calls += 1
        return np.full((len(differences), 2), 0.5)


def _assert_legal(picks, teams):
    previous = [team.team_id for team in teams]
    cursor = 0
    round_num = 1
    while len(previous) > 1:
        winners = []
        for game, (left, right) in enumerate(zip(previous[::2], previous[1::2]), 1):
            pick = picks[cursor]
            assert pick["slot"] == f"R{round_num}G{game}"
            assert pick["team_1_id"] == left and pick["team_2_id"] == right
            assert pick["winner_id"] in (left, right)
            winners.append(pick["winner_id"])
            cursor += 1
        previous = winners
        round_num += 1
    assert cursor == len(picks) == len(teams) - 1


def test_one_pass_yields_an_independent_legal_bracket_per_champion():
    model = CoinFlip()
    teams = [BracketTeam(str(i), f"Team {i}", i, {}) for i in range(1, 5)]
    builder = BracketBuilder(model)

    plans = builder.build_champion_brackets(teams)

    assert model.calls == 6
    assert [plan[-1]["winner_id"] for plan in plans] == [team.team_id for team in teams]
    for picks in plans:
        _assert_legal(picks, teams)
    assert builder.build_bracket(teams) == plans[0]
    assert plans[0][1] == plans[1][1]
    plans[0][1]["winner"] = "Edited elsewhere"
    assert plans[1][1]["winner"] != "Edited elsewhere"


@pytest.mark.parametrize("strategy", ["leverage", "hybrid"])
def test_search_bypasses_rules_and_ordinary_brackets_enforce_them(strategy):
    teams = [
        BracketTeam(str(i), f"Team {i}", 5 if i == 0 else 12 if i == 1 else 1,
                    {}, {1: 20 if i == 1 else 50}, champion_viable=(i == 32))
        for i in range(64)
    ]
    model = CoinFlip()
    builder = LeverageBracketBuilder(model, strategy=strategy)
    ordinary = builder.build_bracket(teams)
    assert ordinary[0]["winner_id"] == "1"
    assert ordinary[0]["pick_reason"] == "12-over-5 rule"
    assert ordinary[-1]["winner_id"] == "32"
    assert "champion eligibility filter" in ordinary[-1]["pick_reason"]

    model.calls = 0
    plans = builder.build_champion_brackets(teams)

    assert model.calls == 64 * 63 // 2
    assert [picks[-1]["winner_id"] for picks in plans] == [team.team_id for team in teams]
    assert plans[0][0]["winner_id"] == "0"
    assert all("eligibility filter" not in picks[-1]["pick_reason"] for picks in plans)
    for picks in plans:
        _assert_legal(picks, teams)
    assert builder.build_bracket(teams) == ordinary
