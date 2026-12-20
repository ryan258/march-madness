"""Build and compare candidate brackets for a single entry in a local pool."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import pandas as pd

from src.app.workspace import build_field_teams
from src.model.bracket import BracketBuilder, BracketTeam, LeverageBracketBuilder
from src.model.pool_simulation import PoolCandidate, PoolEstimate, PoolRules, simulate_pool
from src.model.tiebreaker import predict_championship_total

if TYPE_CHECKING:
    from src.model.pool_search import PoolSearchResult


@dataclass
class PoolComparison:
    """Brackets and estimated results from one shared simulation."""

    candidates: list[PoolCandidate]
    estimates: list[PoolEstimate]
    play_ins: list[dict]
    ownership_teams: int


def _default_total_guess(picks: list[dict], by_id: dict[str, BracketTeam]) -> int:
    final = max(picks, key=lambda pick: pick["round"])
    return predict_championship_total(
        by_id[final["team_1_id"]].features,
        by_id[final["team_2_id"]].features,
    )


def _rescore_saved_picks(candidate: PoolCandidate, round_points: dict[int, int]) -> PoolCandidate:
    picks = []
    for pick in candidate.picks:
        points = round_points[pick["round"]]
        if points == pick.get("points"):
            picks.append(pick)
            continue
        updated = {**pick, "points": points, "ev": pick["advance_prob"] * points}
        updated.pop("strategy_score", None)
        updated.pop("pool_ev", None)
        picks.append(updated)
    return replace(candidate, picks=picks)


def compare_pool_strategies(
    field: pd.DataFrame,
    features: pd.DataFrame,
    model,
    rules: PoolRules,
    *,
    ownership: pd.DataFrame | None = None,
    tiebreak_guess: int | None = None,
    trials: int = 3000,
    seed: int = 42,
    champion_filter: bool = True,
    luck_fade_threshold: float = 3.0,
    early_round_chalk_threshold: float = 0.55,
    upset_leverage_threshold: float = 2.0,
    extra_candidates: list[PoolCandidate] | None = None,
) -> PoolComparison:
    """Compare Pure EV, Leverage, Hybrid, and optional saved brackets.

    The same resolved field, model, scoring, and opponent picks apply to all
    candidates. An unresolved Opening Round is resolved once, so the result
    is conditional on the listed projections.
    """
    teams, play_ins, supplied = build_field_teams(
        field, features, model, ownership, include_ownership=True,
    )
    builders = [("Pure EV", BracketBuilder(model, rules.round_points))]
    for label, strategy in (("Leverage", "leverage"), ("Hybrid", "hybrid")):
        builder = LeverageBracketBuilder(
            model,
            pool_size=rules.pool_size,
            round_points=rules.round_points,
            champion_filter=champion_filter,
            luck_fade_threshold=luck_fade_threshold,
            strategy=strategy,
            early_round_chalk_threshold=early_round_chalk_threshold,
            upset_leverage_threshold=upset_leverage_threshold,
        )
        builders.append((label, builder))

    candidates = [PoolCandidate(label, builder.build_bracket(teams)) for label, builder in builders]
    candidates.extend(extra_candidates or [])
    if rules.tiebreaker == "closest_total":
        by_id = {team.team_id: team for team in teams}
        configured = []
        for candidate in candidates:
            guess = candidate.tiebreak_guess
            if guess is None:
                guess = tiebreak_guess
            if guess is None:
                guess = _default_total_guess(candidate.picks, by_id)
            configured.append(replace(candidate, tiebreak_guess=guess))
        candidates = configured

    estimates = simulate_pool(teams, model, candidates, rules, trials=trials, seed=seed)
    generated = len(builders)
    candidates[generated:] = [
        _rescore_saved_picks(candidate, rules.round_points) for candidate in candidates[generated:]
    ]
    return PoolComparison(
        candidates=candidates,
        estimates=sorted(estimates, key=lambda estimate: estimate.first_place_share, reverse=True),
        play_ins=play_ins,
        ownership_teams=sum(bool(rounds) for rounds in supplied.values()),
    )


@dataclass
class PoolSearchComparison:
    """Search results and the field/ownership context shared by both stages."""

    result: "PoolSearchResult"
    play_ins: list[dict]
    ownership_teams: int


def search_pool_strategies(
    field: pd.DataFrame,
    features: pd.DataFrame,
    model,
    rules: PoolRules,
    *,
    ownership: pd.DataFrame | None = None,
    tiebreak_guess: int | None = None,
    trials: int = 3000,
    seed: int = 42,
    champion_filter: bool = True,
    luck_fade_threshold: float = 3.0,
    early_round_chalk_threshold: float = 0.55,
    upset_leverage_threshold: float = 2.0,
) -> PoolSearchComparison:
    """Search the same resolved field and ownership inputs used for comparison."""
    from src.model.pool_search import search_pool

    teams, play_ins, supplied = build_field_teams(
        field, features, model, ownership, include_ownership=True,
    )
    result = search_pool(
        teams, model, rules, tiebreak_guess=tiebreak_guess, trials=trials, seed=seed,
        champion_filter=champion_filter, luck_fade_threshold=luck_fade_threshold,
        early_round_chalk_threshold=early_round_chalk_threshold,
        upset_leverage_threshold=upset_leverage_threshold,
    )
    return PoolSearchComparison(
        result=result,
        play_ins=play_ins,
        ownership_teams=sum(bool(rounds) for rounds in supplied.values()),
    )
