"""Search legal tournament brackets and evaluate the selection on fresh draws."""

from collections import Counter
from copy import copy
from dataclasses import dataclass

from src.model.bracket import BracketBuilder, BracketTeam, LeverageBracketBuilder
from src.model.pool_search_variants import refine_champion_paths
from src.model.pool_simulation import PoolCandidate, PoolEstimate, PoolRules, simulate_pool
from src.model.tiebreaker import predict_championship_total


@dataclass(frozen=True)
class PoolSearchResult:
    """Search finalists and a separate evaluation of the two fixed brackets."""

    baseline: PoolCandidate
    recommended: PoolCandidate
    leaderboard: list[PoolEstimate]
    baseline_evaluation: PoolEstimate
    recommended_evaluation: PoolEstimate
    candidates_searched: int
    champions_searched: int
    search_seed: int
    evaluation_seed: int


def _champion_leaders(
    ranked: list[PoolEstimate], by_name: dict[str, PoolCandidate],
) -> list[PoolEstimate]:
    leaders = {}
    for estimate in ranked:
        champion = by_name[estimate.name].picks[-1]["winner_id"]
        leaders.setdefault(champion, estimate)
    return list(leaders.values())


def search_pool(
    teams: list[BracketTeam],
    model,
    rules: PoolRules,
    *,
    tiebreak_guess: int | None = None,
    trials: int = 3000,
    seed: int = 42,
    champion_filter: bool = True,
    luck_fade_threshold: float = 3.0,
    early_round_chalk_threshold: float = 0.55,
    upset_leverage_threshold: float = 2.0,
) -> PoolSearchResult:
    """Select by simulated first-place share from champion paths and local variants.

    Each candidate is tested on common tournament and opponent draws. The best
    search candidate and Pure EV baseline then share a new set of draws. Those
    estimates describe the selection without changing it. Each stage uses the
    requested trial count.
    """
    # The builders maintain reach probabilities on their own working teams.
    field = [copy(team) for team in teams]
    by_id = {team.team_id: team for team in field}
    champion_labels = Counter(str(team) for team in field)

    pure_ev = BracketBuilder(model, rules.round_points)
    builders = [("Pure EV", pure_ev)]
    for strategy in ("leverage", "hybrid"):
        builders.append((strategy.title(), LeverageBracketBuilder(
            model,
            pool_size=rules.pool_size,
            round_points=rules.round_points,
            champion_filter=champion_filter,
            luck_fade_threshold=luck_fade_threshold,
            strategy=strategy,
            early_round_chalk_threshold=early_round_chalk_threshold,
            upset_leverage_threshold=upset_leverage_threshold,
        )))

    unique: dict[tuple[tuple[str, ...], int | None], PoolCandidate] = {}
    names: set[str] = set()

    def add_candidate(family: str, picks: list[dict]) -> PoolCandidate:
        final = picks[-1]
        label = final["winner"]
        if champion_labels[label] > 1:
            label = f"{label} ({final['winner_id']})"
        guess = None
        if rules.tiebreaker == "closest_total":
            guess = tiebreak_guess
            if guess is None:
                left = by_id[final["team_1_id"]]
                right = by_id[final["team_2_id"]]
                guess = predict_championship_total(left.features, right.features)
        key = (tuple(pick["winner_id"] for pick in picks), guess)
        if key in unique:
            return unique[key]

        base_name = f"{family} — {label}"
        name = base_name
        suffix = 2
        while name in names:
            name = f"{base_name} [{suffix}]"
            suffix += 1
        candidate = PoolCandidate(name, picks, guess)
        names.add(name)
        unique[key] = candidate
        return candidate

    baseline = add_candidate("Pure EV baseline", pure_ev.build_bracket(field))
    for family, builder in builders[1:]:
        add_candidate(family, builder.build_bracket(field))
    for family, builder in builders:
        for picks in builder.build_champion_brackets(field):
            add_candidate(f"{family} path", picks)

    candidates = list(unique.values())
    by_name = {candidate.name: candidate for candidate in candidates}
    search_estimates = simulate_pool(field, model, candidates, rules, trials=trials, seed=seed)
    ranked = sorted(search_estimates, key=lambda estimate: estimate.first_place_share, reverse=True)

    # Explore alternatives within the strongest title paths, including picks
    # that change only games whose original winner loses in the next round.
    finalists = [by_name[estimate.name] for estimate in _champion_leaders(ranked, by_name)[:4]]
    variants = refine_champion_paths(field, model, rules.round_points, finalists)
    for family, picks in variants:
        add_candidate(family, picks)
    additional = list(unique.values())[len(candidates):]
    if additional:
        search_estimates.extend(simulate_pool(
            field, model, additional, rules, trials=trials, seed=seed,
        ))
        by_name.update((candidate.name, candidate) for candidate in additional)
        ranked = sorted(search_estimates, key=lambda estimate: estimate.first_place_share, reverse=True)

    recommended = by_name[ranked[0].name]

    # Each seed initializes a separate set of simulator random streams.
    evaluation_seed = int(seed) + 1
    evaluation_candidates = [baseline] if recommended is baseline else [baseline, recommended]
    evaluation = simulate_pool(
        field, model, evaluation_candidates, rules, trials=trials, seed=evaluation_seed,
    )
    by_evaluated_name = {estimate.name: estimate for estimate in evaluation}

    best_per_champion = _champion_leaders(ranked, by_name)

    return PoolSearchResult(
        baseline=baseline,
        recommended=recommended,
        leaderboard=best_per_champion[:10],
        baseline_evaluation=by_evaluated_name[baseline.name],
        recommended_evaluation=by_evaluated_name[recommended.name],
        candidates_searched=len(unique),
        champions_searched=len(best_per_champion),
        search_seed=int(seed),
        evaluation_seed=evaluation_seed,
    )
