"""Estimate first-place results against coherent sampled opponent brackets."""

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from src.model.bracket import BracketTeam
from src.model.dataset import DIFF_COLS, build_matchup_diffs
from src.model.predict import symmetric_probabilities

_OWNERSHIP_TOLERANCE = 0.005 + 1e-12


@dataclass(frozen=True)
class PoolCandidate:
    name: str
    picks: list[dict]
    tiebreak_guess: int | None = None


@dataclass(frozen=True)
class PoolRules:
    pool_size: int
    round_points: dict[int, int]
    tiebreaker: str = "split"
    championship_mean: float = 144.0
    championship_sd: float = 15.0
    opponent_guess_sd: float = 10.0


@dataclass(frozen=True)
class PoolEstimate:
    name: str
    outright_first: float
    tied_first: float
    first_place_share: float
    mean_score: float


def _is_integer(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))


def _round_points(rules: PoolRules, team_count: int, round_count: int) -> list[int]:
    if not _is_integer(rules.pool_size) or rules.pool_size < 1:
        raise ValueError("Pool size must be a positive integer including your entry.")
    if rules.tiebreaker not in {"split", "closest_total"}:
        raise ValueError("Choose split ties or closest championship total.")
    mean = rules.championship_mean
    if not isinstance(mean, Real) or not math.isfinite(mean) or mean <= 0:
        raise ValueError("Championship mean must be a positive finite number.")
    for label, spread in (
        ("Championship spread", rules.championship_sd),
        ("Opponent guess spread", rules.opponent_guess_sd),
    ):
        if not isinstance(spread, Real) or not math.isfinite(spread) or spread < 0:
            raise ValueError(f"{label} must be a nonnegative finite number.")
    points = [rules.round_points.get(round_num) for round_num in range(1, round_count + 1)]
    if any(not _is_integer(value) or value < 0 for value in points):
        raise ValueError("Enter nonnegative integer points for every round.")
    points = [int(value) for value in points]
    maximum = sum((team_count >> round_num) * value for round_num, value in enumerate(points, 1))
    if maximum > np.iinfo(np.int64).max:
        raise ValueError("Configured scoring exceeds the simulator's integer range.")
    return points


def _candidate_winners(
    candidate: PoolCandidate, team_ids: list[str], round_count: int,
) -> list[np.ndarray]:
    by_slot = {}
    for pick in candidate.picks:
        slot = pick.get("slot") if isinstance(pick, dict) else None
        if not isinstance(slot, str) or slot in by_slot:
            raise ValueError(f"{candidate.name} needs one pick per bracket slot.")
        by_slot[slot] = pick

    rounds = []
    positions = {team_id: i for i, team_id in enumerate(team_ids)}
    previous = team_ids
    for round_num in range(1, round_count + 1):
        winners = []
        for game, (left, right) in enumerate(zip(previous[::2], previous[1::2]), 1):
            slot = f"R{round_num}G{game}"
            pick = by_slot.pop(slot, {})
            winner = str(pick.get("winner_id", ""))
            if (
                winner not in (left, right)
                or pick.get("round", round_num) != round_num
                or str(pick.get("team_1_id", left)) != left
                or str(pick.get("team_2_id", right)) != right
            ):
                raise ValueError(f"{candidate.name} has a missing or incompatible pick at {slot}.")
            winners.append(winner)
        rounds.append(np.array([positions[winner] for winner in winners], dtype=np.intp))
        previous = winners

    if by_slot:
        raise ValueError(f"{candidate.name} has picks outside the main draw.")
    return rounds


def _matchup_probabilities(teams: list[BracketTeam], model) -> np.ndarray:
    left, right = np.triu_indices(len(teams), k=1)
    rows = [
        build_matchup_diffs(teams[i].features, teams[j].features, teams[i].seed, teams[j].seed)
        for i, j in zip(left, right)
    ]
    differences = np.array([[row[column] for column in DIFF_COLS] for row in rows])
    probabilities = symmetric_probabilities(model, differences)
    matchup = np.zeros((len(teams), len(teams)))
    matchup[left, right] = probabilities
    matchup[right, left] = 1 - probabilities
    return matchup


def _ownership_distributions(teams: list[BracketTeam], round_count: int) -> list[np.ndarray]:
    """Construct conditional opponent draw CDFs, from the title game down."""
    try:
        shares = np.array([
            [team.public_pick_pct[round_num] for team in teams]
            for round_num in range(1, round_count + 1)
        ], dtype=float) / 100.0
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Opponent ownership needs a percentage for every team and round.") from exc
    if not np.isfinite(shares).all() or np.any((shares < 0) | (shares > 1)):
        raise ValueError("Opponent ownership percentages must be from 0 to 100.")
    if np.any(shares[1:] - shares[:-1] > _OWNERSHIP_TOLERANCE):
        raise ValueError("Opponent ownership cannot increase between rounds.")

    distributions = []
    parent = np.zeros(len(teams))
    for round_num in range(round_count, 0, -1):
        width = 1 << round_num
        marginal = shares[round_num - 1].reshape(-1, width)
        if np.any(np.abs(marginal.sum(axis=1) - 1) > _OWNERSHIP_TOLERANCE):
            raise ValueError(f"Opponent ownership for each round {round_num} game must total 100% within rounding.")
        forced = parent.reshape(-1, width)
        remaining = np.maximum(1 - forced.sum(axis=1, keepdims=True), 0)
        weights = np.maximum(marginal - forced, 0)
        # Rounded percentages can leave a small residual mass with no positive
        # residual weight. Use the reported game shares for that leftover mass.
        weights = np.where(weights.sum(axis=1, keepdims=True) > 0, weights, marginal)
        conditional = weights / weights.sum(axis=1, keepdims=True)
        cdf = np.minimum(np.cumsum(conditional, axis=1), 1)
        cdf[:, -1] = 1
        distributions.append(cdf)
        parent = (forced + remaining * conditional).ravel()
    return distributions[::-1]


def _draw_actual(
    matchup: np.ndarray, round_count: int, batch: int, rng: np.random.Generator,
) -> list[np.ndarray]:
    rounds = []
    uniforms = rng.random((batch, len(matchup) - 1))
    previous = np.broadcast_to(np.arange(len(matchup)), (batch, len(matchup)))
    start = 0
    for _ in range(round_count):
        left, right = previous[:, ::2], previous[:, 1::2]
        end = start + left.shape[1]
        previous = np.where(uniforms[:, start:end] < matchup[left, right], left, right)
        rounds.append(previous)
        start = end
    return rounds


def _draw_opponent_round(
    cdf: np.ndarray,
    parents: np.ndarray | None,
    shape: tuple[int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    games, width = cdf.shape
    winners = np.empty((*shape, games), dtype=np.intp)
    for game, distribution in enumerate(cdf):
        start = game * width
        drawn = start + np.searchsorted(distribution, rng.random(shape), side="right")
        if parents is not None:
            parent = parents[:, :, game // 2]
            drawn = np.where((parent >= start) & (parent < start + width), parent, drawn)
        winners[:, :, game] = drawn
    return winners


def _score_opponents(
    actual: list[np.ndarray],
    distributions: list[np.ndarray],
    points: list[int],
    shape: tuple[int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    scores = np.zeros(shape, dtype=np.int64)
    parents = None
    for truth, cdf, value in reversed(list(zip(actual, distributions, points))):
        parents = _draw_opponent_round(cdf, parents, shape, rng)
        scores += np.count_nonzero(parents == truth[:, None, :], axis=2) * value
    return scores


def _rounded_totals(
    rng: np.random.Generator, mean: float, spread: float, size: int | tuple[int, int],
) -> np.ndarray:
    totals = np.maximum(1, np.rint(rng.normal(mean, spread, size)))
    if not np.isfinite(totals).all():
        raise ValueError("Championship total assumptions produced an invalid draw.")
    return totals


def simulate_pool(
    teams: list[BracketTeam],
    model,
    candidates: list[PoolCandidate],
    rules: PoolRules,
    *,
    trials: int = 3000,
    seed: int = 42,
) -> list[PoolEstimate]:
    """Compare candidate entries using the same tournament and opponent draws.

    The field is already resolved. Public ownership describes round winners
    within that field. Championship totals and opponent guesses use independent
    rounded normal draws around the configured mean for closest-total ties.
    """
    team_count = len(teams)
    if team_count not in (2, 4, 8, 16, 32, 64):
        raise ValueError("Pool simulation needs 2–64 teams in resolved bracket order.")
    ids = [team.team_id for team in teams]
    if any(not team_id.strip() for team_id in ids) or len(set(ids)) != team_count:
        raise ValueError("Every bracket team needs a distinct team ID.")
    if any(not _is_integer(team.seed) or not 1 <= team.seed <= 16 for team in teams):
        raise ValueError("Every bracket team needs a seed from 1 to 16.")
    if not _is_integer(trials) or trials < 1 or not _is_integer(seed) or seed < 0:
        raise ValueError("Use a positive integer trial count and a nonnegative integer random seed.")
    names = [candidate.name.strip() if isinstance(candidate.name, str) else "" for candidate in candidates]
    if not names or not all(names) or len(set(names)) != len(names):
        raise ValueError("Give each candidate entry a distinct name.")

    round_count = team_count.bit_length() - 1
    points = _round_points(rules, team_count, round_count)
    closest = rules.tiebreaker == "closest_total"
    for candidate in candidates:
        guess = candidate.tiebreak_guess
        if (closest or guess is not None) and (not _is_integer(guess) or guess < 1):
            raise ValueError(f"{candidate.name} needs a positive integer championship total guess.")

    picks = [_candidate_winners(candidate, ids, round_count) for candidate in candidates]
    opponents = rules.pool_size - 1
    distributions = _ownership_distributions(teams, round_count) if opponents else []
    matchup = _matchup_probabilities(teams, model)
    actual_rng, opponent_rng, championship_rng, guess_rng = [
        np.random.default_rng(stream) for stream in np.random.SeedSequence(seed).spawn(4)
    ]
    totals = np.zeros((len(candidates), 4))
    batch_limit = max(1, min(128, 65536 // max(opponents, 1)))

    for start in range(0, trials, batch_limit):
        batch = min(batch_limit, trials - start)
        shape = (batch, opponents)
        actual = _draw_actual(matchup, round_count, batch, actual_rng)
        opponent_scores = _score_opponents(actual, distributions, points, shape, opponent_rng)
        best = opponent_scores.max(axis=1, initial=-1)
        co_leaders = opponent_scores == best[:, None]

        if closest:
            championship = _rounded_totals(
                championship_rng, rules.championship_mean, rules.championship_sd, batch,
            )
            opponent_guesses = _rounded_totals(
                guess_rng, rules.championship_mean, rules.opponent_guess_sd, shape,
            )
            opponent_errors = np.abs(opponent_guesses - championship[:, None])
            best_error = np.where(co_leaders, opponent_errors, np.inf).min(axis=1, initial=np.inf)
            co_leaders &= opponent_errors == best_error[:, None]
        tied_opponents = co_leaders.sum(axis=1)

        for index, (candidate, winners) in enumerate(zip(candidates, picks)):
            scores = sum(
                np.count_nonzero(truth == picked, axis=1) * value
                for truth, picked, value in zip(actual, winners, points)
            )
            outright = scores > best
            tied = scores == best
            if closest:
                error = np.abs(championship - candidate.tiebreak_guess)
                outright |= tied & (error < best_error)
                tied &= error == best_error
            totals[index] += (
                outright.sum(),
                tied.sum(),
                outright.sum() + (tied / (tied_opponents + 1)).sum(),
                scores.sum(dtype=float),
            )

    return [
        PoolEstimate(candidate.name, *map(float, summary / trials))
        for candidate, summary in zip(candidates, totals)
    ]
