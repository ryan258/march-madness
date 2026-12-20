"""Tournament probabilities and compatible picks for a fixed bracket field."""

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.model.predict import predict_matchup

DEFAULT_ROUND_POINTS = {1: 10, 2: 20, 3: 40, 4: 80, 5: 160, 6: 320}
ROUND_WEIGHTS = {1: 0.1, 2: 0.2, 3: 0.5, 4: 0.7, 5: 0.9, 6: 1.0}


class BracketTeam:
    """A team assigned to a first-round slot."""

    def __init__(
        self,
        team_id: str,
        name: str,
        seed: int,
        features: dict,
        public_pick_pct: dict[int, float] | None = None,
        champion_viable: bool | None = None,
    ):
        self.team_id = str(team_id)
        self.name = name
        self.seed = seed
        self.features = features
        self.reach_prob = {1: 1.0}
        self.public_pick_pct = public_pick_pct or {}
        self.champion_viable = bool(champion_viable) if pd.notna(champion_viable) else None

    def __repr__(self):
        return f"({self.seed}) {self.name}"


@dataclass
class _Plan:
    score: float
    picks: list[dict]


def _pick_order(pick: dict) -> tuple[int, int]:
    return pick["round"], int(pick["slot"].split("G")[1])


class BracketBuilder:
    """Maximize expected bracket points for a fixed field and matchup model."""

    def __init__(self, model, round_points: dict[int, int] | None = None):
        self.model = model
        self.round_points = round_points or DEFAULT_ROUND_POINTS

    def _matchup(self, left: BracketTeam, right: BracketTeam) -> float:
        probability = predict_matchup(
            self.model,
            {**left.features, "seed": left.seed},
            {**right.features, "seed": right.seed},
        )
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError(f"Invalid matchup probability for {left.name} and {right.name}.")
        return probability

    def _round_probabilities(
        self, teams: list[BracketTeam]
    ) -> tuple[list[list[dict[BracketTeam, float]]], dict[tuple[BracketTeam, BracketTeam], float]]:
        if len(teams) not in (64, 32, 16, 8, 4, 2):
            raise ValueError(f"Expected 2–64 teams in a power-of-two field, got {len(teams)}.")
        if len({team.team_id for team in teams}) != len(teams):
            raise ValueError("Each team must occupy exactly one resolved bracket slot.")

        previous = [{team: 1.0} for team in teams]
        rounds = []
        matchups = {}
        while len(previous) > 1:
            games = []
            for left, right in zip(previous[::2], previous[1::2]):
                winners = dict.fromkeys((*left, *right), 0.0)
                for team_a, reach_a in left.items():
                    for team_b, reach_b in right.items():
                        probability = self._matchup(team_a, team_b)
                        matchups[team_a, team_b] = probability
                        joint_reach = reach_a * reach_b
                        winners[team_a] += joint_reach * probability
                        winners[team_b] += joint_reach * (1 - probability)
                games.append(winners)
            rounds.append(games)
            previous = games
        return rounds, matchups

    def advancement_probabilities(self, teams: list[BracketTeam]) -> dict[str, dict[int, float]]:
        """Return each team's marginal probability of winning each round."""
        rounds, _ = self._round_probabilities(teams)
        return {
            team.team_id: {
                round_num: min(1.0, probability)
                for round_num, games in enumerate(rounds, 1)
                for game in games
                for candidate, probability in game.items()
                if candidate is team
            }
            for team in teams
        }

    def _score(self, team: BracketTeam, round_num: int, advance_prob: float) -> dict:
        points = self.round_points.get(round_num, 10)
        ev = advance_prob * points
        return {"points": points, "ev": ev, "strategy_score": ev}

    def _opening_pick(
        self, left: BracketTeam, right: BracketTeam, left_prob: float
    ) -> BracketTeam | None:
        return None

    def _title_candidates(
        self, plans: dict[BracketTeam, _Plan], final_round: int
    ) -> tuple[dict[BracketTeam, _Plan], str]:
        return plans, ""

    def build_bracket(self, teams: list[BracketTeam]) -> list[dict]:
        """Choose a compatible set of picks from teams in first-round slot order."""
        plans, final_round = self._build_plans(teams, apply_opening_rule=True)
        candidates, title_reason = self._title_candidates(plans, final_round)
        picks = max(candidates.values(), key=lambda plan: plan.score).picks
        if title_reason:
            pick = picks[-1]
            pick["pick_reason"] = " · ".join(filter(None, (pick.get("pick_reason"), title_reason)))
        return sorted(picks, key=_pick_order)

    def build_champion_brackets(self, teams: list[BracketTeam]) -> list[list[dict]]:
        """Return each team's highest-scoring legal bracket in first-round slot order.

        The champion search considers the entire field without enforcing the
        optional opening upset or title eligibility rules.
        """
        plans, _ = self._build_plans(teams, apply_opening_rule=False)
        return [
            sorted((pick.copy() for pick in plans[team].picks), key=_pick_order)
            for team in teams
        ]

    def _build_plans(
        self, teams: list[BracketTeam], *, apply_opening_rule: bool,
    ) -> tuple[dict[BracketTeam, _Plan], int]:
        rounds, matchups = self._round_probabilities(teams)
        previous = [{team: _Plan(0.0, [])} for team in teams]
        for team in teams:
            team.reach_prob = {1: 1.0}

        for round_num, games in enumerate(rounds, 1):
            next_round = []
            for game_num, (probabilities, left, right) in enumerate(
                zip(games, previous[::2], previous[1::2]), 1
            ):
                # For a fixed winning team, the other half can keep its highest-scoring plan.
                best_left = max(left, key=lambda team: left[team].score)
                best_right = max(right, key=lambda team: right[team].score)
                forced = (
                    self._opening_pick(best_left, best_right, matchups[best_left, best_right])
                    if apply_opening_rule and round_num == 1 else None
                )
                plans = {}
                for winner, advance_prob in probabilities.items():
                    advance_prob = min(1.0, advance_prob)
                    winner.reach_prob[round_num + 1] = advance_prob
                    if (winner not in left and winner not in right) or (forced and winner is not forced):
                        continue

                    team_a = winner if winner in left else best_left
                    team_b = winner if winner in right else best_right
                    matchup_prob = matchups[team_a, team_b]
                    scores = self._score(winner, round_num, advance_prob)
                    pick = {
                        "slot": f"R{round_num}G{game_num}",
                        "round": round_num,
                        "team_1": str(team_a),
                        "team_2": str(team_b),
                        "team_1_id": team_a.team_id,
                        "team_2_id": team_b.team_id,
                        "winner": str(winner),
                        "winner_id": winner.team_id,
                        "win_prob": matchup_prob if winner is team_a else 1 - matchup_prob,
                        "advance_prob": advance_prob,
                        **scores,
                    }
                    if forced is not None:
                        pick["pick_reason"] = "12-over-5 rule"
                    plan_a, plan_b = left[team_a], right[team_b]
                    plans[winner] = _Plan(
                        plan_a.score + plan_b.score + scores["strategy_score"],
                        [*plan_a.picks, *plan_b.picks, pick],
                    )
                next_round.append(plans)
            previous = next_round

        return previous[0], len(rounds)

    def export_picks_csv(self, picks: list[dict], output_path: str | Path) -> None:
        """Export pick identities, probabilities, and scores."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        columns = list(dict.fromkeys(key for pick in picks for key in pick))
        if not columns:
            return
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(picks)


class LeverageBracketBuilder(BracketBuilder):
    """Choose compatible picks using a round-weighted public-ownership heuristic."""

    def __init__(
        self,
        model,
        pool_size: int = 285,
        round_points: dict[int, int] | None = None,
        champion_filter: bool = True,
        luck_fade_threshold: float = 3.0,
        *,
        strategy: str = "leverage",
        early_round_chalk_threshold: float = 0.55,
        upset_leverage_threshold: float = 1.5,
    ):
        super().__init__(model, round_points)
        if pool_size < 1:
            raise ValueError("Pool size must be at least one entry.")
        if strategy not in {"leverage", "hybrid"}:
            raise ValueError(f"Unknown pool strategy: {strategy}.")
        self.pool_size = pool_size
        self.champion_filter = champion_filter
        self.luck_fade_threshold = luck_fade_threshold
        self.strategy = strategy
        self.early_round_chalk_threshold = early_round_chalk_threshold
        self.upset_leverage_threshold = upset_leverage_threshold

    def _get_public_pct(self, team: BracketTeam, round_num: int) -> float:
        pct = float(team.public_pick_pct.get(round_num, 50.0))
        if not math.isfinite(pct) or not 0 <= pct <= 100:
            raise ValueError(f"Invalid round {round_num} public pick percentage for {team.name}.")
        return pct

    def _apply_luck_fade(self, win_prob: float, team: BracketTeam) -> float:
        try:
            luck = float(team.features.get("luck", 0))
        except (TypeError, ValueError, OverflowError):
            return win_prob
        if math.isfinite(luck) and luck > self.luck_fade_threshold:
            return win_prob * 0.85
        return win_prob

    def _matchup(self, left: BracketTeam, right: BracketTeam) -> float:
        raw_prob = super()._matchup(left, right)
        left_prob = self._apply_luck_fade(raw_prob, left)
        right_prob = self._apply_luck_fade(1 - raw_prob, right)
        return left_prob / (left_prob + right_prob)

    def _compute_leverage(self, win_prob: float, public_pct: float) -> float:
        return win_prob / max(public_pct / 100.0, 0.01)

    def _compute_pool_ev(
        self, reach_prob: float, win_prob: float, points: int, public_pct: float
    ) -> float:
        expected_sharers = self.pool_size * (public_pct / 100.0)
        return reach_prob * win_prob * points / max(expected_sharers, 1.0)

    def _blend_ev(self, raw_ev: float, pool_ev: float, round_num: int) -> float:
        weight = ROUND_WEIGHTS[round_num]
        if self.strategy == "hybrid":
            weight *= 0.5
        return (1 - weight) * raw_ev + weight * pool_ev

    def _score(self, team: BracketTeam, round_num: int, advance_prob: float) -> dict:
        scores = super()._score(team, round_num, advance_prob)
        pct = self._get_public_pct(team, round_num)
        pool_ev = self._compute_pool_ev(1.0, advance_prob, scores["points"], pct)
        leverage = self._compute_leverage(advance_prob, pct)
        scores.update(
            public_pct=pct,
            pool_ev=pool_ev,
            leverage=leverage,
            strategy_score=self._blend_ev(scores["ev"], pool_ev, round_num),
            pick_reason=f"round value ({leverage:.1f}× ownership)",
        )
        return scores

    def _opening_pick(
        self, left: BracketTeam, right: BracketTeam, left_prob: float
    ) -> BracketTeam | None:
        if {left.seed, right.seed} != {5, 12}:
            return None
        underdog, probability = (left, left_prob) if left.seed == 12 else (right, 1 - left_prob)
        leverage = self._compute_leverage(probability, self._get_public_pct(underdog, 1))
        if (
            probability > 0.45
            and 1 - probability < self.early_round_chalk_threshold
            and leverage > self.upset_leverage_threshold
        ):
            return underdog
        return None

    def _title_candidates(
        self, plans: dict[BracketTeam, _Plan], final_round: int
    ) -> tuple[dict[BracketTeam, _Plan], str]:
        if final_round != 6 or not self.champion_filter:
            return plans, ""
        viable = {team: plan for team, plan in plans.items() if team.champion_viable is True}
        if viable:
            return viable, "champion eligibility filter"
        return plans, "no eligible title pick available under current rules"


def _feature_rows(features: pd.DataFrame) -> dict[str, dict]:
    if features.empty:
        return {}
    frame = features.copy()
    frame["team_id"] = frame["team_id"].astype(str)
    if "season" in frame:
        frame = frame.sort_values("season", kind="stable")
    return frame.drop_duplicates("team_id", keep="last").set_index("team_id").to_dict("index")


def build_bracket_from_features(
    model,
    features: pd.DataFrame,
    bracket_teams: list[dict],
    round_points: dict[int, int] | None = None,
) -> list[dict]:
    """Build expected-points picks from team dictionaries in resolved slot order."""
    rows = _feature_rows(features)
    teams = [
        BracketTeam(
            team["team_id"], team["name"], team["seed"],
            rows.get(str(team["team_id"]), {}),
        )
        for team in bracket_teams
    ]
    return BracketBuilder(model, round_points).build_bracket(teams)


def build_leverage_bracket_from_features(
    model,
    features: pd.DataFrame,
    bracket_teams: list[dict],
    pool_size: int = 285,
    round_points: dict[int, int] | None = None,
    champion_filter: bool = True,
    luck_fade_threshold: float = 3.0,
    public_picks_csv: pd.DataFrame | None = None,
) -> list[dict]:
    """Build public-ownership picks from team dictionaries in resolved slot order."""
    from src.data.public_picks import PublicPicksLoader, field_pick_percentages

    rows = _feature_rows(features)
    estimates = {}
    if len(bracket_teams) == 64:
        identities = [
            (str(team["team_id"]), team.get("name", str(team["team_id"])), team["seed"])
            for team in bracket_teams
        ]
        estimates, _ = field_pick_percentages(identities, public_picks_csv)
    teams = []
    for team in bracket_teams:
        team_id = str(team["team_id"])
        name = team.get("name", team_id)
        seed = team["seed"]
        features = rows.get(team_id, {})
        public_pct = team.get("public_pick_pct")
        if public_pct is None:
            public_pct = estimates.get(team_id)
            if public_pct is None:
                public_pct = PublicPicksLoader.get_pick_pct_for_team(
                    seed, name, public_picks_csv, team_id=team_id,
                )
        viability = team.get("champion_viable", features.get("champion_viable"))
        teams.append(BracketTeam(
            team_id, name, seed, features, public_pct,
            bool(viability) if pd.notna(viability) else None,
        ))

    builder = LeverageBracketBuilder(
        model, pool_size, round_points, champion_filter, luck_fade_threshold,
    )
    return builder.build_bracket(teams)
