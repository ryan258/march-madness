"""Explore compatible single-game changes around leading champion picks."""

from src.model.bracket import BracketBuilder, BracketTeam
from src.model.pool_simulation import PoolCandidate


def _selected_teams(
    candidate: PoolCandidate, teams_by_id: dict[str, BracketTeam], round_count: int,
) -> list[list[BracketTeam]]:
    try:
        by_slot = {pick["slot"]: teams_by_id[pick["winner_id"]] for pick in candidate.picks}
        if len(by_slot) != len(candidate.picks) or len(by_slot) != len(teams_by_id) - 1:
            raise ValueError(f"{candidate.name} needs one pick in every bracket slot.")
        return [
            [by_slot[f"R{round_num}G{game + 1}"] for game in range(len(teams_by_id) >> round_num)]
            for round_num in range(1, round_count + 1)
        ]
    except KeyError as exc:
        raise ValueError(f"{candidate.name} contains an unknown winner or a missing slot.") from exc


def _chosen_games(teams: list[BracketTeam], selected: list[list[BracketTeam]]):
    """Walk the selected bracket in round and slot order."""
    previous = teams
    for round_num, winners in enumerate(selected, 1):
        for game, (left, right, winner) in enumerate(zip(previous[::2], previous[1::2], winners)):
            if winner not in (left, right):
                raise ValueError(f"Incompatible winner at R{round_num}G{game + 1}.")
            yield round_num, game, left, right, winner
        previous = winners


def refine_champion_paths(
    teams: list[BracketTeam],
    model,
    round_points: dict[int, int],
    finalists: list[PoolCandidate],
) -> list[tuple[str, list[dict]]]:
    """Return up to two small changes per non-title round for each leading champion.

    A flipped winner must lose in the original next round. The other side
    still wins that next round, so all later picks and the champion stay fixed.
    Finalists are supplied in rank order, with one leader considered per champion.
    """
    if not finalists:
        return []

    builder = BracketBuilder(model, round_points)
    rounds, matchups = builder._round_probabilities(teams)
    round_count = len(rounds)
    teams_by_id = {team.team_id: team for team in teams}
    refined = []
    champions = set()
    for candidate in finalists:
        selected = _selected_teams(candidate, teams_by_id, round_count)
        champion = selected[-1][0]
        if champion in champions:
            continue
        champions.add(champion)

        options = [[] for _ in range(round_count - 1)]
        for round_num, game, left, right, winner in _chosen_games(teams, selected):
            if round_num == round_count or selected[round_num][game // 2] is winner:
                continue
            alternate = right if winner is left else left
            chances = rounds[round_num - 1][game]
            points = builder.round_points.get(round_num, 10)
            expected_loss = points * (min(1.0, chances[winner]) - min(1.0, chances[alternate]))
            options[round_num - 1].append((expected_loss, game, alternate))

        for round_num, choices in enumerate(options, 1):
            for _, game, alternate in sorted(choices, key=lambda option: option[:2])[:2]:
                winners = [round_winners.copy() for round_winners in selected]
                winners[round_num - 1][game] = alternate
                picks = []
                for pick_round, pick_game, left, right, winner in _chosen_games(teams, winners):
                    win_probability = matchups[left, right]
                    advance = min(1.0, rounds[pick_round - 1][pick_game][winner])
                    picks.append({
                        "slot": f"R{pick_round}G{pick_game + 1}",
                        "round": pick_round,
                        "team_1": str(left),
                        "team_2": str(right),
                        "team_1_id": left.team_id,
                        "team_2_id": right.team_id,
                        "winner": str(winner),
                        "winner_id": winner.team_id,
                        "win_prob": win_probability if winner is left else 1 - win_probability,
                        "advance_prob": advance,
                        **builder._score(winner, pick_round, advance),
                    })
                refined.append((f"Alternate R{round_num}G{game + 1}", picks))
    return refined
