"""Tempo-based estimate of championship game total points."""

import math

HISTORICAL_AVG_TOTAL = 144
LEAGUE_AVG_TEMPO = 67.5


def _tempo(features: dict) -> float:
    try:
        tempo = float(features.get("adj_tempo", LEAGUE_AVG_TEMPO))
    except (TypeError, ValueError, OverflowError):
        return LEAGUE_AVG_TEMPO
    return tempo if math.isfinite(tempo) and tempo > 0 else LEAGUE_AVG_TEMPO


def predict_championship_total(team_1_features: dict, team_2_features: dict) -> int:
    """Scale a 144-point reference total by the finalists' average tempo."""
    average_tempo = (_tempo(team_1_features) + _tempo(team_2_features)) / 2
    return round(HISTORICAL_AVG_TOTAL * average_tempo / LEAGUE_AVG_TEMPO)
