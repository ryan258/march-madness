"""Generate a small offline example using clearly synthetic tournament data."""

import random
from pathlib import Path

import pandas as pd
import yaml

from src.config import Config
from src.data.storage import save_parquet
from src.data.tournament_field import load_tournament_field, validate_tournament_results

SEEDS_IN_SLOT_ORDER = (1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15)
DEMO_SEASONS = (2023, 2024, 2025)


def demo_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return complete fields, dated team features, and game labels for three example seasons."""
    rng = random.Random(2018)
    fields, features, results = [], [], []
    for season in DEMO_SEASONS:
        teams = []
        for index, seed in enumerate(SEEDS_IN_SLOT_ORDER * 4, start=1):
            region = ("East", "West", "South", "Midwest")[(index - 1) // 16]
            team_id = f"demo-{index:02d}"
            name = f"Demo {region} {seed}"
            teams.append((team_id, name, seed))
            fields.append({
                "season": season, "slot": index, "region": region, "team_id": team_id,
                "team_name": name, "seed": seed,
            })
            offense = round(119 - 1.2 * seed + rng.uniform(-2, 2), 2)
            defense = round(90 + 1.2 * seed + rng.uniform(-2, 2), 2)
            features.append({
                "season": season, "team_id": team_id, "team_name": name,
                "efficiency_ratio": offense / defense, "off_efficiency": offense,
                "def_efficiency": defense, "momentum": 12 - seed + rng.uniform(-4, 4),
                "sos": 6 - seed / 2, "upset_propensity": 0.3 + seed / 100,
                "adj_o": offense, "adj_d": defense, "adj_tempo": 65.0 + (index % 6),
                "luck": 0.0, "champion_viable": seed <= 5,
                "feature_cutoff": f"{season}-03-15T00:00:00Z",
                "boxscore_last_game": f"{season}-03-12T19:00:00Z",
                "advanced_as_of": f"{season}-03-13T00:00:00Z",
            })
        for round_num in range(1, 7):
            advancing = []
            for index, (first, second) in enumerate(zip(teams[::2], teams[1::2]), start=1):
                chance = 0.5 + (second[2] - first[2]) / 36
                first_wins = rng.random() < chance
                advancing.append(first if first_wins else second)
                results.append({
                    "season": season, "round": round_num, "game_id": f"demo-{season}-{round_num}-{index}",
                    "team_1_id": first[0], "team_1_name": first[1], "seed_1": first[2],
                    "score_1": 75 if first_wins else 68, "team_1_win": int(first_wins),
                    "team_2_id": second[0], "team_2_name": second[1], "seed_2": second[2],
                    "score_2": 68 if first_wins else 75,
                    "game_date": f"{season}-03-{16 + round_num * 2}T19:00:00Z",
                    "source": "Synthetic offline example",
                })
            teams = advancing
    return pd.DataFrame(fields), pd.DataFrame(features), validate_tournament_results(pd.DataFrame(results))


def make_demo(config_path: Path) -> tuple[Path, pd.DataFrame, pd.DataFrame]:
    """Write the synthetic example inside its own local data directory."""
    with config_path.open(encoding="utf-8") as file:
        settings = yaml.safe_load(file)
    path = config_path.resolve().parent / "data" / "demo" / "config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    settings["seasons"] = list(DEMO_SEASONS)
    settings["demo_mode"] = True
    settings["paths"] = {
        "raw_data": "raw", "processed_data": "processed", "tournament_data": "tournaments",
        "external_data": "external", "models": "models", "fields": "fields", "runs": "runs",
    }
    path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    config = Config.load(path)
    fields, features, results = demo_tables()
    save_parquet(features, config.processed_data_path / "features.parquet")
    save_parquet(results, config.tournament_data_path / "tournament_results.parquet")
    config.field_data_path.mkdir(parents=True, exist_ok=True)
    for season, field in fields.groupby("season"):
        field_path = config.field_data_path / f"field_{season}.csv"
        field.to_csv(field_path, index=False)
        load_tournament_field(field_path, season)
    return path, features, results
