# Data sources and local imports

Run `python -m src status` to inspect the current results cache, features, models, and saved bracket paths. Data preparation uses local files by default. Add `--refresh` to a preparation command when you want it to fetch provider data.

## Historical tournament results

`prepare --results PATH` accepts CSV or Parquet with the following columns.

| Columns | Meaning |
|---|---|
| `season`, `game_id`, `round`, `game_date` | Tournament year, stable game identifier, round number, and ISO game date or timestamp |
| `team_1_id`, `team_1_name`, `seed_1`, `score_1` | First team and its official seed and score |
| `team_2_id`, `team_2_name`, `seed_2`, `score_2` | Second team and its official seed and score |
| `team_1_win` | 1 if team 1 advanced, otherwise 0 |

Use team IDs that match the feature file. Use the provider's canonical form for numeric IDs. Keep one row per game. The main bracket must contain 32, 16, 8, 4, 2, and 1 games in rounds 1 through 6, with winners progressing into the next round. Omit opening-round games or include the complete set with round 0. Optional `region` labels the historical regions, and optional `source` records provenance. For an official advancement without a played game, set `walkover` to true, record both scores as 0, and set the advancing team in `team_1_win`. The walkover preserves the bracket path and is excluded from model fitting.

```sh
python -m src prepare --seasons 2024 2025 --results /path/to/results.csv --features /path/to/features.parquet
```

Training also requires an earlier `boxscore_last_game` and one `feature_cutoff` per season, with each result dated on or after that season's cutoff. The validated results cache lives at `data/tournaments/tournament_results.parquet`. A successful import preserves other valid seasons and keeps a sibling copy of any invalid cache it replaces.

`prepare --refresh` uses ESPN scoreboard windows for 2018, 2019, and 2021–2025. The scraper looks for NCAA tournament round notes, official seeds, and completed games or explicit cancelled-game advancements. It can retry a date range one day at a time. If ESPN supplies incomplete or unfamiliar data, the season fails validation and any valid cached copy is retained. Use a complete local import for seasons without a configured window, or when the provider omits a game or an official advancement. The 2020 tournament was cancelled.

## Bracket field for generating picks

Upload a field CSV in the app or place it at `data/fields/field_YEAR.csv`. Its required header is `season,slot,region,team_id,team_name,seed`. Use canonical team IDs and slots 1–64 in bracket order. Adjacent slots play one another, each consecutive group of 16 belongs to a region, and regions 1–2 and 3–4 meet in the semifinals. Preserve the regional paths from the official bracket. For an unresolved opening-round game, include both teams in the same slot with the same seed and region. For a resolved slot, include the advancing team only. Main-draw forecasts for unresolved fields assume the displayed projected opening-round winners.

Historical fields can also be reconstructed from validated results. A field CSV can be used before any games are played. It contains no outcome labels.

## Team boxscores and features

The main feature pipeline reads `data/raw/team_boxscores.parquet`. `python -m src features --refresh` can fetch the configured seasons through sportsdataverse, with a fallback to its published Parquet assets. The loader normalizes schema aliases, accepts pandas and Polars returns, checks required statistics and dates, and retains a valid cached season when a refresh omits prior games.

The normalized raw schema requires `season`, `team_id`, `game_date`, `team_score`, `opponent_team_score`, `field_goals_attempted`, `offensive_rebounds`, `turnovers`, and `free_throws_attempted`. Optional opponent IDs, shooting counts, and conference metadata improve the corresponding features. Feature aggregation uses games dated strictly before the configured cutoff, with Selection Sunday defaults for supported historical seasons. The output at `data/processed/features.parquet` records the cutoff and each team's last included game. See the [feature guide](features.md).

## Barttorvik rankings and public picks

- **Historical rankings.** Put a dated Parquet snapshot at `data/external/barttorvik_YEAR.parquet` to include it in training features. The builder uses the latest eligible `as_of` date strictly before the feature cutoff. Rankings need `team_id` or `team_name`, plus `adj_o` and `adj_d`. `adj_tempo` and `luck` are optional. Name matching reports unresolved identities. Use explicit team IDs for ambiguous names.
- **App rankings.** Pool Optimizer accepts dated rankings CSVs for the same season and cutoff. Live fetches are cached separately as `barttorvik_live_YEAR.parquet` for inspection. A fetch timestamp does not establish the date the source values represent.
- **Public picks.** Pool Optimizer accepts `team_id` or `team_name` and one or more columns `round_1` through `round_6`. Enter percentages from 0 to 100. Missing entries use estimates based on seeds, subject to the field's bracket paths and any supplied values. Check the app's source labels when using a partial CSV.

See the [README](../README.md) for setup and the offline demo.
