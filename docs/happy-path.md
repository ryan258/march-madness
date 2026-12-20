# Local operator guide

## Open the demo

Set up a Python 3.12 environment once from the [README](../README.md). Then run:

```bash
python -m src demo
python -m src --config data/demo/config.yaml app
```

Open `http://127.0.0.1:8501`, choose the season, and generate a bracket. The demo creates a synthetic field, feature snapshot, complete tournament results, and a trained model. It is a way to check the local workflow and its outputs. Its metrics describe the synthetic example.

## Prepare real historical inputs

1. Run `python -m src status` to see local results, features, and models. Pick the completed seasons you want to train on. The training command rejects incomplete tournaments and missing feature coverage.
2. If you have trusted completed results, run `python -m src prepare --seasons 2024 2025 --results /path/to/results.csv`. Parquet is accepted too. A successful import keeps unrelated valid seasons and backs up an invalid results cache before replacement. Check the [result schema](data-sources.md).
3. With no local raw boxscores, explicitly request provider refresh. Use `python -m src prepare --seasons 2024 2025 --refresh`, optionally with `--results /path/to/results.csv` to use your own tournament results. A refresh can take several minutes. It validates the whole field and will report seasons it cannot recover.
4. To use a trusted precomputed snapshot, supply `--features /path/to/features.parquet` with the results. Supply one midnight UTC cutoff per season, each team's last observed boxscore date, and the team IDs from the results. The import updates only the seasons in the training request. The builder is the usual way to create this file.
5. Run `python -m src app`. **Model Performance** shows the training seasons, dated inputs, and the model's held-out metrics where available.

The default configuration has known historical ESPN date windows through 2025. For later historical seasons or a provider format that the parser cannot verify, use validated local results. For a prospective season, add its ending year to `seasons`, set its feature cutoff if needed, and run `python -m src features` against local boxscores or use `features --refresh` to request them. Train the model on completed earlier seasons using `prepare --seasons ...`.

## Import a field and save a bracket

1. In **Bracket View** or **Pool Optimizer**, choose the season and open **Import or replace the field CSV**. Use `season,slot,region,team_id,team_name,seed`. Assign adjacent slots to each opening matchup, one block of 16 slots per region, and place the two regions that meet in each national semifinal next to each other. See the [field schema](data-sources.md).
2. Generate **Pure EV** from Bracket View, or use **Pool Optimizer** for **Leverage** or **Hybrid**. A public-picks CSV is optional. The app labels estimated values and play-in assumptions.
3. Download the CSV when needed. The app saves generated runs under `data/runs/` and can reopen them after a restart. Copy the run JSON and the field CSV to your backup location to keep the exact picks and field. Model and feature files can be backed up alongside them to preserve the inputs.

To stop Streamlit, press Control-C in its terminal. To reopen the same local workspace, run the same app command again. `python -m src --config /path/to/config.yaml app` opens a separate workspace. Paths inside that configuration resolve relative to the configuration file.
