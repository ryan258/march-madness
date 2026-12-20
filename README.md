# March Madness Bracket Predictor

A local tool for exploring NCAA men's tournament matchups, generating a bracket from a validated field, and saving picks. Pure EV maximizes expected bracket points for the supplied field and matchup probabilities. Leverage and Hybrid use public-pick estimates to weight less popular picks. Pool Optimizer can compare the three strategies for first place under your pool's scoring and tie rules.

## Start with the offline demo

From the repository root, use Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src demo
python -m src --config data/demo/config.yaml app
```

The demo makes up teams and results, trains a small model, and writes its own files under `data/demo/`. The app starts at `http://127.0.0.1:8501`. Choose **Bracket View**, then **Generate bracket**. A generated run can be downloaded as CSV and reopened from its saved local record.

## Use a real season

```bash
python -m src status
python -m src prepare
python -m src app
```

`prepare` uses local data by default. It needs complete dated tournament results and boxscores that end before each season's feature cutoff. An invalid legacy tournament cache is rejected. Supply verified CSV or Parquet results with `--results PATH`, choose training seasons with `--seasons YEAR YEAR`, or explicitly fetch from the configured sources with `--refresh`. The ESPN adapter can only fetch seasons with a configured date window. See the [operator guide](docs/happy-path.md) for the complete sequence and recovery steps.

For a new tournament, build features for that season and import a field CSV in the app. A field can be entered before games are played. It uses 64 main-draw slots in official bracket order. An unresolved opening matchup uses two same-seed rows in one slot. The app records any modeled opening-round winners and conditions its main-draw predictions on those selections. Use a field with the actual winners once known.

In **Pool Optimizer**, open **Compare for first place**, set the total entries including yours, and choose the round points and tie rule. **Compare strategies** estimates first-place finishes against simulated opponents. **Search for best first-place odds** tries different champions and checks the selected bracket against Pure EV on fresh simulations. [Pool strategies and simulation](docs/pool-optimizer.md#compare-for-first-place)

## What is where

- [Operator guide](docs/happy-path.md) covers setup, real data, field import, and reopening a bracket.
- [Architecture](docs/architecture.md) follows one run through data, features, model, and UI.
- [Data sources and file schemas](docs/data-sources.md) cover provider and local inputs.
- [Feature reference](docs/features.md), [model evaluation](docs/model.md), and [pool strategies](docs/pool-optimizer.md) explain how the numbers are produced.
- [Roadmap](ROADMAP.md) records remaining verification and future work.

To set up targeted tests, install `requirements-dev.txt`. For example, `python -m pytest -q tests/test_workflow_integrity.py` checks the offline model and bracket workflow. XGBoost is optional. Install `'xgboost>=2,<3'` separately before using `prepare --model xgboost`.
