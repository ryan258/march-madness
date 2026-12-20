# Tech stack

## Runtime

- Python 3.12 is the verified setup. Install the core stack from `requirements.txt` and pytest from `requirements-dev.txt`.
- Streamlit serves the local UI. Use `python -m src app` to bind to localhost. The launcher passes the selected configuration path into the Streamlit process.
- `config.yaml` specifies paths, seasons, feature cutoffs, scoring, and pool defaults. Relative artifact paths resolve against the selected config file's directory.

## Dependencies

| Component | Role |
|---|---|
| pandas and NumPy | Table normalization, feature calculations, and model inputs |
| PyArrow | Parquet reads and writes |
| scikit-learn and joblib | Logistic training, walk-forward evaluation, and local model files |
| Streamlit | Field and CSV inputs, tables, charts, downloads, and saved brackets |
| PyYAML | Configuration loading |
| requests and urllib3 | Bounded HTTP calls to ESPN and Barttorvik, and downloads from sportsdataverse releases |
| sportsdataverse | Historical basketball boxscore loader |
| Matplotlib | Calibration image generation |
| XGBoost | Optional model selected with `prepare --model xgboost`. Install separately. |

## Persistence

Parquet holds raw boxscores, dated features, validated historical results, and rankings. CSV stores local bracket fields and exports. JSON stores bracket runs and model manifests. Trained models are trusted local joblib files. The CLI can generate a separate demo workspace with synthetic artifacts. See [data sources](../data-sources.md) and [state](state.md).
