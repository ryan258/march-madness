# March Madness Bracket Predictor: Roadmap

This roadmap outlines the strategic vision and upcoming features for the March Madness Bracket Predictor. Having achieved the core milestones of automated data ingestion, ML model training, and a functional Streamlit UI, the focus now shifts toward advanced modeling, game-theory optimizations, and scaling the application for broader use.

## Phase 1: Advanced Modeling & Data Sources (Next 1-2 Months)

The model currently relies on 10 statistical features and static historical results, heavily utilizing Barttorvik for advanced metrics (AdjO, AdjD, Tempo, Luck). The goal here is to integrate dynamic, real-time context and additional premium data sources that influence tournament outcomes.

- [ ] **KenPom Analytics Integration**: While Barttorvik is used as a free proxy, KenPom remains the gold standard. Implement authenticated scraping or API ingestion of KenPom data to pull in his proprietary metrics, specifically integrating his adjusted efficiency margins, luck/experience factors, and injury adjustments.
- [ ] **Market Integration (Vegas Lines)**: Incorporate real-time betting point spreads and moneylines to adjust win probabilities dynamically, especially for early rounds where markets are highly efficient.
- [ ] **Ensemble Modeling**: Expand beyond Logistic Regression and XGBoost to include an ensemble approach, potentially incorporating a neural network for complex non-linear feature interactions.
- [ ] **Injury & Roster Context**: Integrate data sources that track late-season injuries to key players, applying probability penalties to teams missing rotational players.
- [ ] **Coach & Experience Metrics**: Engineer features around tournament coaching experience, roster age (upperclassmen vs. freshmen), and historical success in high-pressure games.

## Phase 2: Game-Theory & Optimizer Enhancements (2-4 Months)

The `LeverageBracketBuilder` is functional, but pool strategy can be further optimized using advanced statistical simulations.

- [ ] **Player Prop & Micro-Event Simulation**: Integrate player-level projections (points, rebounds, usage rate) to simulate game flow, rather than relying solely on team-level aggregates. This allows the model to better predict how specific matchups (e.g., a dominant center vs. a small-ball lineup) dictate outcomes.
- [ ] **Monte Carlo Pool Simulation**: Instead of static leverage formulas, simulate 10,000 independent brackets representing a typical pool to empirically identify the optimal contrarian bracket that maximizes win probability for a given pool size.
- [ ] **Historical Strategy Backtesting**: Build an evaluation harness to backtest different leverage strategies (e.g., heavily fading the public vs. strategic chalk) against past tournament years and public pick data.
- [ ] **Dynamic "Luck Fade" Adaptation**: Right now the luck fade is a static threshold; update it to scale dynamically based on the strength of schedule of the "lucky" team.

## Phase 3: Platform & UI Scaling (4-6 Months)

The Streamlit app is great for local exploration, but it requires terminal access. The goal is to make the system cloud-ready and easily distributable.

- [ ] **Cloud Deployment Strategy**: Containerize the application (Docker) and deploy the Streamlit frontend to Streamlit Community Cloud or a scalable AWS/GCP instance.
- [ ] **Interactive "What-If" Scenario Engine**: Add a UI component that lets users manually override specific game outcomes or team stats to see how the downstream bracket paths and EV calculations instantly adapt.
- [ ] **One-Click Exports**: Implement browser extensions or robust CSV formatting that allows one-click import of the generated bracket into major pool sites (ESPN, Yahoo, CBS).
- [ ] **Interactive Bracket Sharing**: Add the ability to generate a unique shareable link for a generated bracket and its accompanying analysis/rationale.
- [ ] **Automated Data Pipeline**: Set up a CRON job or GitHub Actions workflow to run the data ingestion and model retraining pipeline daily during the lead-up to Selection Sunday.

## Phase 4: Long-Term Vision (Beyond 6 Months)

- [ ] **Live In-Tournament Updating**: Connect the predictor to live game data to provide real-time updates on pool standings, alive win probabilities, and hedging opportunities.
- [ ] **DraftKings/FanDuel DFS Integration**: Expand the model to output optimal Daily Fantasy Sports (DFS) lineups for tournament slates, using the player-level projections implemented in Phase 2.
- [ ] **Women's Tournament Support**: Generalize the data loaders and feature builders to support the NCAAW tournament, utilizing the same core architecture.
- [ ] **Custom Scoring Systems**: Currently designed for standard 1-2-4-8-16-32 scoring. Add support for upset-weighted scoring systems (e.g., points = seed number).

---

_Note: This roadmap is subject to change based on API stability, feature performance testing, and time constraints leading up to Selection Sunday._
