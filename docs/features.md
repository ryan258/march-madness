# Feature reference

The feature builder creates one dated row per team and season. Its cutoff is exclusive and uses midnight UTC so feeds with date-only boxscores stay safe. A game on or after that date contributes no boxscore statistics. The builder records the cutoff, last observed game date, and the source of the boxscores. Optional advanced metrics need a known snapshot date that precedes the cutoff.

| Feature | How it is computed |
| --- | --- |
| **Offensive efficiency** | Mean points per 100 estimated possessions across the team's games. |
| **Defensive efficiency** | Mean points allowed per 100 estimated possessions. Lower is better. |
| **Efficiency ratio** | Offensive efficiency divided by defensive efficiency. |
| **Momentum** | Exponentially weighted average point differential from the last ten games. With a decay of 0.85 the newest game receives about 4.32 times the weight of the tenth most recent. |
| **Strength of schedule** | Mean game point differential weighted by opponent win percentage. This is an opponent-weighted performance measure. |
| **Upset propensity** | Effective field-goal percentage times one minus turnover rate for teams outside the configured power conferences. When the source lacks usable conference data the feature can be unavailable. |
| **Adjusted offense, defense, tempo, and luck** | Optional Barttorvik or equivalent dated snapshot values. |
| **Champion eligibility** | Top 20 in both adjusted offense and adjusted defense within the available dated rankings. Unknown when evidence is missing. |

Estimated possessions use field goals attempted, offensive rebounds, turnovers, and free throws attempted with the formula `FGA - OREB + TO + 0.475 × FTA`. The provider adapter handles supported snake_case, camelCase, and short aliases before aggregation. It excludes invalid game rows.

For fitting and prediction, the model receives each statistical value as a matchup difference. Seed is the eleventh input. A negative seed difference favors team one in the usual seed interpretation. Lower defensive values also favor team one when all else is equal. Coefficients and predictive contribution depend on the training data. The same feature order and missing-value behavior apply when training and predicting.

To add or change a feature, update its source normalization, the feature builder, and the shared difference definitions in `src/model/dataset.py`. Rebuild features and retrain after a change in meaning or ordering.
