# Bracket strategies

## Pure EV

Pure EV maximizes expected points for a resolved tournament field. The bracket engine considers every possible opponent at each slot and computes each team's probability of winning that round. It then selects a compatible set of picks with the highest sum of those probabilities times the configured points.

A pick displays two probabilities. **Matchup win probability** is conditional on the two named teams meeting. **Advance probability** is the chance the picked team wins the slot across all possible opponents. **Expected points** uses advance probability. The result assumes the supplied match probabilities and the fixed field. If opening-round games were projected, the main bracket is conditional on those projections.

## Leverage and Hybrid

Leverage uses a round-weighted public-ownership heuristic. The same bracket topology applies. For each potential winner, the strategy compares its round win probability to its estimated public ownership. It also divides expected points by expected sharers with a minimum denominator of one. The early rounds mostly use expected points, and later rounds give more weight to the ownership-adjusted score. Hybrid uses half of Leverage's round weight. Use the pool comparison to estimate results against complete opposing brackets.

A 12-over-5 pick can be selected by the configured rule when the model probability, favorite threshold, and ownership ratio qualify. The reported expected points stay tied to probability. Champion filtering searches for a compatible title pick among explicitly eligible teams. If none is available under the active rules, the result states that the filter could not be applied. Eligibility is the top-20 intersection of adjusted offense and defense in the usable ranking snapshot. The luck adjustment reduces positive luck above the configured threshold and renormalizes the matchup.

## Supply public ownership

Upload a CSV with `team_id` or `team_name` and one or more columns named `round_1` through `round_6`. Each nonblank value is a percentage from 0 to 100. For a resolved bracket, public ownership must total about 100% at each slot and later shares cannot exceed earlier shares. Missing values use relative seed weights and are marked as estimates. Prefer stable IDs when names may be ambiguous.

```csv
team_id,team_name,round_1,round_2
001,Example University,78,40
002,Example State,22,10
```

## Compare for first place

In **Pool Optimizer**, use **Compare for first place** to set the total entries including yours, the points for all six main-draw rounds, and the tie rule. Select **Compare strategies** to evaluate Pure EV, Leverage, and Hybrid under those settings. You can also include a saved bracket from the same field, such as the seed-only baseline for the 2026 replay. The saved bracket keeps its winners and original matchup probabilities while the simulation applies the current scoring. Each bracket is evaluated as your one entry against the same simulated outcomes and opposing brackets. The simulation uses uploaded ownership where supplied and seed estimates for the remaining picks.

**Split first-place credit** shares first place across all entries tied for the highest score. **Closest championship total** breaks a top-score tie using the smallest absolute difference between the guessed and simulated championship totals. Entries still tied after that comparison share first-place credit. Enter your own total guess or use the estimate shown for each bracket. That estimate scales a 144-point reference by the finalists' average tempo relative to 67.5, using the reference tempo when a team has no tempo input.

The report shows the estimated chance of finishing alone in first, the chance of sharing first after applying the tie rule, the average share of first-place credit, and mean points. A two-way first-place tie contributes half a first-place credit. The comparison saves locally. Use **Open a saved simulation report** to return to it, **Download comparison report** to export its inputs and estimates, or **Download this bracket CSV** to export a selected strategy's picks.

**Simulation assumptions** defaults to 3,000 simulated tournaments. Under the closest-total rule, the simulated championship total and opposing guesses are independent rounded normal draws around 144. Their default standard deviations are 15 and 10 points, respectively. You can change those assumptions for a comparison.

Use the results as a scenario estimate for the supplied field, matchup model, ownership data, and tie assumptions. If opening-round slots were unresolved, the report is conditional on the displayed projected winners. Actual opponents can pick differently from the simulated entries, especially when the ownership inputs are based on seed estimates.

## Search for first place

Select **Search for best first-place odds** in the same form to try different champions. The search builds legal brackets for each main-draw team as champion using the Pure EV, Leverage, and Hybrid scores. Champion-specific candidates allow the entire field and choose first-round picks by their scores. The ordinary strategy candidates still apply their configured eligibility and upset rules. The search evaluates unique candidates with the current pool rules and selects the highest estimated first-place share on the search draws.

After the initial ranking, the search also tries one-pick changes within the four strongest champion paths. Each change keeps the champion and later winners consistent. These variants use the same search draws as the initial candidates.

The report lists the strongest search candidate for several different champions. It also tests the selected bracket and ordinary Pure EV on a fresh shared set of simulations. Use that second table for the comparison against Pure EV. The search and independent check each use the configured simulation count. The result is the best candidate found on the search draws within this set of generated brackets.
