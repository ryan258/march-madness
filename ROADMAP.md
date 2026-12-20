# March Madness roadmap

The first milestone is a repeatable personal workflow for selecting and saving a bracket from dated inputs. The offline demo exercises the workflow with synthetic teams and results.

## Real-data acceptance

- Validate completed tournament results for a chosen pair of historical seasons. Check the official field, dates, sources, and round progression before using the results to train.
- Verify the ESPN date-window and SportsDataVerse boxscore adapters during a deliberate refresh. Use a validated local import when the provider response omits information needed for validation.
- Compare the walk-forward model with the seed-only baseline and record calibration, coverage, and bracket scores from the same snapshots.
- Rehearse a real-season field import and confirm the opening matchups, region paths, and opening-round treatment against the official bracket.
- Confirm the start, generate, save, reopen, and export workflow with Ryan's keyboard and assistive-technology setup.

## Improvements after acceptance

- Add a convenient field template or importer for the source Ryan actually uses.
- Backtest Leverage and Hybrid against dated public picks. Measure sensitivity to pool size, scoring, and missing ownership values.
- Evaluate the champion eligibility rule, luck adjustment, and tempo tiebreaker against historical inputs.
- Rehearse the pool simulator with the bar's scoring, entry count, and tiebreaker. Compare how the bracket rankings change under plausible opponent-pick patterns.
- Consider extra data or a second model once it can be compared on the same dated evaluation. Keep cloud hosting and distribution outside the local workflow unless a concrete use calls for them.
