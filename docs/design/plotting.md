# Plots from public results

Guide prototypes for [#1306](https://github.com/EKtheSage/prospicio/issues/1306), 2026-12-14.

Keep the helpers in [Python](../../examples/reserving_plots.py) and
[R](../../examples/reserving_plots.R) examples. The [Python guide](../guides/plotting-results.md)
and [R guide](../guides/plotting-results.qmd) run the same calculations.
Each language prepares a table before it draws a chart. The reader can
save that table, pass an existing Matplotlib axis or add layers to a
ggplot. A separate package or a plotting API in the bindings would require
us to maintain two renderers. The remaining questions concern the inputs
and the actuarial choices.

## What the comparison established

- **Triangle.** Both bindings supply the valuation date, ordered origins
  and ages, and the completed triangle's cell status. The helpers select
  one cumulative measure in one segment with annual origins. A projection
  carries an asterisk as well as a different fill. A missing cell stays
  blank. The fitted tail gets a separate label. R stores its matrices
  column first, so the example transposes them before it lists cells
  by origin, then by age.
- **Loss ratio.** Both bindings expose ultimates by origin and a latest
  diagonal. The examples check the years and take earned premium once per
  year. They reject a missing numerator or a nonpositive or missing
  denominator. The analyst supplies the method names and basis and must
  use fits from the same book and valuation. The fits alone cannot establish
  that the measures share a reinsurance basis.
- **Worked comparison.** Both versions give 55 observations at 2007-12-31
  and 45 projected cells for Friedland's U.S. Industry Auto. For 2007 they
  give 51.3% reported, 66.3% development and 66.0% Bornhuetter-Ferguson.
  Both ultimate methods give 69.3% for the portfolio at one decimal place.
  A comparison without the plotting libraries matched both 100-row
  triangle tables and all 33 rows of unrounded ratios and their inputs.

## Which other displays can use the results?

| Display | What the guides draw | What the analyst must retain |
|---|---|---|
| Premium trend | Observations, an exponential fit in years and a separate projection at the selected annual rate | Units, experience dates, fit window, selected rate, starting amount and projection dates. A slope alone cannot supply them. |
| Frequency by rating group | Held-out observed and predicted counts per policy-year, exposure and the signed frequency residual against the predicted rate | The test split, grouping variable and exposure. With a log exposure offset the model predicts a count. Divide group totals by exposure once. |
| Bayesian checks | Separate chain traces for the parameter with the lowest bulk ESS, its R-hat and both ESS values, fit-wide divergences and warning count. A second chart uses predictive draws of paid losses at 84 months. | Meyers returns draws in chain order. Python exposes the chain count. R keeps the chain and draw counts from the call and checks their product. Without known chain boundaries, use the summary alone. |

Keep these three displays as worked examples. A common interface would
need explicit conventions for the period of a trend, the unit of a
prediction and chain identifiers. None of these decisions requires a
change to a Rust result.
