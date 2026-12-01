### Aggregate and reinsurance

- Python and R bindings for reinsurer default over a long payout (#1231).
  Python: `prospicio.reinsurance.Payout(shares)` with
  `Payout.with_layer(layer, shares)` for one layer's own pattern, the
  getters `shares`, `layers` and `periods`, and pickling; and
  `Panel.apply_payout(result, payout, seed=0)` and
  `Panel.by_reinsurer_payout(result, payout, seed=0)`. R:
  `reinsurer_payout(shares)`, `payout_layer(payout, layer, shares)` (one
  layer, or several with a list of patterns),
  `apply_panel_payout(panel, result, payout, seed = 0)` and
  `panel_by_reinsurer_payout(panel, result, payout, seed = 0)`. R refuses
  a factor, character or logical pattern and `NA` or `NaN` shares, and
  takes an integer pattern such as `1L` as a double.
