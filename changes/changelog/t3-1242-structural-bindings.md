### Aggregate and reinsurance

- Python, R and JavaScript bindings for the structural reinsurer panel
  (#1242, #1258). Python: `prospicio.reinsurance.StructuralReinsurer(name,
  market_share, capital, recovery, collateral=0.0, pro_rata_estate=False)`
  and `StructuralPanel(reinsurers)` with `with_line`, `reinsurers`,
  `apply(result, industry_loss)`, `by_reinsurer`,
  `apply_term(result, n_years, industry_loss)` and `by_reinsurer_term`.
  Their numbers are ints, floats or NumPy integer and float scalars, and an
  industry loss an ordered sequence of them (a list, tuple, range, deque,
  `UserList` or `array.array`) or an unmasked 1-D NumPy array; a `bool`, a
  complex number, a `timedelta64`, a 0-d array, text, bytes, a dict, a set,
  an iterator and a masked array raise `TypeError` rather than being read
  as numbers.
  R: `structural_reinsurer()`, `structural_panel()`,
  `structural_panel_line()`, `apply_structural_panel()`,
  `structural_panel_by_reinsurer()`, `apply_structural_panel_term()` and
  `structural_panel_by_reinsurer_term()`, which refuse a factor, text, a
  logical value, a matrix or array, `NA`, `NaN` and a vector where one value
  is due rather than coerce them. JavaScript: `new StructuralPanel(reinsurers)`
  from plain objects, with `withLine`, `reinsurers`, `apply`, `byReinsurer`,
  `applyTerm` and `byReinsurerTerm`, and `EventSet.withLabels(labels)` to
  label simulated losses (for example by peril) from JavaScript.
