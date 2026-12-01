### Aggregate and reinsurance

- Python, R and JavaScript bindings for the structural reinsurer panel
  (#1242, #1258). Python: `prospicio.reinsurance.StructuralReinsurer(name,
  market_share, capital, recovery, collateral=0.0, pro_rata_estate=False)`
  and `StructuralPanel(reinsurers)` with `with_line`, `reinsurers`,
  `apply(result, industry_loss)`, `by_reinsurer`,
  `apply_term(result, n_years, industry_loss)` and `by_reinsurer_term`.
  R: `structural_reinsurer()`, `structural_panel()`,
  `structural_panel_line()`, `apply_structural_panel()`,
  `structural_panel_by_reinsurer()`, `apply_structural_panel_term()` and
  `structural_panel_by_reinsurer_term()`, which refuse a factor, text, a
  logical value, a matrix or array, `NA`, `NaN` and a vector where one value
  is due rather than coerce them. JavaScript: `new StructuralPanel(reinsurers)`
  from plain objects, with `withLine`, `reinsurers`, `apply`, `byReinsurer`,
  `applyTerm` and `byReinsurerTerm`.
