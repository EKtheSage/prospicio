### Aggregate and reinsurance

- `Panel::factor` with a `DefaultFactor` gives reinsurer default tail
  dependence with the worst years: `DefaultFactor::student_t(df)`, a
  Student t copula between the year's rank and each reinsurer with a
  correlation (`rho = 0` stays independent default), or
  `DefaultFactor::clayton(theta)`, a Clayton copula across the whole panel
  (the correlations are not used). Each keeps every reinsurer's
  probability of default, in every method that applies the panel (`apply`,
  `apply_term`, `apply_payout` and their `by_reinsurer` forms, with or
  without a `Setoff`). `DefaultFactor::Gaussian`, the default, draws as
  before, bit for bit; `Panel::factor_model` reads the factor back.
- A panel with a t or Clayton factor is written with a `"factor"` key at
  panel format version 3, and a tower's document carrying one at version
  13, with or without a set-off; documents with the Gaussian factor are
  unchanged.
- `DefaultFactor::student_t` takes at least 0.25 degrees of freedom:
  below that the t quantiles leave `f64`'s range and reinsurers stop
  keeping their probabilities of default.
- The P&L ledger (`Book::panel`) refuses a panel with a t or Clayton
  factor, since its bad debt averages the Gaussian factor.
- Python, R and JavaScript bindings for `DefaultFactor` are tracked in
  #1243.
