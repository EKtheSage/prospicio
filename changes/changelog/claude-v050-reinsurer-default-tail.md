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
  panel format version 2, and a tower's document carrying one at version
  12; documents with the Gaussian factor are unchanged.
- The P&L ledger (`Book::panel`) refuses a panel with a t or Clayton
  factor, since its bad debt averages the Gaussian factor.
- Python and R bindings for `DefaultFactor` to follow.
