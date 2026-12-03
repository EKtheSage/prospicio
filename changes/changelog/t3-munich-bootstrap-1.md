### Reserving

- The Munich chain ladder bootstrapped after Liu and Verrall (2010):
  `MunichBootstrap` resamples each link's paid, incurred and ratio
  residuals together and gives the predictive distributions of the paid and
  incurred reserves (`reserves_paid`, `reserves_incurred`), their
  correlation, and completed paid and incurred triangles with each
  projected cell's simulated mean, standard deviation and percentiles;
  Python `MunichBootstrap(...).fit(triangle, "paid", "incurred")`, R
  `munich_bootstrap()` (#1275).

### Fixes

- Mack's sigma (`Development`, `Mack` and the methods built on them) is
  exactly 0 at an age whose link ratios are all equal and make up the
  factor alone (an origin moving from 0 to a positive value adds to the
  volume factor and keeps the formula), instead of the
  round-off of `y - f x` near 1e-15, and the Munich chain ladder's `rho` is
  exactly 0 at an age whose paid-to-incurred ratios are all equal; ratios
  that differ, by however little, are unchanged. Incurred proportional to
  paid on non-integer values now gives the Munich chain ladder its chain
  ladders instead of failing with a non-finite projection. Where ratios
  differ but a residual `y - f x` rounds to 0, it is taken with a single
  rounding, so their small sigma is no longer 0 (#1283).
