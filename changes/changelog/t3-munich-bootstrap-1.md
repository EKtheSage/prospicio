### Reserving

- The Munich chain ladder bootstrapped after Liu and Verrall (2010):
  `MunichBootstrap` resamples each link's paid, incurred and ratio
  residuals together and gives the predictive distributions of the paid and
  incurred reserves (`reserves_paid`, `reserves_incurred`), their
  correlation, and completed paid and incurred triangles with each
  projected cell's simulated mean, standard deviation and percentiles;
  Python `MunichBootstrap(...).fit(triangle, "paid", "incurred")`, R
  `munich_bootstrap()`. The deterministic `MunichFit` is unchanged (#1275).
