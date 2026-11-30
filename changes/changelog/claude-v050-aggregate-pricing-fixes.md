### Aggregate and reinsurance

- `ProjectionPaths::breach` fails on a required capital that is not
  finite (a NaN or infinite `Fixed` amount, `ByYear` value, `PremiumRatio`
  or `ReserveRatio`), which used to report a breach probability of 0 for
  NaN; `Projection::new` and `Projection::run` check their dimension
  products for overflow instead of wrapping (#1208).
- `Projection::run` and `run_without_economy` fail when a simulated value
  is not finite, as when the cycle's rate adequacy `exp(x_t)` overflows
  (a NaN premium on a zero base premium used to count every path as
  solvent), and `ProjectionPaths::breach` fails when a `PremiumRatio` or
  `ReserveRatio` times a year's premium or reserves overflows, or the
  mean shortfall does, instead of reporting an infinite shortfall (#1208).

### Breaking changes

- `prospicio_pricing::earned::Date::plus_days` returns `Result<Date>` and
  fails when the date would fall outside 0001-01-01 to 9999-12-31, the
  years `Date::new` accepts; it used to wrap through `i32` and make dates
  whose `year_fraction` panicked (#1208).
