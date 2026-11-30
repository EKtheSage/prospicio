### Breaking changes

- ESG (Rust, Python, R): `Svensson::spot`, `forward` and `discount` return
  NaN at a negative or NaN maturity instead of clamping it to 0, which gave
  the short rate for NaN and a discount factor above 1 for a negative
  maturity (#1209).

### Aggregate and reinsurance

- Hull-White bond prices, its shift and the simulated paths stay accurate
  as the mean reversion goes to 0: the integrated factor's variance tends
  to Ho-Lee's `sigma^2 t^3 / 3` instead of cancelling (a five-year bond in
  five years at `a = 1e-8` was priced at its forward ratio, the convexity
  lost), and the step covariances of correlated factors and their
  integrals no longer cancel at small speeds or short steps; seeded
  Vasicek, Hull-White, CIR and inflation paths change in their last digits
  (#1209).
- The integrated factor's variance (Hull-White bonds and paths) and
  inflation's `log_index_variance` no longer overflow at long horizons
  (`a = 1`, `t = 1e160` gave NaN, though the variance is about `1e160`),
  and inflation's log index variance tends to `sigma^2 t^3 / 3` as `kappa`
  goes to 0 instead of cancelling (#1209).
- ESG (Rust, Python, R): `Svensson::forward` gives `beta0` at an infinite
  maturity, or where `m / tau` overflows, instead of NaN, and
  `Svensson::discount` its limit there (0, infinity, or
  `exp(-(beta1 + beta2) tau1 - beta3 tau2)` when `beta0` is 0) instead of
  NaN; finite discount factors move in their last digits (#1209).
- `prospicio_math::linalg::semidefinite_cholesky`, the Cholesky factor of
  a positive semidefinite matrix that gives a zero column for a pivot that
  rounding takes to zero (moved from the ESG); its input must be
  semidefinite, a negative pivot being taken for rounding noise (#1209).
- Python: `Svensson.fit` releases the GIL while it fits (#1209).
