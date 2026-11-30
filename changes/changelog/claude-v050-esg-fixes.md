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
- `prospicio_math::linalg::semidefinite_cholesky`, the Cholesky factor of
  a positive semidefinite matrix that gives a zero column for a pivot that
  rounding takes to zero (moved from the ESG) (#1209).
- Python: `Svensson.fit` releases the GIL while it fits (#1209).
