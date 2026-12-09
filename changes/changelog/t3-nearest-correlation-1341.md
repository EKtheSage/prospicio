### Distributions and probability

- The nearest correlation matrix, for a matrix that is not positive
  definite: `nearest_correlation` and `nearest_correlation_with` in the new
  `prospicio_prob::correlation`, by Higham's alternating projections with
  Dykstra's correction and a floor on the eigenvalues (`1e-8` by default),
  so that `GaussianCopula::new` and `StudentTCopula::new` accept the
  result. It reports the Frobenius distance and the largest change of an
  entry from the matrix given, the smallest eigenvalue before and after,
  the sweeps run and whether they converged; a matrix that is valid already
  comes back unchanged. The copula constructors still refuse an invalid
  matrix: a repair is a step the caller takes. Python
  `risk.nearest_correlation` and R `nearest_correlation()` (#1341).
