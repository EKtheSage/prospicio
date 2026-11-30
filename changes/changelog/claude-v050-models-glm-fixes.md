### Breaking changes

- Models: the scoring metrics refuse inputs they used to score silently.
  `metrics::deviance` and `Family::unit_deviance` treat a missing or
  infinite response, or one outside the family's range, as undefined
  (an inverse Gaussian response of -1 used to score 0, a negative Poisson
  response at a zero mean minus infinity), and refuse negative or
  non-finite weights; `ks_uniform`, `pit_histogram` and `pit_from_draws`
  refuse values outside [0, 1]; `confusion_matrix` refuses a NaN score or
  threshold; and the other metrics refuse NaN or infinite losses,
  predictions, draws, exposures, premiums and weights. `Glm::fit` and
  `Gam::fit` refuse a tolerance that is not finite and positive,
  `max_iterations` of 0 and a fixed dispersion that is not finite and
  positive.

### Models

- The GAM's effective degrees of freedom come from forward substitutions
  on columns of the inverse Cholesky factor instead of the full inverse of
  the penalized information, 2.5 to 4.8 times faster per smoothing trial,
  with the same edf to 1e-12 at fixed smoothing parameters.
