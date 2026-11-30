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
  positive (#1212).

### Models

- The GAM's effective degrees of freedom are a direct trace from forward
  substitutions on the inverse Cholesky factor instead of the full inverse
  of the penalized information: 2.5 to 2.8 times faster per smoothing
  trial, the same to 1e-12 at moderate fixed smoothing parameters, and
  more accurate at large ones, where the former `p - tr(A^-1 S)` was off
  by up to 4e-6 relative (#1212).
