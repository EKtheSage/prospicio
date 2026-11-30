### Breaking changes

- Models: the scoring metrics refuse inputs they used to score silently.
  `metrics::deviance` and `Family::unit_deviance` treat a missing or
  infinite response, or one outside the family's range, as undefined
  (an inverse Gaussian response of -1 used to score 0, a negative Poisson
  response at a zero mean minus infinity), and refuse negative or
  non-finite weights; `ks_uniform`, `pit_histogram` and `pit_from_draws`
  refuse values outside [0, 1]; `roc` and `confusion_matrix` refuse a NaN
  or infinite score (so `roc`'s first threshold, +inf, given to
  `confusion_matrix`, predicts nothing positive, as its point on the curve
  does) and `confusion_matrix` a NaN threshold, while an infinite
  threshold is kept; and the other metrics refuse NaN or infinite losses,
  predictions, draws, exposures, premiums and weights. `Glm::fit` and
  `Gam::fit` refuse a tolerance that is not finite and positive,
  `max_iterations` of 0 and a fixed dispersion that is not finite and
  positive, and so do `NegativeBinomialGlm`, `DoubleGlm`, `Glmm` and
  `ElasticNet` for their tolerance and `max_iterations` (the elastic net
  used to accept an infinite tolerance) (#1212).

### Fixes

- Models: a row of weight 0 adds nothing to `metrics::deviance` and
  `mean_deviance`, even where its deviance is infinite; such a row used to
  turn the total into NaN (0 times infinity). An undefined deviance still
  fails at weight 0. The CANN and tabular networks' early-stopping scores
  leave rows of weight 0 out, as their fits do (#1212).

### Models

- The GAM's effective degrees of freedom are a direct trace from forward
  substitutions on the inverse Cholesky factor instead of the full inverse
  of the penalized information: 2.5 to 2.8 times faster per smoothing
  trial, the same to 1e-12 at moderate fixed smoothing parameters, and
  more accurate at large ones, where the former `p - tr(A^-1 S)` was off
  by up to 4e-6 relative (#1212).
