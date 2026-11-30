### Distributions and probability

- `Severity::layer_third_moment` keeps its accuracy on a finite layer far
  wider than the severity's scale (a gamma with scale 2 under a limit of
  1e8 gave 0 instead of 48), and the macro-built layer second moment no
  longer cancels on narrow layers far from zero. `Truncated` layer means,
  second moments and variances are computed from the loss clamped to the
  window, centred at its median where the inner moments would cancel, so a
  layer variance is never negative. `Mixture::variance` and
  `Mixture::layer_variance` use the law of total variance and are infinite
  when a component's mean is. A NaN limit, attachment or retention now
  gives NaN from every layer method, instead of being clamped to 0 (#1211).
