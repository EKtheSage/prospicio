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
  gives NaN from every layer method, instead of being clamped to 0. A
  layer narrower than a thousandth of its attachment keeps its moments
  in every family, Grid and SizeOfLoss by exact sums (the layer 1 xs 2^54 of an exponential with mean 2^54
  gave 0 instead of e^-1), and the default unlimited third moment of a
  power-law tail is infinite for a tail index at most 3 and carried past
  the underflow of the survival function above it, instead of stopping
  at a finite subtotal (#1211).
