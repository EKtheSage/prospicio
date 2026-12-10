### Distributions and probability

- Hosking's four-parameter kappa distribution (Hosking 1994):
  `Kappa::new(xi, alpha, k, h)`, with
  `P(X <= x) = (1 - h (1 - k z)^(1/k))^(1/h)` at `z = (x - xi) / alpha` and
  a closed quantile, so it samples by inverse transform. It holds the
  generalised Pareto (`h = 1`), the generalised extreme value (`h = 0`) and
  the generalised logistic (`h = -1`) distributions with the same `xi`,
  `alpha` and `k`, and Mielke's kappa distribution (`h < 0`, `k < 0`, a
  lower end at zero); `k` is minus the shape of `Gpd`. It has the ends of
  its support (`lower_bound()`, `upper_bound()`), a quantile from the
  probability above (`quantile_upper`), a log density (`ln_pdf`), a mean
  and a standard deviation that keep their digits as `k` tends to zero,
  and a skewness and an excess kurtosis; a moment that does not exist is
  infinite (the mean with the sign of the heavy tail) or NaN. These
  functions are tested for shapes that are zero or between `1e-300` and 50
  in size, a scale from `1e-300` to `1e300` and a location up to `1e300`
  in size, and every function returns NaN outside that range. It is a variant of `Dist`
  and the family `kappa` of the saved distribution document, at format
  version 1. Where its lower end is finite and neither shape is above 1 it
  is a severity, with limited expected values and layers by quadrature of
  its distribution function below the median and of its survival function
  above it, under the rule for a severity that can be
  negative when that end is below zero; these return NaN where an
  argument divided by the scale leaves the floats' range, for a limit
  at which a heavy tail (`j k < -0.9` for the moment of order `j`) has
  underflowed, and for the expected excess, the tail value at risk and a
  layer without a limit where the moment only just exists
  (`j k < -0.952`) or the retention lies so far up the tail that the
  survival function is below `1e-260` there (zero where the value is
  below the smallest float); where its support has no lower
  end (`h <= 0` with `k >= 0`) or a shape is above 1 it is a distribution
  and not a severity, and is refused by name where a severity is asked
  for. Python `distributions.Kappa(xi, alpha, k, h)`, R
  `kappa_distribution(xi, alpha, k, h)`. The maximum likelihood fits and
  `fit_targets` do not fit it, and there is no L-moment fit yet (#1338).
- Fixed: the expected excess (`stop_loss`) of a bounded generalised
  Pareto (`Gpd` with `xi < 0`), and its layers from an attachment above
  the location that reach the end of the support, were NaN from many
  retentions inside the support (`Gpd::new(-0.7, 1.0)` at `0.0035714285714285718`, for one),
  where the width left to the end of the support rounded one unit short
  of the end of the excess's own support (#1360).
