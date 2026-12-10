### Distributions and probability

- The Kumaraswamy distribution, a second family on a bounded interval
  beside the beta: `Kumaraswamy::new(a, b, scale)` on `[0, scale]`, with
  `P(X <= x) = 1 - (1 - (x / scale)^a)^b` and a closed quantile, so it
  samples by inverse transform. It has the limited expected values, layers
  and moments of the other severities in closed form
  (`E[X^k] = scale^k b B(1 + k/a, b)`), a skewness and an excess kurtosis,
  and a log density, `Kumaraswamy::ln_pdf`; `a = 1` is the beta with shapes
  1 and `b`, and `b = 1` the power distribution. It is a variant of `Dist`
  and the family `kumaraswamy` of the saved distribution document, at
  format version 1: a new family is a new `family` string, so a build from
  before it refuses the document with "unknown family". Python
  `distributions.Kumaraswamy(a, b, scale=1.0)`, R
  `kumaraswamy_distribution(a, b, scale = 1)`. The maximum likelihood fits
  and `fit_targets` do not fit it yet (#1337).
- `prospicio_math::special::beta_fraction(a, b, x, y)`, the continued
  fraction of the incomplete beta function without its front factor
  (DiDonato and Morris 1992), for a product in which the beta function
  cancels: built from `x` and `y = 1 - x`, it keeps its digits at a shape
  of `1e13` away from the end of its domain. Just below that end it
  takes about `5.5 a^(1/3)` terms at equal shapes `a` and is NaN past its
  10,000, from shapes of about `7e9` each (#1337).
- `Dist::skewness()` and `Dist::excess_kurtosis()` are NaN, for every
  family that takes them from its moments, where the power of the
  variance they divide by is below the smallest normal number (a
  standard deviation below about `1e-103` and `1e-77`): a subnormal
  divisor gave an excess kurtosis of -1.286 for the uniform on
  `[0, 1e-80]`, where it is -1.2 (#1337).
