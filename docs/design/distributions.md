# Design note: distribution representations

Status: **Decided; implemented** (parametric, sampled, `Severity`, `Grid`, `Counting`, `Dist` and the bindings on it, `Custom`, frozen SciPy laws, saving and loading) · Depends on: nothing

## Goal

One trait family for every univariate loss distribution, with three concrete
representations (parametric, discretized, sampled), each exact under
different operations. An operation that is not exact for a representation
is not offered on it; the caller must convert explicitly, and every
conversion reports the error it introduces.

## What exists

- `prospicio_prob::Distribution`: `mean`, `variance`, `std_dev`, `cdf`,
  `quantile -> Result<f64>`, `sample_one(&mut StreamRng)` defaulting to
  inverse transform, and `sample(&mut StreamRng, n)`, `n` of those draws
  (#972: a family that overrides the draw, as `Gamma` and `InverseGamma`
  do, overrides `sample_one`, and `k` calls of it give `sample(k)`'s
  numbers bit for bit).
- `prospicio_prob::Lognormal`, parameterized as SciPy / R (`meanlog`, `sdlog`),
  plus `from_mean_cv`. Parity with SciPy is checked by
  `validation/tests/distributions.rs` against
  `validation/reference/distributions_scipy.csv`.
- `prospicio_prob::Gamma` (`shape`, `scale`; `from_mean_cv`,
  `from_mean_dispersion` for the GLM family) on
  `prospicio_math::special::gamma_inc`, and `prospicio_prob::Tweedie` (mean,
  dispersion, power in `(1, 2)`; `from_poisson_gamma`), the compound
  Poisson–gamma: a point mass `e^(-λ)` at 0, every quantity a
  Poisson-weighted sum over the number of claims of the gamma's, each tail
  summed directly, and the density by Dunn and Smyth's series in log space.
  Parity: SciPy and mpmath for the gamma, and
  `validation/reference/tweedie_mpmath.csv` (40-digit series,
  `validation/scripts/mpmath_tweedie.py`) for the Tweedie, from about 2 to
  about 500 expected claims. An FFT of Poisson × gamma on a fine grid
  agrees with the series (`prospicio-aggregate`).
- `prospicio_prob::Weibull` (shape, scale; SciPy's `weibull_min`), with layer
  moments through the incomplete gamma, and `prospicio_prob::Mixture`, a finite
  mixture of any severities (attritional plus large losses): linear
  quantities as weighted sums, variance by the law of total variance,
  interior quantiles by bisection. Its probability-one quantile is the
  largest component endpoint, including infinity. Parity for the Weibull: SciPy and the mpmath
  integrals.
- `prospicio_prob::Loglogistic` (shape `α`, scale `θ` = the median; SciPy's
  `fisk`), Pareto-tailed: the mean is infinite for `α <= 1`, the variance
  for `α <= 2`, while limited and layer moments always exist. Limited
  moments use the unnormalized incomplete beta, reaching a non-positive
  second argument by recurrence; layers past `θ 2^(1/α)` use a series in
  `(θ/x)^α`, so far layers of heavy tails do not cancel. Parity: the mpmath
  integrals, SciPy for the mean and variance, and 40-digit closed forms
  for the quantile, cdf and survival (SciPy's `fisk` loses about five
  digits at `p = 0.999999`).
- `prospicio_prob::InverseGamma` (shape, scale; SciPy's `invgamma`),
  `InverseGaussian` (mean, shape `λ`; SciPy's `invgauss(μ/λ, scale=λ)`),
  `Burr` (the Burr XII: tail shape `α`, power `γ`, scale; SciPy's
  `burr12(c=γ, d=α)`) and `Beta` (shapes `a`, `b` on `[0, θ]`), for
  `aggregate` parity. Each gives its limited moments `E[min(X, u)^j]` and
  tail moments `E[X^j; X > u] - u^j S(u)` (the crate's `Moments` trait),
  and layers difference the first below the mean and the second above
  it. Limited moments exist past the moments that do, through
  `prospicio_math::special::{beta_lower, gamma_upper}` (the incomplete beta
  and gamma at a non-positive argument). The inverse Gaussian is written
  with the Mills ratio, so `e^(2λ/μ)` never forms
  (`knowledge/findings/inverse-gaussian-mills-ratio.md`).
- `prospicio_prob::Kumaraswamy` (#1337; shapes `a`, `b` on `[0, θ]`, built
  as `Kumaraswamy::new(a, b, scale)`, the arguments of `Beta::new`), a
  second family on a bounded interval. With `z = (x/θ)^a`,
  `F(x) = 1 - (1 - z)^b` and `Q(p) = θ (1 - (1 - p)^(1/b))^(1/a)` are both
  closed, where the beta's quantile is a bisection on the incomplete beta
  function, so it samples by the trait's inverse transform with no
  override. `z` is a beta variable with shapes 1 and `b`: `a = 1` is the
  beta with shapes 1 and `b`, and `b = 1` the power distribution, the beta
  with shapes `a` and 1. Decisions:
  - **In logarithms.** `F`, `S` and `Q` go through `ln(1 - z)`: `1 - z` is
    `-exp_m1(a ln(x/θ))` where `z` is above a half and `ln_1p(-z)` is used
    below, `ln(x/θ)` is `ln_1p((x - θ)/θ)` in the upper half of the
    support, where the difference is exact and the ratio rounds, and the
    quantile is `θ exp(ln(1 - e^s) / a)` with `s = ln_1p(-p) / b`. The unit
    tests hold `F` and `S` to `1e-12` at shapes of `1e-3` and `1e3`, where
    `1 - (1 - z)^b` from the powers returns zero (`z = 0.9^1000`, below
    the rounding of 1) or keeps twelve digits (`1 - 2^-b` at `b = 1e-3`).
    Where `x/θ` itself is below the smallest normal number, its logarithm
    is `ln x - ln θ`, `z` the exponential of `a` times it and the quantile
    takes `ln θ` inside its exponential: with `a = 1e-3` on `[0, 1e300]`,
    `z` at `1e-30` is 0.47 and not zero. Below a half, `z` is the power of
    the ratio in the lower half of the support only: in the upper half the
    rounding of the ratio is multiplied by `a`, which at `a = 1e6` on
    `[0, 2500]` left `S` `4e-9` off its value on `[0, 1]`, so `z` is
    `exp(a ln(x/θ))` from the exact difference there. Where `s` is below
    the smallest normal number (a small `p` over a large `b`), `1 - e^s` is
    `-s` and its logarithm `ln(-ln_1p(-p)) - ln b`: the quantile was zero
    for 0.47 at `p = 1e-312`, `b = 1e13`, `a = 1e3`. The log density's first
    term is `ln a + ln b - ln θ`, since `a b / θ` overflows on `[0, 1e-300]`
    from `a b = 1.8e8`. The quantile is the exponential of a logarithm of
    size `|ln(Q/θ)|`, whose rounding moves it by that many units in the
    last place, so it is monotone in `p` to that and no further: over
    consecutive floats of `p` it steps back by up to `2e-13` where `Q/θ`
    is `1e-301` (`a = 1e-3`) and by a few units in the last place where it
    is of order 1, and so are the draws in the uniform. A unit test holds
    the steps back to four times that rounding.
  - **Moments.** `E[X^k] = θ^k b B(1 + k/a, b)`
    `= θ^k Γ(1 + r) Γ(1 + b) / Γ(1 + r + b)` with `r = k/a`, symmetric in
    `r` and `b`. With `x` one more than the larger of the two and `s` the
    smaller, the logarithm is `ln Γ(1 + s) + ln Γ(x) - ln Γ(x + s)`: the two
    log-gammas at `x` are of size `x ln x`, and from `libm` their
    difference left the mean `5e-9` off at `b = 1e7`, `4e-3` at `1e13` and
    three quarters at `1e15` (a large `b` is the family's Weibull limit;
    a small `a` does the same through `r`). From `x = 20` the difference
    is written out from Stirling's series,
    `-(x - 1/2) ln_1p(s/x) - s ln(x + s) + s` and the difference of the two
    tails `1/(12x) - ...`, in which no term is larger than `s ln(x + s)`.
    Below `x = 20` the recurrence `Γ(x + 1) = x Γ(x)` takes `x` up to the
    series first, `ln Γ(x) - ln Γ(x + s) = ln_1p(s/x) + ln Γ(x + 1) - ln Γ(x + 1 + s)`,
    in which no term is larger than `s`: taken directly, the three
    log-gammas (near 13 at `b = 9`) left the mean 19 units in the last
    place off at `a = 1e6`, where its logarithm is `-3e-6`, and a unit
    test now holds it to `1e-15` against the product of `1 / (1 + r/i)` at a
    whole `b`. Where `θ^k` or the moment on `[0, 1]` is not a normal number
    and their product may be one, the product is `exp(k ln θ + ln E[(X/θ)^k])`,
    at a cost of about `k |ln θ|` units in the last place: as a product,
    the third moment at shapes 0.1 and `1e13` on `[0, 1e50]` was zero for
    `2.7e-208` and the skewness -0.007 for 69,900, and the mean at shapes
    `1e-3` and `1e3` on `[0, 1e300]` zero for `4.9e-301`. A moment is NaN
    where `k/a` overflows.
    The unit tests hold the four moments to `1e-13` against
    `k! / ((b + 1) ... (b + k))` at `a = 1` for `b` up to `1e15` and against
    `a / (a + k)` at `b = 1` for `a` down to `1e-15`. The third and the
    fourth are closed too, so `Dist::skewness()` and `excess_kurtosis()`
    take the general route of `prospicio_prob::shape` with closed moments
    about zero, under that route's allowance of `1e-11` for a moment (NaN
    below a coefficient of variation of about 4% and 11%). The moments
    are right to about `2^-52` of the terms of their logarithm: measured
    against mpmath at a few points each, within `4e-16` where a moment
    is of order 1, `3e-13`
    for a third moment of `3.9e-304` (`a = 0.01`, `b = 1e3`) and `1e-12`
    for the mean of `4.9e-301` above. That is below the route's allowance,
    so it needs none of the family's own, and at `a = 1` both statistics
    agree with the beta's closed forms to `1e-9` for `b` from `1e7` to
    `1e15`. The route itself, `shape::central`, now returns NaN for a
    statistic whose divisor, the power `3/2` or the square of the
    variance, is below the smallest normal number, for every family that
    takes it: a subnormal number carries an error of up to its own size,
    which the allowance does not count, and the excess kurtosis came out
    as `1.65e11` for `1.38e11` at shapes 0.1 and `1e9`, and as -1.286 for
    -1.2 for the uniform on `[0, 1e-80]` (the beta and the Weibull
    alike).
  - **Variance.** `E[X²] - E[X]²` cancels where the coefficient of
    variation is small, which is at a large `a` (of order `1/a`: `1e-6`
    off at `a = 1e5`, a tenth at `1e8`) and at a small `b` (of order
    `sqrt(b)`). It is formed as `E[X]² exp_m1(D)` with
    `D = ln E[X²] - 2 ln E[X]`, a second difference with step `r = 1/a` of a
    first difference with step `b` of `ln Γ`, so
    `D = -∫_0^b ∫_0^r ∫_0^r ψ''(1 + v + s + t) ds dt dv`, whose integrand has
    one sign. A step below a quarter is integrated (the 8-point
    Gauss-Legendre rule, exact to rounding that far from the pole) and a
    longer one differenced, with `ψ'` across `b`, `ψ` across `r`, and a
    private `ψ''`; with both steps long the direct difference stays. The
    unit tests hold it to `1e-13` against `a / ((a + 1)² (a + 2))` at `b = 1`
    for `a` up to `1e12` and against `b / ((b + 1)² (b + 2))` at `a = 1` for
    `b` down to `1e-12`. A variance that is not a normal number (a square
    that left the floats' range: the NaN of two infinities on
    `[0, 1e200]`) is formed again from the logarithm of the standard
    deviation on `[0, 1]`, `ln E[X] + ln(e^D - 1) / 2`, and `std_dev()` is
    the family's own: the square root of the variance, or that
    exponential times `θ` where the variance has left the range and the
    standard deviation has not (`θ / sqrt(12)` for the uniform on
    `[0, 1e-300]`, whose variance is zero and whose standard deviation
    was). `Dist::std_dev()` and `SeverityDist::std_dev()` forward to it.
    The variance and the standard deviation are NaN where `D` is below
    the smallest normal number and has lost its digits, from `a` near
    `1e154`.
  - **Limited moments without a beta function.** Substituting `w = (x/θ)^a`
    in `j ∫ x^(j-1) S(x) dx` gives an incomplete beta integral with shapes
    `p = j/a` and `q = b + 1` whose whole is `E[X^j] = θ^j p B(p, q)`, so
    `E[min(X, u)^j] = E[X^j] I_z(p, q)` and the tail moment
    `E[X^j; X > u] - u^j S(u) = E[X^j] I_{1-z}(q, p)`. The incomplete beta
    ratio's front factor divides by `B(p, q)`, which cancels:
    `E[X^j] I_z(p, q) = u^j (1 - z)^q C(p, q; z)` and
    `E[X^j] I_{1-z}(q, p) = u^j (1 - z)^q (p/q) C(q, p; 1 - z)`, with `C` the
    continued fraction alone, new in `prospicio-math` as
    `special::beta_fraction(a, b, x, y)` (DiDonato and Morris 1992,
    Algorithm 708, built from `x`, `y = 1 - x` and `a - (a + b) x`, where
    the fraction `beta_inc` sums starts with the rounded difference
    `1 - (a + b) x / (a + 1)`). `z` and `1 - z` each go in with their own
    digits. Below the centre `(p + 1) / (p + q + 2)` the first is the term
    and the tail moment is `E[X^j]` less it, above it the other way. The
    side is chosen by `z` where `z` is below a half and by `1 - z` against
    the centre's complement `(q + 1) / (p + q + 2)` above: with `a` below
    `1e-8` the centre is nearer to 1 than `z` resolves, and a limit at the
    pivot went to the side whose fraction has ended there, a NaN, as did
    the whole mean and second moment by the layer route, which passes the
    pivot. The term's factors `u^j` and `(1 - z)^q` go in logarithms where
    one of them is not a normal number, as the moments do (an expected
    excess of zero for `5e-148` at `a = 1`, `b = 1e13` on `[0, 1e300]`).
    The fraction is given 10,000 terms and takes about `5.5 a^(1/3)` just
    below the centre at equal shapes, so both parts are NaN near the
    centre when `j/a` and `b` are both above about `7e9`. Formed
    as `E[X^j]` times the ratio, both were wrong in two places: where `z`
    underflows the ratio was zero (a limited expected value of 0 for 0.4
    at `a = 1e3`, where it is now `u^j`), and at a large `b` the ratio took
    its own difference of log-gammas (`1e-8` off at `b = 1e7`). The unit
    tests hold the limited expected value and the expected excess to
    `1e-13` at `a = 1` for `b` up to `1e13`, on both sides of the centre.
    This is the same quantity as
    the partial moment `E[X^j; X <= u] = θ^j b B(z; 1 + j/a, b)` plus
    `u^j S(u)` (a unit test holds the two to `1e-12`), without the
    difference that the beta's tail moment takes: at shapes 1 and 40 the
    expected excess over 99% of the scale agrees with its closed form
    `θ (1 - u/θ)^(b+1) / (b + 1)` to `1e-12`, where `Beta` keeps ten
    digits. The limit that remains: with `j/a` far below 1 the limited
    moment below the centre is most of `E[X^j]`, and the tail moment, the
    difference, keeps a few units of `2^-52 E[X^j]` in absolute terms.
    Measured against mpmath over shapes `a` from `1e-3` to `1e6` and `b`
    from `1e-3` to `1e3` at six quantiles each, the limited expected value
    is within `7e-15` and the expected excess within `1e-12` up to
    `a = 1e3`; at `a = 1e6` the expected excess over the median is right
    to `1.4e-9` at `b = 9`, where it is `3e-7` of the mean, and to
    `2.3e-9` at `b = 1e3`; at `a = 1e5` and `b = 9` that over the median,
    `4e-6` of the mean, to `7e-11`.
  - **Open: the shared quadrature.** Two limits are those of
    `severity::survival_moment`, which every family's third layer moment
    and narrow layers go through, and the beta returns the same values.
    `layer_third_moment` at a large `a`, where the survival function
    falls within `θ/a` of the top, is off by about `1.4 / a` for a
    ground-up or wide layer (`1.4e-5` at `a = 1e5`, `b = 9`, up to the
    median, against the `1e-10` the method states); the third moment
    itself is closed and not affected. A layer narrow against its
    attachment that reaches the top of the support with `b` below 1,
    where the survival function ends in a fractional power, is right to
    about `1e-5`: at shapes 1 and 0.5 the second moment of the layer
    above 0.999999 is `9.9e-6` off `(8/15) 1e-15`. Open, in the lane's
    Next list: a closed third layer moment from the same two terms at
    order 3, and a quadrature that resolves both.
  - **The layer split.** `Moments::pivot`, where a layer integral changes
    from limited to tail moments, is the `u` at which `z` is that centre,
    for each order, so each side uses its one term. It was the mean, which
    with a small `a` lies far below: at `a = 0.001`, `b = 7`, a limit
    between the two had `E[min(X, u)²]` as the whole less a tail moment
    that is the whole to rounding, 27% off.
  - **A log density in Rust only**, `Kumaraswamy::ln_pdf`, as `Gamma` has
    one; the bindings have none for the beta either.
  - **Open: the fits.** It is not a `severity_fit::Family`, so neither the
    maximum likelihood fits nor `fit_targets` fit it: a family on a
    bounded interval needs its upper bound fixed or estimated there, which
    is a decision of its own.
  - **Bindings and tests.** Python
    `distributions.Kumaraswamy(a, b, scale=1.0)`, R
    `kumaraswamy_distribution(a, b, scale = 1)`. The unit tests of the
    module and `validation/tests/probability_kumaraswamy.rs`: the
    distribution function and the quantile as inverses over shapes from
    0.2 to 50, each direction where it is well conditioned; the beta at
    `a = 1` and at `b = 1`; limited expected values against the survival
    function integrated, and against closed forms at shapes of `1e-3` and
    `1e3`
    (`knowledge/findings/kumaraswamy-one-term-limited-moments.md`).
- `prospicio_prob::Kappa` (#1338): Hosking's four-parameter kappa
  distribution (Hosking 1994, "The four-parameter kappa distribution", IBM
  Journal of Research and Development 38(3)), built as
  `Kappa::new(xi, alpha, k, h)` with location `xi`, scale `alpha > 0` and
  shapes `k` and `h`, all finite. With `z = (x - xi)/alpha`,
  `F(x) = (1 - h (1 - k z)^(1/k))^(1/h)` and
  `x(F) = xi + alpha (1 - ((1 - F^h)/h)^k)/k`, each read as its limit at a
  shape of zero (`(1 - k z)^(1/k)` is `exp(-z)` at `k = 0`, and
  `(1 - h w)^(1/h)` is `exp(-w)` at `h = 0`). Decisions:
  - **Hosking's form, not Mielke's.** The issue named two distributions
    and left the choice to this note. Mielke's three-parameter kappa
    (Mielke 1973; Mielke and Johnson 1973) is the case `h < 0`, `k < 0` of
    Hosking's with a lower end at zero (Hosking 1994 gives the mapping: for
    Mielke's `a`, `b` and `theta`, `xi = b`, `alpha = b/(a theta)`,
    `k = -1/(a theta)` and `h = -a`), and it is also the Dagum (Burr type
    III) distribution. The four-parameter form holds it, the generalised
    Pareto (`h = 1`; the exponential at `k = 0`), the generalised extreme
    value distribution (`h = 0`; the Gumbel at `k = 0`) and the generalised
    logistic (`h = -1`; the logistic at `k = 0`), each with the same `xi`,
    `alpha` and `k`, and it has two independent R implementations to
    compare with (`lmom` and `lmomco`). A test holds Mielke's distribution
    function to `1e-12` from a hundredth of `b` up. Nearer to zero the
    difference `x - xi` cancels (the lower end is `xi + alpha/k`, which
    the mapping puts at zero only to rounding), and `F` is right to about
    `2^-52 theta b / x`.
  - **The sign of `k`.** Hosking's `k` is minus the shape `ξ` of the
    extreme value literature and of `Gpd::new(xi, beta)`: a negative `k` is
    a heavy upper tail with index `-1/k`, and a positive `k` a support
    bounded above. The parameter keeps Hosking's name and sign, which the
    paper's formulas and both R packages use; `Kappa` at `h = 1` is
    `Gpd::new(-k, alpha)` shifted to `xi`, and the tests compare the two.
  - **Support.** From `xi + alpha (1 - h^-k)/k` for `h > 0`
    (`xi + alpha ln h` at `k = 0`), from `xi + alpha/k` for `h <= 0` with
    `k < 0`, and without a lower end otherwise; up to `xi + alpha/k` for
    `k > 0`, and without an upper end otherwise. `lower_bound()` and
    `upper_bound()` are the quantiles at 0 and 1, bit for bit. They are
    rounded numbers, so no test asks for an exact 0 or 1 at one, and
    nothing is claimed within a few units in the last place of an end
    other than `xi`.
  - **In logarithms, with a shape of exactly zero as the limit.** The
    quantile goes from `ln F`: `ln y` with `y = -exp_m1(h ln F)/h`
    (`-ln F` at `h = 0`), then `z = -exp_m1(k ln y)/k` (`-ln y` at `k = 0`);
    `(1 - F^h)/h` taken directly has lost six digits at `|h| = 1e-10`, and
    both R packages lose them (`knowledge/references/r-lmom-kappa.md`).
    The distribution function goes from `ln w = -z ln_1p(-k z)/(-k z)` to
    `ln F = -w ln_1p(-h w)/(-h w)`, with `F = exp(ln F)` and the survival
    function `-exp_m1(ln F)`, never `1 - F`. No shape is called small: an
    exact zero takes the limit and every other value the same forms. Four
    refinements keep digits that those forms lose, each found by a test:
    for `h > 0`, `1 - h w` cancels near the lower end, so from `h w = 1/2`
    up it is `-exp_m1(ln h + ln w)`, which at `h = 1` is `-exp_m1(ln w)` and
    keeps the generalised Pareto's digits at its origin (`F(1e-20)` is
    `1e-20` to the rounding of its logarithm, `4e-15`); `ln y` is the difference `ln|1 - F^h| - ln|h|` where those two
    logarithms are below 1 in size together, and the logarithm of the
    quotient elsewhere (the quotient rounds by one unit in the last place
    of 1, which is `1e-10` of a `ln y` of `1e-6`: the exponential's quantile
    at `F = 1e-6` was `2.9e-11` off); a product that leaves the
    floats' range is formed in logarithms (`w` overflows for `h < 0` far
    down the lower tail, where `F = exp(-(1000 + ln 50)/50)` at `h = -50`,
    `k = 0`, `z = -1000` is zero from `w` itself; `F^h` overflows where `y^k`
    does not; `y^k` overflows where `y^k/k` does not; `(x - xi)/alpha` and
    `k z` overflow under a scale of `1e-300`); and a product below the
    smallest normal number (`k z`, `h w`, `h ln F`, `k ln y` at a shape of
    `1e-300`) has lost its digits, so the forms divide by it only as
    `ln_1p(v)/v` and `exp_m1(v)/v`, which are 1 there. Where a form
    changes, the two agree to rounding and no further, so both functions
    are monotone to a few units in the last place: over consecutive
    floats a unit test finds the distribution function stepping back by
    up to 4.4 of them across `h w = 1/2` (1 or less at `h = 1`) and the
    quantile by up to 2 of the scale, and so are the draws in the
    uniform.
  - **The covered range, and NaN outside it.** The distribution function,
    the survival function, the log density, the quantile, the ends of the
    support and the moments are tested
    for shapes that are zero or between `1e-300` and 50 in size, a scale
    from `1e-300` to `1e300` and a location up to `1e300` in size, against
    mpmath at 80 to 1580 digits
    (`validation/reference/kappa_mpmath.csv`, 7,877 rows: every pairing of
    shapes of zero, `1e-300`, `1e-12`, `1e-4`, 0.2 or 0.3 and 50 in size
    and of both signs, the ends of the scale and of the location on four
    pairs, the moments at the shapes where their routes change, and points
    near the lower end of a positive `h` under a large `k`). The
    constructor takes any finite parameters, as the item decided, and
    outside that range every function returns NaN (`Kappa::is_covered`
    tells): no test shows the accuracy there, and some of the forms above
    are known to fail (a `k z` that overflows under `k = 1e300`). Refusing
    such parameters in the constructor is the alternative, and is open.
    Inside the range the distribution function, the survival function, the
    log density and the quantile (from a probability of `1e-300` on either
    side) agree to `1e-13` beside what the rounding of their argument moves
    them by, each row carrying that allowance; a value far in a tail, the
    exponential of a large number, is right to that many units in the last
    place. Near the lower end of a positive `h` the distribution function
    is `(1 - e^l)^(1/h)` with `l = ln h + ln w`, and the two logarithms
    cancel: their own rounding, `2^-51 (|ln h| + |ln w|)` at most, moves
    `ln F` by that times `e^l / ((1 - e^l) h)`, about
    `2^-51 |ln h| / (h |l|)`, whatever the rounding of the argument does
    (under a large `k` it does little). No form in doubles avoids it, since
    the value is as ill conditioned in `h` there as in `x`. A comparison on
    random parameters found it (`8.6e-5` of a value of `1e-300` at
    `k = 50`, `h = 0.033`, where the allowance for the argument alone was
    `4.7e-5`); the rows carry it where `l` is above `-ln 2`, and the last
    54 of them lie where it is the larger part, kept up to an allowance of
    `1e-2` of the value (`1e-3` at most; the largest error among them is
    `2.1e-4` of the value, a fifth of its allowance). The severity
    methods are not in the table, and their ranges, which are narrower in
    the arguments, are in the paragraph on the severity below.
  - **Moments, by three routes.** With `y = (1 - F^h)/h` for a uniform
    `F`, `1 - k Z = y^k`, and `G(s) = ln E[y^s]` is Hosking's
    `-(1 + s) ln h + ln Γ(1 + s) + ln Γ(1/h) - ln Γ(1 + s + 1/h)` for
    `h > 0`, `ln Γ(1 + s)` at `h = 0` and
    `-(1 + s) ln(-h) + ln Γ(1 + s) + ln Γ(-s - 1/h) - ln Γ(1 - 1/h)` for
    `h < 0`. The moment of order `r` exists for `r k > -1` and, when
    `h < 0`, for `r k < -1/h`; the check comes before any gamma function,
    since `ln Γ` of a negative argument is a finite number. Where it does
    not exist the mean is infinite with the sign of the heavy tail (the
    upper one for `k <= -1`, the lower one for `h < 0` with `k >= -1/h`,
    where it is minus infinity), the variance and the standard deviation
    are infinite, and the skewness and the excess kurtosis NaN.
    The mean is `xi - alpha exp_m1(G(k))/k` and the standard deviation
    `alpha E[y^k] sqrt(exp_m1(D))/|k|` with `D = G(2k) - 2 G(k)`. From the
    gamma functions both lose `2^-52/|k|` and more as `k` tends to zero, so
    an argument `s` that is short (at most a fifth of the distance from
    zero to the nearest pole of `G`, which is at -1, and at `-1/h` for
    `h < 0`) takes `G(s)` as the integral of its derivative, a difference
    of digamma functions, and `D/k²` as the integral of `G''`, a sum or a
    difference of trigamma functions, over the square `[0, k]²`, both by
    the 8-point rule, which is exact to rounding that far from a pole.
    Written as `-G(k)/k` times `exp_m1(G(k))/G(k)`, the mean has the limit
    of `k = 0` in it (`-G'(0)`, the mean of `-ln y`), and so has the
    standard deviation, so `k = 0` needs no formula of its own. A longer
    argument takes the closed form, with the two log-gammas at `1/h` or
    `-1/h - s` raised to 20 by the recurrence and their difference written
    out from Stirling's series, as the Kumaraswamy's moments are, and the
    term in `ln|h|` joined to the series' logarithm, so that `h = 1e-300`
    loses nothing. For `h` above 4, where `G''` is a difference of nearly
    equal trigamma functions, `D` at a longer `k` is the integral over the
    short step `1/h` of a second difference of digamma functions. The
    standard deviation is the family's own, formed in logarithms and
    multiplied by `alpha`, so it holds where the variance has left the
    floats' range (a scale of `1e300`); `Dist::std_dev()` and
    `SeverityDist::std_dev()` forward to it, as they do for the
    Kumaraswamy. Both agree with mpmath to `1e-12`.
    The skewness and the excess kurtosis do not take the general route of
    `prospicio_prob::shape`, which the item named: that route returns NaN
    for a support that starts below zero and reads closed moments only
    from a lower end of zero, and most kappa distributions start below
    zero or have no lower end. `shape` has an arm for the family, as it
    has for an `Affine`, which calls `Kappa::skewness()` and
    `excess_kurtosis()`. Where `|k|` times the standard deviation of
    `ln y` is at most 1 and neither tail is heavy for the order
    (`r k >= -0.9`, and `r k <= -0.9/h` for `h < 0`), the statistic is the
    standardised moment by a quadrature of the quantile function, split at
    `F = 1/2` with `F = e^-s` below and `1 - F = e^-t` above, as the
    reference script does, on panels that double out to 400. The
    standardised loss is written in `ln y`, as
    `-exp_m1(k a)/(|k| sd)` with `a = ln y - G(k)/k`, and not as a quantile
    less the mean, which cancels where `y^k` is small against 1 (a large
    `k` under a large `h`); it is `-(ln y - E[ln y])` over the standard
    deviation of `ln y` at `k = 0`. The same quadrature's first and second
    standardised moments must come out as 0 and 1 to `1e-10`, or the
    statistic is NaN. Elsewhere (a heavy tail near the order at which the
    moment ceases to exist, or a large `k`) the closed raw moments of
    `y^k / E[y^k]` go through `shape::central` with a bound on their
    rounding from the sizes of the terms of `G`, which returns NaN where
    the cancellation may leave more than `1e-6`; there the raw moments are
    far apart and it does not cancel. Against mpmath both statistics
    agree to `1e-10` of the larger of the statistic and 1 (the worst of
    the rows is `2e-11`), on both sides of every switch, and no statistic
    whose moment exists came out NaN on a grid of 57 by 57 shapes.
    Hosking's L-moments are not built: they would be a public method with
    tests of its own, and nothing here needs them.
  - **A severity where the lower end is finite and no shape is above 1,
    under the rule of #1340.** With `h > 0`, or with `k < 0`, the support
    starts at a finite point, which may be below zero, and the kappa is a
    `Severity` under the rule for a severity that can be negative
    ("Decisions for `Severity`" below): `lev` and `stop_loss` are of the
    loss as it is, a layer attaches at zero or above,
    `Distribution::lower_bound()` is the lower end, and what needs a loss
    from zero up refuses it through `require_non_negative` (a test builds
    a truncation, policy limits, an `Affine` and a grid over one from 732,
    and has each refused over one from -3.94). The limited expected value,
    the expected excess and the layer moments are quadratures
    (`severity::survival_moment`), which the item chose over the closed
    forms in incomplete beta functions. Four things were needed for them
    to hold across the covered range, each found by a test at its ends.
    They integrate the standard distribution (location 0, scale 1) and
    scale the result, since the shared quadrature's absolute floors are
    wrong for a scale of `1e-300` (`1e-8` off).
    Every quadrature starts or ends at the median `m` of the standard
    distribution: below it the distribution function is integrated down
    from a point, as the survival function of the distribution seen from
    above (a private `View`), and above it the survival function up from a
    point, so each starts where its integrand is largest and falls from
    there, which is what the panels of the shared quadrature are laid out
    for. Up to the median the limited value is `limit - ∫ F`, and not
    `lower + ∫ S`: the lower end can lie far below the losses (`-3e90` at
    `h = 1e-300` with `k = 0.3`, `-1e12` at `k = -1e-12`), where that sum
    cancelled to zero. Above the median it is the limited value at the
    median and `∫_m^limit S`, without the mean, so that a limit has its
    value where there is none (`k <= -1`). From a point `a` below the
    median the expected excess and the layer moments take the part of the
    1 in `S = 1 - F` in closed form, `D^j` over the distance `D` to the
    top `t` of that part, the part of `F` as
    `Σ_i (-1)^(i-1) C(j, i) D^(j-i) M_i` with
    `M_i = i ∫_0^D v^(i-1) F(t - v) dv` (the binomial expansion of
    `(D - v)^(j-1)`), and the part above the median as
    `Σ_i C(j, i) D^(j-i) U_i` with `U_i = i ∫ s^(i-1) S(m + s) ds`. In one
    piece from the limit or from the retention, an integrand that is flat
    for thousands of scales and falls within a few was wrong by a fraction
    of a scale, the lane's open item `[survival-moment-sharp-fall]`: the
    exponential member's limited value at 5000 was 0.5, at `1e100` zero
    and at the largest float NaN, where it is 1; the mean of policy limits
    with one limit at `1e8` over a kappa with a mean of 1365 was 1109; the
    expected excess over 1000 of a loss around 10,000 was 0.21 low.
    The quadrature forms `v^(i-1)` times the integrand in a unit that is
    the largest power of two at most the extent and at most 1, and the
    result is multiplied by `alpha` times the unit `i` times in turn. In
    the unit of the scale a narrow layer's power underflowed (the second
    moment of the layer 1 xs 0 came out infinite under a scale of `1e160`
    and NaN under `1e200`, where it is 1), with the extent as the unit a
    wide layer's whole integral would, and a power of the scale leaves the
    floats' range where the moment does not (`1.1e-5` off under `1e-160`).
    And the quadrature is handed the distance over which its integrand
    halves from the start, in the place of the mean excess that its other
    callers give it. Without one it takes the width of its first panel
    from quantiles that it asks for at `1 - S / 2` and below, which is 1
    in floats where `S` is below `2^-53`, and then starts on a panel as
    wide as the layer (a layer of `1e120` scales from `1e10` under
    `k = -0.5` came out as `5e-105` for `4e-10`).
    Where the quadrature does not give a value to the accuracy stated
    below, the methods return NaN: where
    `(x - xi) / alpha` is not finite for a finite limit, retention or
    attachment, or `limit / alpha` is not a normal number (a limit of
    `1e10` under a scale of `1e-300` was read as no limit, and gave an
    infinite limited value for one of `4.9e-197`); where a limit or the
    top of a layer lies where the survival function is below the smallest
    normal number and the tail is heavy for the order of the moment
    (`j k < -0.9`: the quadrature stops where `S` is zero in floats, and
    what lies beyond is not small, about `1e308^(-j k - 1) / (1 + j k)` of
    a layer from the bulk whose moment exists, `2e-30` at `j k = -0.9` and
    0.08 at `j k = -0.99`, and most of one whose moment does not: the
    second moment of the layer `1e200` xs 0 under `k = -0.6` was `9.2e65`
    for `6.5e67`), or where such a layer attaches at a point `a` up the
    tail with `(1 + j k) ln(S(a) / 5e-324) < ln 1e12`, since what lies
    beyond is `(5e-324 / S(a))^(1 + j k)` of a layer that starts there (the
    second moment at `k = -0.45` of a layer that ends at `1e200` was right
    to `5.2e-13` from the point where `S` is `1e-200`, and `5.2e-8`,
    `5.2e-5` and `5.2e-3` off from `1e-250`, `1e-280` and `1e-300`); where
    a limit lies more than `1e290` scales above the
    median under a tail that has not underflowed there (the shared
    quadrature's first panel is no shorter than `1e-300` of a finite
    extent); and where the moment of a layer with a limit, or the power
    `j` of the distance from an attachment up to the median, leaves the
    floats' range.
    A moment without a limit (the expected excess, the tail value at risk,
    a layer with an infinite limit) has a rule of the same form. The
    shared quadrature of an infinite range stops where the survival
    function has fallen to the larger of `1e-250` of its value at the
    start and `2.2e-308`, and carries the integrand on from there as a
    power law, from the ratio of the last two octaves. Under a power tail
    that part is `(cut / S(s))^(1 + j k)` of the integral from `s`, and it
    was lost for some arguments: every large error of a comparison with
    mpmath on 18,690 values was that part to two digits (a second moment
    56% low at `k = -0.4995` and `h = 0.5`, a third `3.3e-3` low at
    `k = -0.33` and `h = -1`, a second `8.2e-10` low at `k = -0.42` from
    the point where `S` is `1e-250`), and with `1 + j k` of about `1e-7`
    and below the result was infinite for a moment that exists (an
    expected excess of plus infinity under a mean of `1e7`). So the
    methods return NaN where that part could be above about `1e-12`,
    `(1 + j k) ln(S(s) / max(1e-250 S(s), 2.2e-308)) < ln 1e12`, with `s`
    the retention or the attachment, or the median when that is above it:
    from the bulk `j k < -0.952` (the expected excess for `k` between -1
    and -0.952, the second moment between -0.5 and -0.476, the third
    between -1/3 and -0.317), and more from a start up the tail (at
    `k = -0.95` the expected excess has a value up to the retention where
    `S` is `2e-68`). Of the 18,690 values the rule keeps 9,498, right to
    `4e-13`, and refuses 9,192, of which 7,895 were right to `1e-11`; on
    a grid of 10,997 values with the rules in, every value that is kept
    and is a normal number is right to `2.6e-12` (a layer with a limit,
    the estimate of the part left out holding to a factor of 2 or 3). The
    review that found it proposed `1 + j k < 1e-3`, which leaves the rows
    above in. Under a light tail the failure is another: from a start at
    which `S` is below about `1e-270` the quadrature has too few octaves
    before its cut and carries on a tail that is not there (the
    exponential's expected excess was `6e-8` off from 670 scales, 2% off
    from 700, and its third moment from 702 infinite; all are right to
    `2e-14` from a start at which `S` is `1e-260`). From a start at which
    `S` is below `1e-260`, and for a layer with a limit from one at which
    it is not a normal number, the methods return zero where the moment of
    the excess up to the end of the support,
    `alpha^j S(a) (1 - k a)^j j! / Π (1 + i k)` (far up the tail `S` is
    `(1 - k x)^(1/k)` to rounding at every `h`), is below the smallest
    positive float, and NaN otherwise: not zero wherever `S` is zero in
    floats, which was the answer before and is wrong under a heavy tail
    (the layer `1e200` xs `1e200` at `k = -0.5` is `2e-200`) or a large
    scale. That closed form would also give the value in each of these
    cases, by a quadrature up to the point where `S` is the power to
    rounding and the closed tail from there, which is the lane's open
    item `[kappa-closed-tail]`; this change only refuses.
    At or below the lower end the expected excess is the mean less the
    retention, formed as `alpha` times the difference at scale 1 (from the
    mean itself it carried the rounding of the location, `1e-6` under a
    location of `1e300` and a scale of `1e290`), and a retention or a
    limit within the smallest normal number of the median is read as the
    median (it was NaN, which only a median of zero can show: `h = -1`
    with `xi = 0`).
    And a shape above 1 is no severity: with `k > 1` the survival function
    ends at the upper end in the power `1/k`, and with `h > 1` the
    distribution function starts at the lower end in the power `1/h`, a
    power below 1, which the shared quadrature does not resolve (the open
    item `[survival-moment-sharp-fall]` of the lane): the integral of `F`
    was `4e-5` off at `k = 5`, `h = 20` and `6e-9` at `k = 1`, `h = 50`, and
    at `h = 1` the expected excess over a quantile, which is
    `alpha (1 - p)^(k + 1) / (k + 1)`, was right to `1e-13` at `k = 2`,
    `1.8e-6` off at `k = 5` and `5.5e-7` off at `k = 50`. With both shapes
    at most 1, the limited value and the
    expected excess sum to the mean to `1e-10` of the two integrals
    (`1e-15` at worst) at every shape of zero and of `1e-300` to 1 in
    size, from the `1e-6` quantile to that of `1 - 1e-9`, and to `1e-11`
    of the larger of the mean and one scale (`2.2e-15` at worst) from 10
    to `1e15` scales above the median, where the expected excess is not
    NaN (it is for 17 of the 1,528 values, at `k = -0.05` from `1e15`
    scales, where it is `5e-261`); with both shapes negative and a
    product above 1 (`k` from -0.05 to -0.9 under `h` of -4, -10 and
    -50), where `F` leaves the lower end in the power `1 / (k h)`, below 1,
    as Mielke's distribution does with `theta` below 1, they sum to the
    mean to `1e-9` of the two integrals (`3.7e-12` at worst) from the
    `1e-12` quantile to that of `1 - 1e-9`; they scale
    exactly by a power of two; at `h = 1` the limited value agrees with
    the closed form to `1e-12` at limits of 1000 to `1e15` scales for `k`
    from -1.5 to 0, and they and three layer moments
    agree with the generalised Pareto's closed forms to `1e-7` (`3.2e-9` at
    worst, a layer at the top of the uniform distribution), for `k` from
    -0.7 to 1, from the `1e-6` quantile to that of `1 - 1e-9`; from a
    point at which `F` is zero in floats, 38 to a million scales below the
    losses, the expected excess and the unlimited layer moments are the
    moments about that point to `1e-13` (six pairs of shapes); a layer's
    three moments agree to `1e-11` (`3.8e-15` at worst) with those of the
    unlimited layers from its two ends, below the median, across it and
    above it (five pairs of shapes); under scales of `1e-300` to `1e300`
    against limits of `1e-200` to `1e200` and attachments of 0 to `1e10`
    that are not tied to the scale (the exponential and `k = -0.5` at
    `h = 1`, against closed forms written in the test) each of 1,804
    values is right to `1e-9` (888 of them, `8.9e-14` at worst), NaN as
    stated above (468), or beyond the floats' range with its truth;
    at `h = 1` the expected excess and the second and third moments of a
    layer without a limit agree with the closed forms to `1e-11` (`4e-13`
    at worst) for `1 + j k` from 0.05 to 0.9, from the lower end to `1e6`
    scales, and are NaN from 0.047 down to `1e-8`; from a start far up the
    tail they agree with the closed forms, and with mpmath at `h` of 0.5
    and -1, to `1e-11` (`2.8e-13` at worst) down to the survival
    probabilities of the rule, and are NaN or zero beyond;
    and under a location of `1e300` in size and a scale of
    `1e300` they are those of the standard distribution moved and scaled.
    Above the `1 - 1e-9` quantile of a kappa with a finite upper end
    (`k > 0`) the expected excess and the layers carry the rounding of
    `1 - k z`, up to about a tenth of what one unit in the last place of
    the argument moves them by (`1.7e-5` of a layer without a limit from
    `4e-10` below an upper end of 1400 at `k = 1`, `1.3e-7` of the
    expected excess at `U (1 - 1e-9)` at `k = 0.3`; 18 such values on a
    grid of 16,059).
    What integrates a kappa's survival function through the shared
    quadrature itself (`severity::limited_fourth` for the fourth moment
    and the excess kurtosis of policy limits over one, the third and
    fourth moments of a truncation of one) starts from zero or from the
    window's lower end, which can lie many scales below the losses, the
    failure that the split at the median cures in the methods above: for a
    loss around 10,000 with a standard deviation of 1.28 and a lower end
    of zero the limited fourth moment at 10,010 was above the unlimited
    one, `1.5e-4` off, and the third moment of the truncation to
    `(0, 1e5)` `6.3e-5` off. `Kappa` therefore lists two points in
    `Severity::breaks()`, where the distribution function leaves zero in
    floats (`ln F = -700`) and the median, at which the shared quadrature
    splits its range, though the survival function neither jumps nor bends
    there. With them those values, the same from a lower end of 990,000
    under a location of a million, and an ordinary loss agree with mpmath
    to `1e-12` (`6e-16` at worst, 19 values). A heavy tail is not cured by
    it and stays open as `[kappa-limited-fourth]`: the limited fourth
    moment has none of the NaN rules above, and with `4k < -0.9` and a
    limit at which the survival function has underflowed it is `7e-8` low
    (`k = -0.245`, a limit of `1e81` scales), 16% and 51% low
    (`k = -0.2499`, limits of `1e100` and `1e200`), `4.1e67` for `7.2e135`
    (`k = -0.3`, a limit of `1e200`, where the unlimited moment does not
    exist) and infinite for `8e300` where the cube of the limit leaves the
    floats' range (`k = -0.5`, a limit of `1e150`); at `k = -0.24` and
    `-0.23` under a limit of `1e200` it is right to `1.5e-13`. The
    generalised Pareto with the same tail goes through the same quadrature
    and is low by the same amounts (`Gpd::new(0.2499, 1.0)`: right to
    `1.4e-16` under a limit of `1e60`, 16.1% low under `1e100`, 50.7% under
    `1e200`), so this is a limit of `severity::limited_fourth` under a
    heavy tail and not the kappa's own. The cure is a closed tail in that
    quadrature, or a limited fourth moment of each family's own, which
    needs a method on the shared `Severity` trait that policy limits would
    call. The raw third and fourth moments come from the mean, the
    standard deviation and the shape statistics, and are infinite where
    the upper tail is too heavy.
    With `h <= 0` and `k >= 0` the support has no lower end (the Gumbel,
    the logistic, a generalised extreme value distribution bounded above).
    The rule of #1340 was written and tested for a finite origin, and the
    crate's `Normal` states the convention: a distribution on the whole
    line is a `Distribution` and not a `Severity`. So for those
    parameters, for a shape above 1 and for a lower end beyond the floats'
    range, `Dist::as_severity()` is `None` and `SeverityDist::try_from`
    hands the distribution back, as for a `Sampled`; the readers of a
    document, the Python and the R bindings refuse it by name where a
    severity is asked for, with the rule in the message; and the
    `Severity` methods of the type, which exist for every parameter
    because the trait is implemented for the type, return NaN. The
    moments, the distribution function, the quantile, the draws and the
    shape statistics are those of any kappa. `Kappa::is_severity()` is the
    one predicate for which kappa is a severity. The rule that a layer
    attaches at zero or above is in two more places, `Kappa::layer_moment`
    (the larger of the attachment and zero) and the condition of
    `layer_third_moment`'s shortcut to the raw moment (a lower end at or
    above zero), so a change of the rule for negative severities changes
    those three.
  - **The document.** Family `kappa` with the keys `xi`, `alpha`, `k` and
    `h`, at format version 1 under the rule below (a new family is a new
    `family` string), with the frozen file
    `validation/reference/artifacts/distribution_v1_kappa.json`.
  - **Sampling** is the trait's inverse transform, with no override, so
    the draws are the quantiles of the uniforms, monotone in them.
    `Kappa::quantile_upper(u)` takes the probability above the quantile
    through `ln_1p(-u)`, for a caller that has it: `quantile(1 - u)` rounds
    `1 - u`. The uniforms of `StreamRng` lie on a grid of `2^-53`, so the
    draws gain nothing from it.
  - **A log density in Rust only**, `Kappa::ln_pdf`, as the Kumaraswamy
    has.
  - **Open.** It is not a `severity_fit::Family`: its location and its
    shapes are real numbers, which that enum's logarithmic transforms do
    not hold, so neither the maximum likelihood fits nor `fit_targets` fit
    it, and there is no L-moment fit (Hosking's `pelkap`). A kappa with a
    shape above 1 is not a severity until the shared quadrature resolves a
    power below 1 at an end of the support, or its limited moments are
    written in incomplete beta functions. A lower end
    that Mielke's mapping puts at zero is a rounded number and can come
    out a unit in the last place below it, which the guards for a loss
    from zero up then refuse: of 10,000 parameter sets drawn with `a` and
    `theta` from 0.2 to 5.2 and `b` from 0.5 to 1000, the end is zero for
    7,910, above it for 1,041 and below it for 1,049, so about one of
    Mielke's distributions in ten is refused by a truncation, policy
    limits or a grid (a unit test asserts the three counts, which sums,
    products and quotients alone give). A constructor from
    Mielke's parameters that pins the end is not built: the pin would be
    a fifth field of the saved document. All three are in the lane's Next
    list.
  - **Bindings and tests.** Python `distributions.Kappa(xi, alpha, k, h)`
    with the properties `lower_bound` and `upper_bound`, R
    `kappa_distribution(xi, alpha, k, h)` with `@lower_bound` and
    `@upper_bound` (`kappa` alone is a function of base R). The unit tests
    of the module; `validation/tests/probability_kappa.rs` with the
    reference table of nine parameter sets, one for each sign of `k` and of
    `h`, and of shapes of `1e-10` in size
    (`validation/reference/kappa_reference.csv`, from the forms of
    `validation/scripts/kappa_reference.R`, which prints `lmom` and
    `lmomco` beside them), the mpmath table, the special cases against
    `Gpd` and `Exponential` and against closed distribution functions, and
    Mielke's case; `python/tests/test_probability_kappa.py` and
    `R/prospicio/tests/test-probability-kappa.R`.
- `prospicio_prob::Truncated` conditions any severity on
  `lower < X <= upper` (`aggregate`'s `sev_lb`, `sev_ub`), with layer
  moments from the inner severity's. For narrow bands, variance integrates
  the first two moments on either side of the conditional median. Expanding
  panels follow the tails when most mass occupies only part of the window. `Truncated::splice` is a `Mixture` of
  such pieces with consecutive windows. Parity for all five: SciPy for
  the cdf, survival, quantile and moments, and 30-digit integration of the
  survival for layer means and second moments
  (`validation/scripts/mpmath_layer_moments.py`).
- `prospicio_prob::severity_fit::fit_severity` (decided 2026-10-14,
  #194) fits a lognormal, gamma, Weibull, Burr or Lomax (#328) to the `LargeLosses` the
  Pareto fits take: each loss contributes `w (ln f(y) − ln S(r))`, or
  `ln S(y)` in place of `ln f(y)` when censored. One entry point over a
  `Family` enum returns a `SeverityFit` (the `Dist`, parameters,
  covariance from a central-difference Hessian of the log-likelihood,
  log-likelihood, AIC, BIC, `converged`), rather than a `fit` on each
  family. Nelder–Mead runs over the logarithms of the positive
  parameters from moments of the uncensored losses; the Burr starts from
  the Weibull fit and two heavier tails and keeps the best, since on
  little data it drifts towards a boundary where it mimics a Weibull
  (`α → ∞`) or a Pareto. The Lomax, Bahnemann's Pareto, is the Burr
  with `γ = 1` and returns a `Dist::Burr`; it starts from three tails
  with the scale that puts the median at the losses' own, and on losses
  with a coefficient of variation at most 1 its maximum runs to the
  exponential limit (`α, θ → ∞` with `θ/α` fixed). Truncation from
  above (#328, `LargeLosses::truncated_above`): loss `i` is conditioned
  on `r_i < X ≤ u_i`, so `ln S(r)` becomes `ln(S(r) − S(u))` and a
  censored loss's `ln S(y)` becomes `ln(S(y) − S(u))`, both computed as
  `ln S(a) + ln(1 − S(u)/S(a))`. The Pareto fits refuse such data (their
  `truncation` argument is the common bound of a truncated Pareto);
  `goodness_of_fit` conditions both sides on a bound common to every loss
  and refuses bounds that differ, since the product-limit estimate is
  then biased (Efron and Petrosian's estimator is not built). `ln S` is exact for the Weibull and Burr, through
  the Mills ratio for the lognormal's upper tail, and `ln Q` of the
  regularized incomplete gamma for the gamma. Tested: untruncated
  closed forms (the lognormal's mean and n-denominator sd of the logs with
  standard errors `σ/√n` and `σ/√(2n)`, the gamma's `ln k − ψ(k)` equation,
  the Weibull's profile equation), and recovery of all four within 4.5
  standard errors on 10,000 draws reported above 300 for half of them and
  capped at 5,000, with a zero score at the maximum. This answers the
  issue's GLM line too: an intercept-only GLM stays untruncated.
  The diagnostics for such data are `severity_fit::product_limit`, the
  Kaplan–Meier estimator with left truncation (the risk set at `x` is the
  weight with `r < x ≤ y`; Tsai, Jewell and Wang, 1987), which estimates
  `S(x)/S(τ)` with `τ` the lowest reporting threshold, and
  `goodness_of_fit(dist, data)`, which sets any severity against it: P-P
  (the model's `S(x)/S(τ)`), Q-Q (the model's conditional quantile at the
  middle of each step, so the last step's estimate of 0 does not ask for
  the quantile at 1) and the largest distance on both sides of each jump.
  The distance is a Kolmogorov–Smirnov statistic, but its null
  distribution is not the classical one once parameters are fitted or the
  data truncated, so no p-value is given. Tested: the weighted empirical
  survival without truncation, a truncated risk set, and Weibull draws
  reported above 0, 200 or 500 and capped at 4,000 within 0.02 of the
  truth, with the Q-Q column within 10% where the risk set is large.
- More families for one AIC ranking (decided 2026-11-11, #800):
  `Family::Loglogistic` (the Burr with `α` pinned at 1, a `Dist::Loglogistic`),
  `Family::Exponential` (a new `Exponential` distribution with closed-form
  layer moments by memorylessness, in `Dist` and its JSON as
  `{"family": "exponential", "mean": θ}`; its truncated, censored maximum is
  `Σ w (y − r) / Σ_uncensored w`), and the Pareto families fitted from a
  threshold `t`, `Family::Pareto` (`t`, `alpha`) and `Family::GenPareto`
  (`t`, `alpha_ini`, `alpha_tail`, Riegel's form), through
  `fit_severity_with_threshold(family, data, t)`. They come back as the
  same `SeverityFit`, scored on the body likelihood, `t` pinned: its
  standard error and covariance entries are NaN and it is not counted in
  AIC or BIC (`Family::estimated_parameters`). Their survival is 1 below
  `t`, so they condition each loss on `max(r, t)`: documented rather than
  enforced, since a comparison is valid exactly when every reporting
  threshold is at least `t`. `Family::ALL` lists the nine in a
  comparison's order; the grouped and limited-mean fits refuse the two
  Pareto families. `Pareto`, `PiecewisePareto` and `Gpd` gain
  `fit_statistics(data)`, the same likelihood with AIC and BIC
  (`FitStatistics`) for any fit, truncated ones included. Tested against
  SciPy's own densities (`validation/scripts/scipy_severity_fits.py`).
- Comparing the fits and the fit-curves table (decided 2026-11-11, #804):
  `compare_fits(data, families, t)` fits each family (the Pareto families
  from `t`) and keeps each fit or its error, and `rank_by_aic` sorts them,
  stably, failures last. Where `fit_severity_with_threshold` only documents
  the `max(r, t)` rule, `compare_fits` enforces it: with a Pareto family
  named, every reporting threshold must be at least `t`, and the losses
  must not be truncated from above. `fit_curves(data, t, families, points)`
  is the table behind a chart of every fit on a log axis: the losses at or
  above `t` ascending, the plotting positions `(n − i + 0.5) / n` (never 0
  at the largest loss, as the product-limit estimate is, so a log axis
  keeps it), and each family's survival conditional on `t`,
  `(S(x) − S(U)) / (S(t) − S(U))` with `U` the losses' common bound from
  above (`S(U) = 0` without one), the families in AIC order and a failed
  fit left out. It refuses censored or weighted losses, since the plotting
  positions count each loss once. Thinning to `points` rows takes
  `thinned_rows(n, points)`, numpy's `unique(round(linspace(0, n − 1,
  points)))` to the bit: `i · ((n − 1) / (points − 1))`, the last index
  exactly `n − 1`, halves rounded to even (`f64::round_ties_even`); the
  plotting positions are still counted among all `n`. Python
  `prospicio.distributions.fit_curves(losses, threshold, families=None,
  points=200)` (a dict of columns, ready for `pandas.DataFrame`) and R
  `fit_curves()` (a data frame) take the losses above one threshold.
  Tested against SciPy's fits (`validation/scripts/scipy_fit_curves.py`).
- The KS p-value and the tail moments of a fit (decided 2026-11-11, #805):
  `prospicio_math::kolmogorov::kolmogorov_sf(n, d)` is the two-sided
  Kolmogorov-Smirnov tail `P(D_n > d)` by SciPy's `kstwo` methods (Simard
  and L'Ecuyer): Ruben and Gambino's closed forms at the ends, twice
  Smirnov's exact one-sided tail where it equals or is within double
  precision of the two-sided one, Durbin's matrix (Marsaglia, Tsang and
  Wang) in between, and Kolmogorov's limit `kolmogorov_limit_sf(√n d)`
  where that matrix would pass 401 rows (SciPy uses Pelz and Good's series
  there; the two agree to about 1e-3). `GoodnessOfFit::ks_p_value` applies it
  to `max_distance` with `n` the total weight: with one threshold and no
  censoring this is `scipy.stats.kstest`'s p-value, and it is documented
  as optimistic for a fitted severity. `tail_moments(dist, t)` gives the
  mean and CV of `X | X > t` from the exact layer moments, infinite where
  the moment diverges. Python and R add `ks_p_value`, `tail_mean` and
  `tail_cv` to `goodness_of_fit`, `t` the lowest reporting threshold.
- The KS p-value by the parametric bootstrap (decided 2026-11-12, the
  follow-up #805 left): `severity_fit::ks_bootstrap(fit, data, limits,
  replicates, seed)` draws `replicates` samples from the fit, each loss
  conditional on its reporting threshold and bound from above and censored
  at its policy limit, refits each with the fit's family and `t`, and
  returns `(1 + #{D*_b ≥ D}) / (B + 1)` over the `B` replicates that refit
  (Davison and Hinkley's (4.11), the formula of SciPy's `goodness_of_fit`).
  - **Policy limits are an argument.** `LargeLosses` records a limit only
    where it capped a loss. A loss under a limit it did not reach was
    still exposed to it, and drawing that loss without a limit lets the
    replicates show losses the data never could. So `limits` is optional:
    without it a censored loss's limit is its own value and an uncensored
    loss has none, and the docs say to give it when uncensored losses had
    limits too.
  - **Weights are whole numbers of losses**, each drawn on its own; a
    fractional weight is an error, since a replicate needs a number of
    losses.
  - **One stream per replicate.** Replicate `b` draws from
    `StreamRng::new(seed, b)` (`docs/design/rng.md`), so the result is the
    same on any number of threads; the replicates run on rayon.
  - **A replicate refits a body family from the data's estimate, without
    standard errors** (decided 2026-11-12, for `PRO.SEV.FIT.KS`): its
    maximum is near the data's, and the warm start keeps a fit at a
    boundary of its family from walking there again each time. The Pareto
    families refit by their own estimators.
  - **The body fits' simplex runs in rounds** (decided 2026-11-12): 250
    moves each, restarted from the best point, stopping when a round meets
    the tolerance or no longer improves the likelihood by 1e-9 relative, at
    most 40,000 moves as before. On losses reported above a high threshold
    the gamma's likelihood rises toward its supremum only as the shape goes
    to 0 (the truncated gamma has a proper limit there), and one simplex
    stretched along that ridge never met its tolerance: all 40,000 moves,
    5.2 seconds a fit. In rounds it stops in 83 milliseconds; fits that
    converge in a round are unchanged.
  - **A failed refit is left out and counted** (`failed`) rather than
    failing the call, which errs only when no replicate refits.
  - **Parity.** `validation/tests/severity_fit.rs`: SciPy's
    `goodness_of_fit(..., statistic="ks")` on 40 untruncated losses for the
    five body families it can fit with `loc` fixed, within four standard
    errors of the two Monte Carlo estimates; the bootstrap null
    distribution's upper points against Stephens' tables for the
    exponential and the normal (the lognormal's logarithms), within 2%;
    and its calibration under truncation and censoring, where no table
    exists: 200 lognormal samples with three reporting thresholds and a
    limit reject at the 10% level 19 times (20 expected) and the classical
    p-value 3 times. Python and R: `ks_bootstrap(family, losses, ...,
    limits, replicates = 999, seed = 0)`. Not yet in Excel: `PRO.SEV.FIT`
    recalculates often, and 999 refits per family on each recalculation
    is the Excel lane's call.
- `prospicio_prob::grouped_fit` (#328, third part) fits the same families
  to grouped losses, `GroupedLosses` of counts in size bands
  `(b_k, b_{k+1}]`, without individual amounts (Bahnemann, CAS Monograph
  2, sections 2.4 and 2.5). The losses are conditioned on the range of the
  bands, `p_k = (S(b_k) − S(b_{k+1})) / (S(b_0) − S(b_n))`, so a first
  bound above 0 is a deductible's truncation and a finite last bound a
  truncation from above. `fit_grouped(family, data, method)` maximizes the
  multinomial log-likelihood `Σ O_k ln p_k` (`GroupedMethod::
  MaximumLikelihood`) or minimizes Pearson's chi-square
  (`MinimumChiSquare`), by Nelder–Mead on the family's unconstrained
  scale from the `fit_severity` fit of losses placed at the bands'
  midpoints (an open top band censored at its lower bound), and the
  minimum chi-square from the grouped maximum likelihood fit too. Both
  estimators reach the grouped data's Fisher information `N Σ ∇p ∇pᵀ / p`
  asymptotically, so `GroupedFit::covariance` is its inverse for either;
  the fit reports the chi-square with its degrees of freedom (bands with a
  positive expected count, less one, less the parameters) and p-value.
  `fit_lev_distance(family, sizes, empirical, weights, start)` is
  Bahnemann's minimum distance: it minimizes `Σ w (E[X; x_j] − e_j)²`
  against empirical limited means, which are exact from grouped data with
  each band's total and stay exact under a policy limit at or above the
  last size; without a start it fits losses spread so that the slopes of
  the empirical limited means are their survival. One entry point per
  objective over the `Family` enum, as `fit_severity`. Tested against
  Bahnemann's printed fits: Ex 2.7's chi-square 3.095, Ex 2.11's
  lognormal on bands above a deductible (6.6916, 2.6965; chi-square 4.691
  and its expected counts), P2.16's gamma (4.7432, 337.31), P2.43
  (9.495111, 1.084180), Ex 2.10's minimum limited-mean distance
  (6.9852, 2.5850; the fitted limited means to the unit) and P2.39
  (9.778102, 1.444776); Ex 2.8's printed lognormal is not the minimum
  (its chi-square is 1.020, not the 1.828 printed), which is 0.614 at
  (7.2857, 0.4570). The grouped maximum likelihood fit has a zero score,
  and R's `optim` on the same likelihood agrees.
- `prospicio_prob::PolicyLimits` (decided 2026-10-14, #213) is a severity
  capped by a mix of policy limits, `min(X, L)` with `L = limits[j]` with
  probability `weights[j]` (normalized to 1; infinity for an unlimited
  policy), independent of `X`. It is a `Dist` variant of its own, not a
  `Mixture` of one-limit pieces, so a limits profile is one object that
  saves as JSON with its limits. Zero-weight bands remain in the profile
  and contribute no mass, moments or quantile endpoints. Every quantity is a weighted sum of the
  base severity's limited moments (`lev(min(d, L_j))`, and
  `layer(min(l, L_j − a), a)` over the limits above `a`), so it is exact
  and never forms `mean − lev`. The distribution function has an atom
  `w_j S(L_j)` at each finite limit. The quantile bisects and then takes
  the smallest limit whose cdf reaches `p`, so a `p` inside an atom
  returns the limit itself. Its third and fourth moments are the weighted
  sums of the base severity's limited ones (#1339, "Fourth moments,
  skewness and excess kurtosis" below). Tested: layer moments
  against midpoint integration of the survival, the atoms' quantiles, a
  single infinite limit equal to the base severity, a JSON round trip, and
  `Grid` discretizations in Python and R. The distribution document's
  reader keeps weights that already sum to 1 within `1e-12` as written
  (#1326): divided by their sum, normalised weights such as `[3, 3, 3, 1]`
  divided by 10 (which sum to `0.9999999999999999`) move in the last bit,
  so a second division would break the bit-for-bit reload. Weights that do
  not sum to 1 (counts written by hand) are normalised as
  `PolicyLimits::new` does. Documents already written read as before or
  closer to the saved values, so the format version stays 1.
- **Growth curves.** Clark's LDF and Cape Cod methods model the share of
  ultimate reported by age `t` as a growth curve `G(t)`, usually the
  loglogistic `t^ω / (t^ω + θ^ω)` or the Weibull `1 - exp(-(t/θ)^ω)`.
  These are exactly `Loglogistic::cdf` and `Weibull::cdf` with shape `ω`
  and scale `θ`, so `prospicio-prob` supplies the curves: any `Distribution` on
  the positive axis is a valid growth curve through its `cdf`. Fitting
  them to a triangle belongs to the Reserving lane.
- `prospicio_prob::Sampled` and the `Empirical` trait (`draws`, `sorted`,
  `mean_of`, `var`, `tvar`), and `prospicio_prob::risk::{var_sorted, tvar_sorted}`,
  the shared risk measures every domain calls.
- `prospicio_prob::Severity` (`lev`, `stop_loss`, `layer`), implemented for
  `Lognormal`. Parity: `validation/reference/severity_mpmath.csv`, from
  30-digit integration of the survival function
  (`validation/scripts/mpmath_severity.py`), at limits out to the
  `1 - 1e-9` quantile.

- `prospicio_prob::Grid`, the discretized representation, with
  `Grid::local_moment` (needs `Severity`), `Grid::rounding` and
  `Grid::lower`, each returning a `DiscretizationReport`. A `Grid` is a
  `Distribution` and a `Severity` (exact LEV, stop-loss and layers on the
  grid). Parity: `validation/reference/grid_mpmath.csv`, masses from the
  textbook definitions at 30 digits (`validation/scripts/mpmath_grid.py`).
- `prospicio_prob::Discrete`, a distribution on finitely many values of
  either sign and any spacing: the rows of the P&L ledger
  (`docs/design/pnl.md`, PR 1). Equal values (to `1e-12`) merge, the
  probabilities are rescaled to 1 (unless they already sum to 1 to
  `1e-12`, which keeps a cumulative on a quantile's jump where `aggregate`
  has it), and the lower and upper quantiles,
  `tvar` (the upper tail) and the return-period table (`tail`,
  `RETURN_PERIODS`) follow `aggregate`'s `GridDistribution` and
  `make_var_tvar`, including its `k / n` cumulative for equal masses.
  `Distribution`, `pmf`, `skewness`. Parity:
  `validation/reference/discrete_aggregate.csv` (544 values, `1e-12`;
  `1e-10` on TVaR and skewness). Python `Discrete`, R
  `discrete_distribution()`.
- `prospicio_prob::Affine`, a severity scaled and shifted, `Y = scale · X
  + shift` with `scale > 0` and a finite shift of either sign (#318;
  `aggregate`'s `10 * lognorm 1 + 20`; a negative shift since #1340,
  "Decisions for `Severity`" below). A `Dist` variant held in an `Arc`, like
  `Truncated`, and saved as JSON with its inner severity. Below the shift
  `S_Y = 1`; above it `S_Y(y) = S_X((y − shift) / scale)`, so a layer is a
  length plus `scale` times a layer of `X`, and the layer's second moment
  is `c² + s² m₂ + 2 (lo − a) s m₁` by the change of variable
  `y = shift + s t`. Python `Affine`, R `affine_distribution()`.
- `prospicio_prob::SizeOfLoss`, a severity from a size-of-loss table:
  claim counts and loss totals by band (#338; Werner and Modlin's *Basic
  Ratemaking* chapter 11). A table does not say how claims spread within a
  band, so each band's claims sit at its average: the limited expected
  value is then exact at every band edge, `(losses below b + b · claims
  above b) / claims`, which is where the book reads it, and the mean is the
  table's. An ogive would put the band's mean at its midpoint and miss the
  loss totals. The variance sees only the band averages. A `Dist` variant
  saved as JSON with its bounds, counts and losses; the top bound may be
  infinite. Python `SizeOfLoss`, R `size_of_loss()`.
- `prospicio_prob::Normal`, on the whole real line (asset and log-return
  models), and `prospicio_prob::Ogive`, the piecewise linear distribution
  function of grouped data (#366). The normal is a `Distribution` but not a
  `Severity`, whose losses start at a finite lower end; it has a closed-form `tvar`
  (`μ + σ φ(z_p) / (1 − p)`, by the Mills ratio above the median) and a
  `pdf`. The ogive requires non-negative boundaries, so it is a `Severity`:
  its survival function is linear on each band, which makes the trapezoid
  rule exact for `lev` and `stop_loss` and Simpson's rule exact for the
  layer's second moment; its raw moments are those of uniform bands, and
  `from_counts` builds one from grouped counts. Neither joins the `Dist`
  enum: like `Discrete` each is a class of its own in the bindings (Python
  `Normal`, `Ogive`; R `normal_distribution()`, `ogive()`,
  `ogive_from_counts()`).

- `prospicio_prob::Counting` (`pmf`, `cdf`, `mean`, `variance`, `panjer_ab`, `pgf`,
  `quantile`, `sample`), with `Poisson` and `NegativeBinomial` (Klugman's
  `r`, `beta`; SciPy `nbinom(n=r, p=1/(1+beta))`). Parity: claim-count rows
  in `validation/reference/distributions_scipy.csv`.
- `prospicio_prob::count_families`, the counts of `aggregate` and *Loss
  Models* beyond the Panjer `(a, b, 0)` class: `ZeroModified` (and
  zero-truncated) over any base count, `Logarithmic`, `MixedPoisson`
  (gamma or inverse Gaussian mixing, with a fixed part: negative binomial,
  Delaporte, Poisson-inverse Gaussian and its shifted version),
  `CompoundPoisson` (Poisson-stopped sums: Neyman type A, Pólya-Aeppli)
  and `EmpiricalCount`, with the closed enum `CountDist` over every count.
  Python `prospicio.distributions.Count`, R `claim_count_dist()` and its
  constructors (`zero_modified_count()`, `mixed_poisson_count()`, ...).
  Parity: `validation/reference/counts_aggregate.csv`
  (`validation/scripts/aggregate_counts.py`), 320 probabilities against
  `aggregate` 1.0.1 at `1e-12`.

### Decisions for `Counting`

- Probabilities come from log-gamma closed forms, not by running the
  `(a, b, 0)` recursion, so they carry no accumulated rounding; a test
  checks they satisfy the recursion `panjer_ab` reports.
- `quantile(1)` is `u64::MAX`; sampling is inverse transform from 0, so its
  cost grows with the mean (fine for annual claim counts).
- **`panjer_ab` is optional and means the `(a, b, 1)` class**: `Some((a,
  b))` when `p_k = (a + b / k) p_{k-1}` for `k >= 2`, `None` otherwise.
  Panjer's recursion runs on the `(a, b, 1)` form, with the extra term
  `(p_1 - (a + b) p_0) f_k` that vanishes in the `(a, b, 0)` class, so
  zero-modified, zero-truncated and logarithmic counts use it; counts
  outside the class (mixed Poisson, compound, empirical) need FFT, which
  uses only the pgf.
- **Counts outside the class keep a probability table** built on
  construction, out to where the terms fall below `1e-20` past the mean
  plus ten standard deviations: the Poisson-inverse Gaussian by Willmot's
  (1987) three-term recursion, compound counts by the compound Poisson
  recursion, and a fixed part of a mixing by convolution with its
  Poisson. `pmf` is then a lookup.
- **A mixing's `cv` is that of the whole mixing variable** `Θ`, fixed part
  included, as in `aggregate`, so the variance is `λ + λ² cv²` whatever the
  shift.
- **`aggregate`'s named counts are constructors on existing types**, not new
  families: `EmpiricalCount::fixed(n)` (`fixed`; an integer `n`, where
  `aggregate`'s pgf `zⁿ` is meaningless for a fraction),
  `Binomial::bernoulli(p)` (`bernoulli`, mean `p < 1`) and
  `NegativeBinomial::geometric(mean)` (`geometric`, on `0, 1, …`, so
  `r = 1`, `β = mean`, `P(N = 0) = 1 / (1 + mean)`). The bindings expose
  them as `Count.fixed`, `Count.bernoulli`, `Count.geometric` (Python) and
  `fixed_count()`, `bernoulli_count()`, `geometric_count()` (R).

### Decisions for `Grid`

- **Probabilities always sum to 1.** Discretization lumps the source's mass
  above the last point onto that point, and the report records it as
  `tail_mass = S((n - 1)h)`, with `source_mean`, `grid_mean` and
  `mean_error()`. Choosing `n` so `tail_mass` is negligible is the caller's
  job; aggregation will check it.
- **Local moment matching keeps the limited mean:** the grid's mean is
  exactly `LEV((n - 1)h)`, so `mean_error() = -stop_loss((n - 1)h)`.
- **No upper-bound method.** Lumping the tail onto the last point moves mass
  down, which breaks the upper bound; it returns if a use needs it, with
  the tail handled separately.
- Grids start at 0 (open question 2).
- **TVaR on a grid is the coherent one**, `(1/(1 − p)) ∫_p^1 VaR_u du`
  (`Grid::tvar`, `risk::tvar_weighted`), as `aggregate`'s grid TVaR, which
  returns the largest point once `p` reaches the last point's cumulative
  start. `tvar_threshold(p)`, the level `t` with `TVaR(t) = VaR(p)` (the
  lower VaR), is solved by bisection to the last bit, on a grid and on a
  `natural::Portfolio`'s total. Where `aggregate`'s bisection cannot
  bracket a root, prospicio answers: 0 when the VaR is at or below the
  mean, 1 when it is the largest value (every `t` above the last start
  qualifies, and scipy's bisection returns the endpoint).

### Decisions for `Severity`

- `stop_loss` is computed directly, not as `mean() - lev(d)`: in the tail
  that difference cancels (Lognormal(0, 1) at d = 1135 keeps ~6 digits
  against ~14 for the direct form). `layer(l, a)` defaults to
  `stop_loss(a) - stop_loss(a + l)` for the same reason.
- `lev(d)` for `d` at or below the lower end of the support is `d`, and
  `lev(inf)` is the mean. The lower end is zero or above for every family,
  so `lev(d) = d` for `d <= 0` there.
- **A severity may start below zero in three ways only (#1340, decided
  2026-12-09; the third with #1338):** an `Affine` with a negative shift
  over a severity that is
  not negative (a lognormal or a gamma with three parameters, whose
  skewness at a given coefficient of variation is lower than the
  two-parameter family's), and the generalised Pareto from a negative
  location, which `Gpd::shifted` already took; a `Mixture` may hold either.
  A `Kappa` whose parameters put its finite lower end below zero is the
  third, under the same rule, and one without a lower end, or with a shape
  above 1, is not a severity ("What exists" above).
  Of the three options of the issue this is the first: the shift is
  allowed, and it is refused only where a method needs a loss that is not
  negative. `Distribution::lower_bound()` gives the lower end of the
  support (`quantile(0)`, which the quadratures already read as that; zero
  for a `Custom` severity unless a continuous law supplies its own lower
  end, in either case without a call to its functions; for policy
  limits the lowest limit with a weight when it lies below the base
  severity's lower end, where `quantile(0)` still gives the base's: a
  Pareto from 100 under limits of 50 and 1000 starts at 50, and shifted by
  -80 it starts at -30 and is refused; the default third layer moment and
  the shape statistics, which read the sign of `quantile(0)`, ask the
  lower bound as well, since that shifted loss has a `quantile(0)` of
  20), and
  `Distribution::require_non_negative(name)` is the one check of everything
  that needs a loss from zero up. Its error names the argument and gives
  the lower end: "invalid parameter severity = -100: needs a loss that is
  not negative, and this distribution starts at the value given". Both are
  provided methods of the trait, since the functions that check are generic
  over `Severity` or `Distribution` and not over `SeverityDist`.
  - **Of the loss as it is:** the mean, the variance, the raw third and
    fourth moments, the distribution function, the quantile, the draws, and
    `lev` and `stop_loss` at any argument:
    `lev(l) = shift + scale · lev_X((l − shift) / scale)`, which is `l` at
    or below the lower end, and `stop_loss(r) = scale · stop_loss_X((r −
    shift) / scale)` from the inner tail, so `lev(l) + stop_loss(l)` is the
    mean at any `l` and the default `tvar` holds where the quantile is
    negative. The skewness and the excess kurtosis of an `Affine` are its
    inner severity's, and those of a generalised Pareto from a negative
    location are those of the same law from zero.
  - **A layer attaches at zero or above.** An `Affine` has always read a
    negative attachment as zero, and so do the generalised Pareto, whose
    layer from zero already paid the positive part of a loss from a
    negative location, and the families with closed limited moments
    (`layer(inf, -1)` of a Tweedie is its mean; both are pinned in
    `validation/tests/distributions_tweedie_layer_boundaries.rs`). An
    `Affine` with a negative shift keeps that reading and makes no other:
    `layer`, `layer_second_moment`, `layer_third_moment` and
    `layer_variance` at an attachment `a >= 0` are exact
    (`layer(l, a) = lev(a + l) − lev(a)`, with `lev(0)` negative), and at
    `a < 0` they are the layer from zero. The relation
    `layer(l, a) = stop_loss(a) − stop_loss(a + l)` therefore holds for
    `a >= 0`. The alternative, a layer from any attachment down to the
    lower end, was not taken: it would change what an `Affine` returns for
    a negative attachment at a shift that is not negative, or make the
    rule depend on the sign of the lower end; a mixture of components with
    different lower ends would need new formulas for its second and third
    layer moments; and the default `layer_third_moment` would change. A
    negative attachment is not read the same way by every family, which
    this item found and left: the lognormal, a `SizeOfLoss`, a cdf-only
    `Custom` severity, a `Grid` and an `Ogive` take `layer` as
    `stop_loss(a) − stop_loss(a + l)` from the attachment given (a
    lognormal's `layer(inf, -1)` is its mean plus 1), the first three with
    a second moment that reads it as zero, and a `Mixture` sums whatever
    its components return. At a shift that is not negative
    nothing changed: the values of `10 L + 20` and `0.5 G + 800` are those
    of the commit before, bit for bit where they were compared.
  - **The precedent was brought to the same rule.** The generalised
    Pareto from a negative location had `lev(l) = ∫_0^l S`, the limited
    value of the positive part, beside `stop_loss(r) = mean − r` for
    `r <= 0`, so `lev + stop_loss` was not the mean (a unit exponential
    from -1: `lev(1) + stop_loss(1) = e⁻¹`, and the mean is 0). Its `lev`
    and `stop_loss` are now of the loss as it is; its layers are unchanged.
  - **Refused, with the error above:** `PolicyLimits::new` over a base
    that can be negative (its limited values are taken from zero, so the
    limited value at a negative limit would be the limit itself);
    `Truncated::new` over an inner severity that can be negative, which is
    a rule and not a finding of wrong numbers: a truncation is of a loss
    from zero up (its window starts at zero or above), and its methods were
    not checked over a loss that can be negative, so the issue's third
    option, a shifted family through a truncation at zero, is not offered;
    `Affine::new` over an inner severity that
    can be negative (its layers take the inner survival as 1 below the
    shift; one `Affine` takes the whole shift), which also refuses an
    `Affine` over a generalised Pareto from a negative location, built
    before with wrong layers; `Grid::local_moment`, `Grid::rounding` and
    `Grid::lower` (the grid starts at zero, and the mass below it went to
    its first point without a word), through which Panjer's recursion, the
    FFT and the ruin functions take their severity; `tail_moments` at a
    negative threshold; and the entry points of `prospicio-aggregate` and
    `prospicio-pricing` that read a loss from zero (`aggregate.md`; the
    list is `knowledge/findings/negative-severity-entry-points.md`). A
    negative shift that leaves the support at or above zero (a Pareto from
    150 less 100) is an ordinary loss and is refused nowhere.
  - **Saved documents.** The readers build through the constructors, so a
    document that holds `truncated`, `policy_limits` or `affine` over a
    `generalized_pareto` with a negative location is now refused when
    read, with the same error. The constructors of the commit before had
    no such check (read in the code, not run), so a build before this one
    could write such a document. The generalised Pareto from a negative
    location itself reads back as before.
  - **NaN, not a wrong number:** the skewness and the excess kurtosis of a
    mixture that holds a component which can be negative, since the route
    by the moments above the lower end reads layer moments from there.
  - **Out of scope:** estimating the shift (`fit_targets_wrapped` takes a
    fixed negative shift, below), a mean or a quantile target at or below
    zero in that fit (the targets stay positive, below), a layer from a
    negative attachment, and a truncation, policy limits or a grid of a
    loss that can be negative. `prospicio-reserving` is not covered: its
    functions that take a severity (`excess::layer_share`,
    `excess::layer_at_shift`, the scale-shift excess patterns and
    `ExcessPrior::from_severity`) have no check, and `layer_share` of a
    lognormal shifted by -100 on the unlimited layer from zero returns
    1.07, the positive part over the signed mean; that guard is the
    Reserving lane's to add.
    The raw third and fourth moments of an `Affine` sum terms of both signs
    under a negative shift and lose digits when the shift is large against
    the standard deviation; the shape statistics do not read them.

### Decisions for `Sampled`

- **The draws are the distribution.** Every `Distribution` method describes
  the empirical distribution: `variance` divides by `n`, `quantile` inverts
  the empirical distribution function (R `type = 1`, NumPy
  `inverted_cdf`), and `sample` resamples with replacement. This keeps
  `quantile` consistent with the trait's "smallest `x` with
  `cdf(x) >= p`" contract. Interpolated quantiles, if a parity target
  needs them, are a separate function, not a different `quantile`.
- **TVaR** is `(1 / (1 - p)) * integral from p to 1 of VaR(u) du`, with the
  atom at the VaR split fractionally. It is coherent and continuous in
  `p`. When `p * n` is a whole number it is the mean of the largest
  `n * (1 - p)` draws (the draw at the VaR gets no weight).
- **Whole-years conventions (#582).** Many catastrophe pricing teams read
  VaR as the `k`-th worst of `N` simulated years and TVaR as the mean of the
  `k` worst, `k = max(1, floor((1 - p) N))`. These are `method`s, not new
  defaults: `QuantileMethod::KthLargest` (`risk::var_kth_largest_sorted`)
  and `TvarMethod::WholeYears` (`risk::tvar_whole_years_sorted`), Python
  and R `"kth_largest"` and `"whole_years"`. The `k`-th largest is the
  upper quantile `inf {x : F(x) > p}`, one order statistic above the
  default unless both are the largest draw; the whole years' TVaR equals
  the exact one when `(1 - p) N` is whole and is no smaller otherwise. `k`
  is found as `n - rank(n, p)`, the same comparison as the default VaR, so
  `1 - p`'s rounding cannot lose a year (`1 - 0.9` times 10 is just below 1).
- **Simulation order is kept.** `draws()` returns draws in simulation order
  so marginals from one `PredictiveDistribution` can be paired row by row;
  a sorted copy is stored alongside for quantiles (2 × 8 bytes per draw).
- **No weights** (open question 3): a `WeightedSampled` joins when
  importance sampling does (v1.x).

### Third moments

`Severity::third_moment() -> Option<f64>` is the raw moment `E[X^3]`, for
compound moments to third order and the skewness (`aggregate.md`).
Decided 2026-10-12:

- **A closed form or nothing.** The default is `None`; a family with a
  closed form overrides it, and a divergent moment is `Some(∞)` (Pareto
  `α ≤ 3`, Burr `αγ ≤ 3`, loglogistic `β ≤ 3`, inverse gamma `α ≤ 3`, GPD
  `ξ ≥ 1/3`). No numerical default: on a heavy tail an integral returns a
  finite wrong number, where `None` makes the caller fail clearly.
- **Families:** gamma, lognormal, Weibull, loglogistic, inverse gamma,
  Burr, scaled beta, Kumaraswamy, inverse Gaussian, Pareto (truncated or not), GPD,
  kappa (from its mean, standard deviation and skewness),
  Tweedie (from its cumulants), `Grid` (`Σ x³ p`) and `Mixture` (the
  weighted sum, `None` if a component has none). A `Custom` with supplied
  statistics uses the mean, variance and skewness (#1369). A cdf-only
  `Custom`, `PiecewisePareto` and `LogAffinePareto` give `None`. `Truncated`
  and `PolicyLimits` integrate since #1339 (next section).
- **Counts:** `Counting::third_moment() -> f64`, by default the sum of
  `k³ P(N = k)` until the probabilities past the mean run out; Poisson,
  negative binomial and binomial from their cumulants, a zero-modified
  count by scaling its base's. `Counting::third_cumulant()`, the third
  central moment, defaults to converting the raw moment and has closed
  forms for the Poisson (`λ`), negative binomial and binomial: the
  conversion cancels at large means (six digits at a Poisson mean of
  1,000), and compound skewness needs the cumulant.
- **Forwarding:** `Box`, `SeverityDist` (so `Dist` reaches every family),
  `CountDist`, `Mixture` and the bindings' count wrappers pass both
  through.
- In the bindings through the compound moments: Python
  `compound_moments`, R `compound_moments()`.

### Fourth moments, skewness and excess kurtosis

Done (#1339): any severity reports a skewness and an excess kurtosis
(`Dist::skewness()` and `Dist::excess_kurtosis()`, also on `SeverityDist`),
from one private module, `prospicio_prob::shape`, which the fits to target
statistics use too.

- **A fourth raw moment beside the third.**
  `Severity::fourth_moment() -> Option<f64>` follows `third_moment`: `None`
  by default, a closed form where the family has one at little cost, and
  `Some(∞)` where it diverges. Closed: lognormal (`exp(4μ + 8σ²)`), gamma,
  exponential, Weibull, Burr, loglogistic and Kumaraswamy (their raw moment at 4),
  `Affine` (from the inner raw moments), `Mixture` (by weights) and
  `Grid` and `SizeOfLoss` (`Σ x⁴ p`), and the kappa (from its mean,
  standard deviation, skewness and excess kurtosis). The inverse gamma, the Pareto
  (truncated or not) and the GPD have it too, so that their existence
  conditions (`α ≤ 4`, `ξ ≥ 1/4`) are the family's own and not a
  quadrature's. Forwarded by `Box` and `SeverityDist`; `SeverityDist` now
  forwards `layer_third_moment` and `tvar` as well, which it had left to
  the trait's defaults, so an override (the exponential's closed layer
  third moment) is no longer lost behind a `Dist`.
- **`Truncated` and `PolicyLimits` have a third and a fourth moment**, so
  the decision of 2026-10-12 above ("a closed form or nothing") now has
  these two exceptions, which integrate. `PolicyLimits` sums the base
  severity's limited moments by weight, as its first two moments do
  (`layer_third_moment` is overridden the same way); the limited fourth
  moment is the base's closed fourth moment under an infinite limit and
  `4 ∫ x³ S(x) dx` otherwise. `Truncated` leaves the inner moment on the window `(0, ∞)`,
  and otherwise takes `Σ C(k, i) lower^(k-i) E[Y^i]` with `Y = X - lower`,
  a sum of terms that are not negative, the moments of `Y` above the
  second by quadrature of its own survival function in distance from
  `lower`. The inner layer moments less the rectangle under `S(upper)`
  were not used: they cancel on a window far from zero. An infinite moment
  is infinite: the inner severity's own condition passes through a window
  that is open above and through a band with no limit, and a finite bound
  gives every moment. `compound_moments` (Aggregate lane) therefore takes
  a truncated or a capped severity, which it refused for want of a third
  moment. An `Affine` whose inner third or fourth moment is infinite
  returns infinity (with a zero shift the lower moments enter with a
  factor of zero, and zero times an infinite moment was NaN), and the
  truncated Pareto's third and fourth moments write the difference of the
  two powers as `t^(k-α) expm1((k - α) ln(T / t))`, which keeps its digits
  as `α` nears `k` (the difference kept six at `α = 4 + 1e-11`).
- **A quadrature is split where the survival function jumps or bends.**
  `Severity::breaks() -> Vec<f64>` lists the points inside the support at
  which `S` has a jump or a bend: the finite limits of a `PolicyLimits`
  (atoms), the band averages of a `SizeOfLoss` (atoms, one for each band
  with claims), the ends of a `Mixture`'s components, the thresholds of a
  `PiecewisePareto`, the boundaries of an `Ogive`, and, through a
  `Truncated`, an `Affine` or policy limits, the wrapped severity's own
  points and ends, mapped through the wrapper. It is empty by default and
  is forwarded by `Box` and `SeverityDist`. Every quadrature of a survival
  function for a moment (`layer_third_moment`, the limited fourth moment,
  the moments of a `Truncated`, the shape statistics) integrates piece by
  piece between these points and the two ends of the support
  (`quantile(0)` and `quantile(1)`), each piece with panels of its own
  scale. The reason is the adaptive rule: it accepts a panel when the
  8-point rule on the whole and on its two halves agree, and they agree on
  a panel with an atom beyond its outermost nodes. Lognormal losses above
  1000 under three limits had an excess kurtosis of 21.2459 for 21.1818,
  with a converged target fit 0.18 away from the true `meanlog`; a mixture
  of two Paretos from different thresholds, a window that opens below a
  Pareto's threshold and limits over a steep Pareto were wrong in the same
  way, by `1e-7` to `1e-2` in most cases. Passing the points as `cuts` to the panels was
  not enough, since a cut within a sixteenth of a panel's span from its
  edge is dropped there. The first two moments of a `Truncated` on a
  window narrower than its lower end, which are integrated from the median
  of the window, are split in the same way: an exponential with mean 40 in
  the window from 1000 to 1100, capped at 1061 for 30% of the policies,
  had a mean above 1000 that was off by `2.5e-4` and a variance off by
  `7.9e-4`. A range without such a point is one piece and is
  integrated as before, to the last bit. Not listed, and so integrated
  across: the steps of a `Grid` under another wrapper (thousands of
  pieces; the grid itself sums over its points), and whatever a `Custom`
  severity's survival function does. A `SizeOfLoss` was integrated across
  too until its band averages were listed: a truncation of a five-band
  table had a third moment `0.66%` low and a skewness of 1.539 for 1.577.
  An `Affine` without its inner points was `6e-6` off in the layer third
  moment of two Paretos mixed from different thresholds, and an `Ogive`
  with a band that is nearly an atom `1.2e-4` off in a limited third
  moment.
- **Two routes to the shape statistics.** The body families (lognormal,
  gamma, Weibull, exponential, Burr with the Lomax, loglogistic) keep the
  closed forms and the rounding bound that `fit_targets` had: the code
  moved to `shape` unchanged, and `TargetFit::statistic` and
  `Dist::skewness` agree bit for bit, NaN included. An `Affine` returns
  the statistics of the severity it scales and shifts, which are free of
  location and scale, so it is exact at any shift, negative ones included
  (#1340); a generalised Pareto from a negative location returns those of
  the same law from zero. A `Kappa` returns its own, from a quadrature of
  its quantile function or from its closed raw moments, whatever its lower
  end (#1338). A `Grid`, a
  `SizeOfLoss` and a `Sampled` sum the powers of the distance to the mean
  over their points. Every other severity goes by the first four moments
  of `Y = X - a`, with `a` the lower end of the support: `quantile(0)`
  (for a `Truncated`, the larger of the window's lower end and the inner
  severity's, since a window may open below it), checked in probability,
  `F` just below it being exactly zero, and zero when that fails, as under
  a policy limit below the base's lower end. A check in money
  (`E[(X - a)+] = E[X] - a` to `1e-9` of the mean) let through one policy
  in `10^10` with a limit of 1 under losses near 1000, which moves the
  excess kurtosis by 2. `E[Y]` and `E[Y²]` are the
  severity's own layer moments above `a`, `E[Y³]` and `E[Y⁴]` the closed
  raw moments when `a = 0` and the family has them, and a quadrature of
  the survival function otherwise. Taking the moments about the lower end
  and not about zero is what keeps a truncation to a window far from zero,
  or a Pareto with a high threshold, from cancelling.
- **NaN, not a wrong number, on this route too.** The central moments
  come from the same function as the body families', with the moments'
  relative error taken as `1e-11` (the quadrature halves its panels until
  two levels agree to `1e-12`, and the unit tests find the third and
  fourth moments of capped and truncated exponentials within `1e-12` of
  their closed forms and hold those of the sampled profiles below to
  `1e-11`), plus twice the rounding error that the severity states for
  its survival function, `Severity::survival_rounding()`: zero by default,
  and for a `Truncated` four units in the last place times `S(lower) / p`,
  since its survival function is a difference of the inner one's values
  (a lognormal on a window `1e-5` wide at 1000 is NaN for that reason
  alone, and one on a window `0.01` wide is given). An `Affine`,
  `PolicyLimits`, a `Mixture` (the largest of its components'), `Box` and
  `SeverityDist` pass it on, and a window inside a window divides the
  inner one's by its own probability, so the allowance holds under any
  wrapper: read at the outermost `Truncated` alone, as it first was, a
  window `1e-6` wide as the one component of a mixture had an excess
  kurtosis `2.3e-5` off. It is counted twice, once for the values and
  once for the quadrature, which stops there (below).
  A statistic in which that may leave more
  than `1e-6` is NaN: a skewness when the coefficient of variation of `Y`
  is below about 4%, an excess kurtosis below about 11%. In the tests the
  route agrees to `1e-9` with the closed forms of exponentials capped at
  1.5, 4 and 30 means and truncated to three windows, of lognormal losses
  above 1000 under three limits (the wrappers in either order), of a
  Pareto under two to four limits, of two Paretos mixed from different
  thresholds and of a Pareto with index 10.5 in a window that opens below
  its threshold, with the lognormal's and the gamma's own through a window
  `(0, ∞)` and a single infinite limit, and with the Pareto's. Over 120
  profiles drawn at a fixed random number seed (lognormal losses above a
  threshold under one to four limits, a Pareto under one to four limits,
  two Paretos mixed) it agrees to `1e-7`, which is what those closed forms
  keep themselves, their central moments being taken about zero. An
  inverse Gaussian, whose skewness is
  `3 cv` and excess kurtosis `15 cv²`, is within `1e-6` or NaN from a
  coefficient of variation of 1 down to 1%; and the skewness of a
  truncated and capped lognormal is within four standard errors (about
  `4.4e-3`) of 4,000,000 draws at a fixed random number seed. Not covered by
  the bound: a survival function with a jump or a bend that the severity
  does not list in `breaks()`, which is a `Grid` under another wrapper
  and a `Custom` severity that has one.
- **The higher moments of a window stop at its rounding.** The
  quadratures of the survival function (`survival_moment`, behind
  `layer_third_moment`, the limited fourth moment and the moments of a
  `Truncated`) take `survival_rounding()` as the floor below which a
  panel is not halved, as the first two moments take `rounding()`
  (next). Without it a window with little of the probability above its
  lower end took every panel to its depth limit: one skewness and excess
  kurtosis of a lognormal with an `sdlog` of `1e4` on the window from
  1000 to 1100 took 150 ms and takes 0.3 ms, and on the window from 200
  to 5000 under a lognormal(16, 1.2), which ends in NaN, 450 ms and
  0.8 ms (release build, measured by hand). The floor is the stated
  error times the integral so far, which is the error's own size for a
  loss spread over the window; the third and fourth moments of the
  density `1 / x` on those two windows are within `1e-9` plus twice the
  rounding for windows holding `8e-6` to `8e-9` of the probability. The
  shape statistics also no longer read the closed raw moments of a loss
  that is bounded above and starts above zero, which they used only to
  test for infinity and which for a `Truncated` are quadratures
  themselves.
- **The first two moments of a `Truncated` know their rounding.** On a
  finite window that holds little of the inner probability, the mean and
  the variance integrate a distribution function that is a difference of
  two nearly equal values. Its error, `Truncated::rounding()` (crate
  private), is four units in the last place of those values (`F` for a
  window below the inner median, `S` above it, either across it), plus
  the smallest positive number for values that have underflowed, plus
  twice the same error of a window under it (a window from 1000 to
  1000.00000001 inside the window from 1000 to 1100 stated `2.8e-14` and
  had a standard deviation `2.8e-6` off), over the window's probability.
  A window below the inner median bisects every quantile on the
  distribution function, since its survival function there is a
  difference of two values near 1: the 90% quantile of a lognormal(7, 1.2)
  on the window up to 0.1 was `5e-4` off. The quadrature now takes that as its floor
  (`decaying_noisy`) and no longer halves every panel to its depth limit
  to resolve it: with a stated error of `1e-7` the same integral takes
  less than a fiftieth of the evaluations, and a lognormal with an `sdlog`
  of `1e4` to `3e7` on the window from 1000 to 1100 keeps the mean and the
  standard deviation of the density `1 / x` to that rounding. One
  evaluation there took 50 to 90 ms and takes about 0.1 ms (measured by
  hand).
- **Bindings.** Python: `skewness()` and `excess_kurtosis()` are methods
  of every distribution class that has `mean()` and `variance()` (the
  severities, `Grid` and `Sampled`). R: `skewness(dist)` and
  `excess_kurtosis(dist)` are plain functions, as `layer_third_moment()`
  is, and return `NA` where Rust returns NaN.

## Proposed trait layout

```text
Distribution                 every representation: moments, cdf, quantile, sample
├── Severity                 parametric + discretized: lev(limit), layer(limit, attach),
│                            stop_loss(d), excess_mean(d)
├── Discretize               parametric: to_grid(step, truncation, method) -> (Grid, DiscretizationReport)
└── Empirical                sampled: draws(), weights(), tvar/var on draws
```

Capabilities are separate traits so that "not exact here" is a compile-time
absence, not a runtime error. Example: `Sampled` does not implement
`Severity::lev` exactly, so it does not implement `Severity` at all; a caller
who wants an approximate LEV from draws calls `Empirical::mean_of(|x| x.min(l))`
and owns that choice.

## The three representations

| | Parametric | Discretized (`Grid`) | Sampled |
|---|---|---|---|
| Storage | parameters | step `h`, probabilities `p[0..n]` on `0, h, 2h, …`, tail mass beyond `n·h` | draws `x[0..n]`, optional weights |
| Exact | cdf, quantile, moments, LEV, limit/excess, scaling | convolution, layer, stop-loss, quantile on the grid | any statistic of the draws (as an estimate) |
| Converts to | Grid (`Discretize`), Sampled (`sample`) | Sampled | Grid (histogram) |
| Metadata | – | `step`, `truncation`, `method`, `tail_mass`, `mean_error` | `seed`, stream ids, `n` |

Discretization methods: rounding (mass dispersal), mean-preserving (local
moment matching), lower and upper bounds. The `DiscretizationReport` carries
the truncated tail mass and the mean difference against the source, so
aggregate results can state their discretization error (a v0.3 plan
requirement).

## Static vs dynamic dispatch

Recommendation: concrete structs plus a **closed enum** at the boundary.

```rust
pub enum Dist {
    Lognormal(Lognormal),
    Pareto(Pareto),
    // ... every native parametric family
    Grid(Grid),
    Sampled(Sampled),
    Custom(CustomDist), // Python/R callback: single-threaded, flagged slow
}
```

- Hot loops (FFT, Monte Carlo, towers) are generic over `D: Distribution`
  and monomorphize: no virtual calls per draw.
- Bindings, serialization and model outputs use `Dist`, so objects cross
  the Python/R boundary, pickle and serialize without trait objects.
- `Custom` is the single "slow path" door the plan describes; code that
  sees it runs single-threaded and records that in diagnostics.

Done: `prospicio_prob::Dist` with the twenty-three severity variants
(`Lognormal`, `Pareto`, `PiecewisePareto`, `LogAffinePareto`,
`GeneralizedPareto`, `Exponential`, `Gamma`, `Tweedie`, `Weibull`,
`Loglogistic`, `InverseGamma`, `InverseGaussian`, `Burr`, `Beta`,
`Kumaraswamy`, `Kappa`, `Grid`, `SizeOfLoss`, `Custom`, and `Truncated`, `Affine`,
`PolicyLimits` and `Mixture` each in an `Arc`) and `Sampled`. It implements `Distribution` by `match` (no
vtable), names its `family()`, and `as_severity()` gives the `Severity`
of every variant but `Sampled`, which has no exact layer moments (the
compile-time absence above becomes a `None` at the boundary), and of a
`Kappa` only where it is a severity: not of one whose support has no lower
end, which is a distribution on the whole line, nor of one with a shape
above 1 or with parameters outside the covered range (#1338). `From` each
family. `SeverityDist` is a `Dist` known to be a severity, so it is a
`Severity` by `match` too (`TryFrom<Dist>` hands a `Sampled`, or such a
`Kappa`, back). The
Python and R bindings read any distribution object into a `Dist`
(`extract_dist`, `dist_from_robj`) and every severity argument into a
`SeverityDist`, so a family added to `Dist` reaches every binding function
at once; a `Sampled` passed as a severity is refused with the reason.

Done: `prospicio_prob::Custom`, the slow path. The user gives a cdf and,
optionally, a quantile function (Python `distributions.Custom`, R
`custom_distribution()`); without one, quantiles invert the cdf by
bisection on a log scale (about a hundred calls). The mean, variance,
limited expected values, stop-loss and layer moments come from 8-point
Gauss–Legendre on eight pieces of each panel between the distribution's
own quantiles (0.01 … 1 − 1e-12), ignoring the mass above the
`1 − 1e-12` quantile. Construction evaluates the panels and both
moments, so a cdf that fails, leaves `[0, 1]`, decreases or never reaches
`1 − 1e-12` is reported there; a later failure makes that value NaN and
is kept in `error()` (`last_error`). `Custom` is a `Dist` variant and a
`Severity`, so it goes wherever a severity does. "Single-threaded" is
enforced by `Distribution::is_parallel_safe()` (true for every native
family; false for a `Custom` built with `parallel_safe = false`, which
both bindings use, and for a mixture holding one): `simulate_events` and
copula simulation (`PredictiveDistribution::simulate_with`) then run on
the calling thread, which for R is its main thread, the only one R may be
entered from. The draws are identical either way.

Done (#1369): Python's `distributions.from_scipy(frozen)` accepts one
scalar continuous law such as `scipy.stats.gengamma(2, 1.5, scale=2)`.
SciPy is imported on demand. The result is a single-threaded `Custom`.
Its cdf, survival function and quantile call `cdf`, `sf` and `ppf` on the
frozen law, with the original location, scale and support. A signed law
keeps its negative outcomes. Layers attach at zero or above and pay the
positive excess. A consumer requiring non-negative losses checks the
supplied lower endpoint, even if it is negative infinity. A signed grid
uses an explicit `zero_index` (#1368). Rounding reads the cdf at signed
midpoints. The local moment rule uses differences of limited means
below zero. An annual FFT can use a wider window with its own
`zero_index`. Passing `source=` with the adapted law checks the result
against its continuous moments, including the effect of clipping on
the claim grid. The upper endpoint is the law's actual bound.
Pickle rebuilds the adapter from the frozen law. Like any callback it has no JSON representation.

`Custom::from_continuous` takes the mean, variance, skewness and excess
kurtosis directly. This preserves a small variance at a large location
and provides raw moments three and four for compound and capped losses.
A divergent moment does not become a finite one at a quantile cutoff.
The adapter checks when inverse Weibull and generalized gamma moments
exist, even where SciPy continues the gamma function beyond that range.
It also checks the two tails of the t and Tukey lambda laws. For
`kappa4`, the existing `Kappa` supplies statistics that SciPy leaves
undefined. The sign matters for an infinite mean. A reflected Lévy
keeps its infinite negative part under a cap. For a Landau, only the
positive part diverges. To compute its limited mean, integrate the cdf
down from the smaller of the median and the cap and the survival
function from there up to the cap.
The circular `vonmises` has a cdf outside [0, 1]. Use `vonmises_line`. See the
[reference and examples](../../knowledge/references/scipy-severities.md).
For finite layers the first three moments integrate
`j u^(j-1) sf(attachment + u)` over the width, split at the support
endpoints and, when available, the lower `1e-12` quantile. The latter
puts a panel near the rise of a narrow distribution far above zero,
without cutting off either tail. Direct integration avoids subtracting
infinite expected excesses. Rounding uses only the cdf to find bucket
probabilities, which costs much less than integrating a limited mean
for each bucket.

Three native follow-ups are in the Probability lane. The GB2 covers
the beta prime, Burr III and Burr XII examples with one implementation
of limited moments, including the paralogistic subfamilies. Fréchet
covers the heavy-tailed maxima example and Gumbel its light-tailed
counterpart. Each has an example in aggregate 2.1.0's severity library.
The log-gamma name needs a parameter convention first. SciPy's
`loggamma` takes the logarithm of a gamma variate, whereas the
actuarial log-gamma has a gamma-distributed logarithm.

Done: saving and loading (`prospicio_prob::serial`). `Dist::to_json` writes a
versioned document (`format: "risk_rs.distribution"`, `format_version:
1`) with the family and the parameters its constructor takes, numbers
bit for bit (non-finite ones as `"NaN"`, `"inf"`, `"-inf"`, as the GLM
artifacts do); `Dist::from_json` rebuilds it through the same validated
constructor, so a document with out-of-range parameters is refused.
Every family round-trips to the identical document and bit-identical
moments and quantiles. A mixture is saved with its components, which
needs it built by `Mixture::from_dists` (it keeps the components as
`SeverityDist`s; the bindings now build mixtures this way); a mixture of
bare trait objects, and a `Custom` (a function in the caller's language),
are refused with the reason. Python `distributions.to_json(d)` /
`from_json(text)` (the loaded object has its family's class), R
`dist_to_json()` / `dist_from_json()`.

A new family is a new `family` string and not a new format version
(written down with #1337, which added `kumaraswamy`, keys `a`, `b` and
`scale`, at version 1; `policy_limits`, `affine`, `size_of_loss` and
`exponential` joined at version 1 the same way). A build from before the
family existed refuses its document with "unknown family", which is the
right failure: it cannot build the distribution, and every document an
older build wrote still reads. A format version is for a change that an
older build would not refuse: the reader ignores a key it does not know,
so a key added to an existing family would be dropped in silence, where
a new family is refused by name. The frozen file
`validation/reference/artifacts/distribution_v1_kumaraswamy.json` holds
the family at version 1 (`validation/tests/artifacts.rs`). `kappa`
(#1338; keys `xi`, `alpha`, `k` and `h`) joined under the same rule, with
`distribution_v1_kappa.json`.

Done: saving and loading a claim count (`prospicio_prob::count_serial`,
#1316). `CountDist::to_json` writes `format: "risk_rs.count_distribution"`,
`format_version: 1` (read with the same version check as the severity
document: missing, 0 and newer are refused) and a `family` with the
constructor's parameter names: `poisson` (`lambda`), `negative_binomial`
(`r`, `beta`), `binomial` (`n`, a JSON integer, `p`), `logarithmic` (`p`),
`zero_modified` (`p0`, and the base count's body under `base`),
`mixed_poisson` (`lambda`, `shift`, and `mixing`, an object holding the
mixing's `family` from `MixingFamily::NAMES`, one of `gamma`,
`inverse_gaussian`, `beta`, `sichel`, `sichel_skewness`, and its own
parameters `cv`, `max`, `shape` or `skewness`), `compound_poisson`
(`lambda`, and the secondary count's body under `secondary`) and `empirical`
(`probs`). Nested bodies carry no envelope, as `truncated` nests `inner`.
A document nests at most 127 levels of JSON, where `serde_json` stops
reading: each count on a chain of zero-modified and compound Poisson counts
takes one level, the outermost included, and a mixed Poisson count's
`mixing` or an empirical count's `probs` one more, so a chain of 127 counts
is saved when the innermost is a Poisson, negative binomial, binomial or
logarithmic count and one of 126 when it is a mixed Poisson or empirical
count. `to_json` returns a `Result` and refuses a longer chain, which the
constructors still build, rather than write a document `from_json` cannot
read.
`Mixing::sichel_gamma` and `Mixing::sichel_ig` build a `SichelSkewness`, so
they are saved as `sichel_skewness` with the skewness they computed. Every
object is rebuilt through its public validated constructor, so a document
with out-of-range parameters fails with the constructor's error. The reload
is exact: it is equal to the saved count, writes the same text again and
gives `pmf` bit for bit. Every constructor but one rebuilds from its
parameters alone; `EmpiricalCount::new` divides the probabilities by their
sum, which moves the last bit of values it normalised itself
(`[0.3, 0.3, 0.3, 0.1]` sum to `0.9999999999999999`), so the reader checks
the saved probabilities as `new` does and keeps them as written when their
sum is within rounding of 1 (`2 n ε` for `n` probabilities; what `new`
normalised sums to 1 within `(n - 1/2) ε`), in `EmpiricalCount::from_saved`,
crate-private. Probabilities whose sum is further from 1, within the
constructor's `1e-9`, are rescaled as `new` rescales them, so a hand-written
document loads as the count the constructor builds (a hand-written
`[0.3, 0.3, 0.3, 0.1]` cannot be told from a saved one and is kept). A key
the family does not use is ignored, in the envelope and in a nested body
(the severity reader does the same). Reading runs the constructors, so a
compound Poisson document with a mean in the millions takes as long to load
as `CompoundPoisson::new` takes to build its table.
Python `distributions.count_to_json(count)` and `count_from_json(text)`
(the loaded object is a `Poisson`, `NegativeBinomial` or `Binomial` for
those families and a `Count` for the rest; every family has a Python class,
and a `Count.bernoulli` reloads as a `Binomial` with one trial); a `Count`
pickles through the document, and one nested too deep to save raises
`ValueError` from `count_to_json` and from `pickle.dumps`. R
`count_to_json(count)` and `count_from_json(text)` (#1325) return the same
classes: a `poisson_count`, `negative_binomial_count` or `binomial_count`
for those families, rebuilt from the loaded count's parameters through the
class's constructor since these three classes take parameters and not a
pointer, and a `claim_count_dist` for the rest. A `bernoulli_count()`
reloads as a `binomial_count` and a `geometric_count()` as a
`negative_binomial_count`. A document whose own family is binomial and
whose `n` is 2^53 or more is refused by `binomial_count()`, which takes its
trials as a double and so whole numbers below 2^53 only (Python reads the
document). The limit is the class's and not the reader's: the same binomial
inside a zero-modified document is not rebuilt through the constructor, so
it loads as a `claim_count_dist` and is written back unchanged.

Done: fits to target statistics (`prospicio_prob::target_fit`, #1315).
`fit_targets(family, targets, start)` fits a body family to summary
figures when there are no losses: a target is a statistic (the mean, the
standard deviation, the coefficient of variation, the skewness, the
excess kurtosis or a quantile at a probability), a value and a weight,
and the fit minimises `sum of w ((fitted - target) / target)^2` with the
Nelder-Mead helper of `fit_lev_distance`. The error is relative, so a
zero target is refused, and so is a target set that leaves the scale open
(a coefficient of variation, a skewness and a kurtosis alone) or has fewer
targets with a positive weight than the family has parameters. The
skewness and the excess kurtosis are closed forms for the body families
(since #1339 in the private module `shape`, behind `Dist::skewness` and
`Dist::excess_kurtosis`, where #1315 had them private to the fit):
the lognormal's from `exp(sdlog^2) - 1`, the gamma's `2 / sqrt(shape)` and
`6 / shape`, and the other body families' from their raw moments; the
Pareto families, which need a
threshold, are refused. A candidate at which a targeted moment does not
exist (a Burr with `alpha * gamma <= 3` has no skewness) has no objective
and the search moves away from it. So does a candidate at which rounding
may leave an error above `1e-6` in a targeted statistic, which is then NaN
and not a wrong number: the raw moments of a Weibull, a Burr and a
loglogistic cancel in a central moment when the coefficient of variation
is small (below about 0.8% for the excess kurtosis, 0.1% for the skewness
and 0.002% for the standard deviation), and the log-gammas of a Burr or a
Lomax lose the digits of every moment when `alpha` is above about `1e8`.
The module bounds each statistic's rounding error from the sizes of the
terms it sums, so a search cannot run on to parameters where rounding
makes up a better fit. The search starts from the caller's start and then
from starts built from the targets (a mean guess and a coefficient of
variation guess, the latter also at half and at twice its value, with the
shape parameters lifted so that the highest targeted moment exists).
`converged` says that the simplex met its tolerance and not that the
targets are met: targets that no member of the family meets (a Lomax has a
coefficient of variation above 1) end near the edge of the parameters with
a large objective, sometimes giving up a target they could meet, since a
relative error flattens as a statistic tends to 0; a warning or a flag for
that is not part of #1315. A target with a weight of zero is reported with
a NaN fitted value where its statistic does not exist. The wrapped
families (truncated, shifted, capped), whose moments
have no closed form, were out of scope of #1315 and are the next
paragraph. Python `distributions.fit_targets`
returns a `TargetFit` with the fitted value and relative error of each
target. R `target_fit()` (#1325) takes the same targets, the quantiles as
two parallel vectors `probs` and `quantiles` (R has no dictionary keyed by
a number) with their weights in `quantile_weights` and the other weights in
a named vector, and returns a plain list as the other R fits do, with no
class and no print method: the distribution, the parameters, the objective,
`table` (a data frame with one row per target, Python's `rows`) and
`statistics` (the mean, standard deviation, coefficient of variation,
skewness and excess kurtosis of the fitted distribution, in place of
Python's `TargetFit.statistic`; a quantile of the fit is `quantile()` of
the distribution). A statistic that does not exist is `NA` in R, in
`statistics` and in the table.

Done: fits under fixed wrappers (#1339).
`fit_targets_wrapped(family, wrappers, targets, start)` fits a body family
that stands under a truncation to a window, a scale and a shift or policy
limits (`Wrapper::Truncated`, `Affine` and `PolicyLimits`, applied in the
order given): the targets are statistics of the wrapped loss, and the
fit estimates the family's parameters. `fit_targets` is the same function
with no wrappers and returns what it did, bit for bit. Decided:

- **The wrappers' terms are fixed, and only the family is fitted.** The
  caller gives the window, the limits and their weights, the scale and
  the shift. Estimating a wrapper's own term is not part of this: a
  truncation point is not identified by moments alone (the statistics of
  the loss in a window say little about where the window ends). A fixed
  shift may be negative since #1340 (`Wrapper::Affine { scale, shift }`
  builds through `Affine::new`): the family then stands on an origin below
  zero, and no other wrapper may follow it unless the support stays at or
  above zero, by the constructors' own refusals. Estimating the shift
  stays out of scope: with the shift free, a mean, a standard deviation
  and a skewness fix a three-parameter lognormal or gamma, which is a
  fit of its own with its own starts. The count rule and the scale rule
  are unchanged and count the family's parameters. A mean or a quantile
  target stays positive under a negative shift, as under any wrapper,
  though the wrapped loss may have a mean or a quantile at or below zero:
  the error is relative and the starts take logarithms of the targets, so
  such a target is an error before any fitting. Under a negative shift
  the rounding bound of a member's mean is taken at the mean above the
  shift (a mean of 5 left by a shift of -995 carries 200 times the
  relative error), and the cancellation of its variance at the
  coefficient of variation above the shift, which is the smaller. The
  bound of a lognormal and a gamma is zero, their closed forms not
  cancelling, and under a negative shift their mean cancels as any other:
  it is then taken as one unit in the last place times the same factor,
  for the mean and for the coefficient of variation, which divides by it.
  With a tolerance of `1e-6` either bound turns a statistic to NaN only
  where the shift leaves less than about one part in `10^9` of the mean.
- **Validation before any fitting.** Each wrapper is built by its own
  constructor, so its rules are `Truncated::new`'s, `Affine::new`'s and
  `PolicyLimits::new`'s. Since a constructor needs a severity, the
  wrappers are first built over a placeholder, a loglogistic with shape
  0.1, whose density is positive on the whole half line with power-law
  tails both ways: what fails there is the wrappers' own terms or their
  order (a window above an earlier cap or below an earlier shift), not a
  window that members of the family reach. During the search a candidate
  that gives a window no probability is not a fit.
- **Statistics of a candidate.** The mean, the standard deviation, the
  coefficient of variation and the quantiles are the wrapped
  distribution's own; the skewness and the excess kurtosis are
  `Dist::skewness` and `Dist::excess_kurtosis` of it, computed once per
  candidate (two quadratures under a truncation or policy limits, none
  under a scale and a shift alone). The rounding bound of the fitted
  member carries over to the wrapped moments, so a Lomax whose `alpha`
  runs past `1e8` has no statistic under a wrapper either, and the search
  cannot make up a fit there. Policy limits add a bound of their own to
  the standard deviation and the coefficient of variation, whatever the
  family: `PolicyLimits` takes its variance as `E[X²] - E[X]²` about
  zero, which loses `2 ε / cv²` with `cv` the capped loss's coefficient
  of variation, read at the limits themselves since a shift over them
  changes the outer one. A lognormal or a gamma, whose own bound is zero,
  under limits over a window of width 0.01 at 1000 had a standard
  deviation `6.4e-6` off, and `3.3e-3` off at a width of `1e-4`; both are
  now NaN (a coefficient of variation below about 0.002%). The variance
  of `PolicyLimits` itself is as it was, and is zero in the public API
  for such a window: taking it about the lower end of the base is left
  for later. A quantile target inside the atom of a
  policy limit does not move with the parameters and fixes nothing.
- **A window that keeps too few digits is no fit.** A candidate under
  which a truncation's `rounding()` is above `1e-7` (the window holds less
  than about `1e-8` of the probability on its side of the candidate's
  median) has no statistic, so it is infeasible, and the fit fails with
  the usual error when every start is one. The mean and the quantiles
  are refused with the rest, though a window that narrow fixes them by
  itself: they tell no member from another there, and giving them would
  send a search on them alone along the candidates this rule keeps it
  from. A window inside a window counts as the one window both leave.
  Without this and the floor
  above, the search under a narrow window ran along candidates that fit
  the targets nearly as well with almost no probability in the window (a
  lognormal with an `sdlog` of `3e7` under the window from 1000 to 1100),
  each a third of a second: that fit of a mean and a coefficient of
  variation took 216 s and takes 0.4 s, and a window of `1e-7` at 1000,
  which was stopped after ten minutes without a result, is refused at
  once. The window from
  1000 to 1001 takes about 6 s (2,300 candidates; all measured by hand in
  a test build). A fit to a skewness or an excess kurtosis under a
  truncation or policy limits costs two quadratures at every candidate: a
  Burr above 1000 under two limits, fitted to its mean, coefficient of
  variation and skewness from up to 18 starts, took 21 s. Under a
  truncation such a fit is as slow as the window is narrow. A lognormal
  fitted to the mean and the skewness of its truth takes 2.7 s under the
  window from 1000 to 2000 and 170 s under the one from 1000 to 1100,
  and to the mean, the skewness and the excess kurtosis under the window
  from 200 to 5000 it takes 1.4 s (release build, measured by hand; the
  three were reported at 13 s, 384 s and 310 s before the quadratures
  stopped at the window's rounding, on a machine under another load).
  What is left under the narrow window is the search and not
  the candidates: it went through about 500,000 of them at 0.3 ms each
  and returned a converged fit `3.6e-4` off in `sdlog` with an objective
  of `8e-22`, the skewness of a loss on a window a tenth as wide as its
  lower end hardly telling two members apart. On the piecewise Paretos
  tried by hand (eight, with indices from 0 to 2000 on pieces from 1
  wide) no moment moved without the thresholds in `breaks()`, so their
  list is asserted as a list.
- **Starts.** The built starts take the targets as the family's own,
  which is rough under a wrapper; under a truncation or policy limits the
  mean guess is also tried at 1.5 and at 3 times its value, since a cap or
  an upper bound lowers the mean. The caller's start comes first. In the
  tests a lognormal truncated to losses above 1000 and capped at 50,000 is
  recovered to `1e-5` from its mean, coefficient of variation and median,
  a gamma under `2 X + 100` from its mean, coefficient of variation and
  90th percentile, and a capped lognormal to `1e-6` from its mean,
  skewness and excess kurtosis. None of these needs the scaled starts, and
  no case was found that does: 120 fits of a mean and a coefficient of
  variation, tried by hand (ten members of six families under a cap, under
  an upper bound, and above a deductible with a cap, each placed at the
  5%, 20%, 40% and 70% points of the member), were recovered to `1e-5`
  with and without them. They stay as a precaution and no test depends on
  them.
- **The result.** `TargetFit::dist()` is the wrapped distribution,
  `inner()` the fitted member of the family, `wrappers()` the wrappers as
  given, and `parameters()` the family's. Python
  `fit_targets(..., wrappers=[...])` takes a list of dicts in application
  order, each with `"kind"` (`"truncated"`, `"affine"`, `"policy_limits"`)
  and that kind's terms under the Rust field names, and `TargetFit` gains
  `inner` and `wrappers`. R `target_fit(..., wrappers = list(...))` takes
  a list of named lists with the same names and returns `inner` and
  `wrappers` in its list.

## Sampling

Inverse transform by default: draws are a pure, monotone function of the
uniforms, so common random numbers and replaying a single simulation both
work. Families with a slow quantile may override `sample` with a faster
method, but must keep output a pure function of `(seed, stream)`,
document the change in the RNG stability log and give the family a new
sampler id in `provenance::SAMPLERS`, which results record as
`Provenance::samplers` (see `rng.md`); the stream scheme does not change.

`Gamma` does (2026-10-08): Marsaglia and Tsang (2000) with the
`U^(1/shape)` boost below shape 1, about one normal (by inverse
transform) and one uniform per draw at any shape, where its quantile is a
bisection on the incomplete gamma function whose series grows with the
shape (a draw took 3 µs at shape 1 and 375 µs at `1e6`). Its draws are no
longer monotone in one uniform; the aggregate simulations, the copulas'
marginals and the GLM families' simulated responses call `quantile`
themselves and are unaffected. The Student t and Clayton copulas already
drew their Gamma variables this way and now share the code
(`gamma::standard_gamma`), draw for draw.

## Parameterization

Each family's native parameters follow SciPy and R (actuar) naming, with
the mapping stated in the doc comment. Actuarial conveniences
(`from_mean_cv`, `from_mean_sd`) are constructors, never alternate storage.

## Distributions from a characteristic function (#779)

`aggregate` 2.1.0's `AggregateCHF` (the `chfagg` statement) computes a law
on a grid from its characteristic function `φ`, with no discretized
severity and no claim count. `prospicio_prob::chf` follows it.

**Built (first PR, untilted).** `chf::invert(law, options)` samples `φ` on
the FFT's frequency grid, times `sinc(t h / 2)`, and inverts it once, so
each bucket holds the law's probability within half a step of its point
(the rounding discretization). `ChfLaw` is a normal, gamma (an
exponential as shape 1), inverse Gaussian, Tweedie with `1 < p < 2` (its
atom at 0 taken out of `φ` and added back to its bucket), `scale * X +
shift` of one of them, or a user's `φ` on a given grid. `ChfOptions`
carries `aggregate`'s two rules: rule A sizes the window from the
Chernoff edges at mass `1 - bucket_sizing_p` (0.99999) beyond it, half on
each side, rounds the bucket up the ladder `{1, 2, 4, 5, 8} * 10^k` (a
power of two below 1), places 0 or the atom on a grid point, and walks the
bucket down the ladder when `|φ(π/h)|` is above `1e-6`; rule C takes a
given step. `ChfDistribution` holds the masses, a `ChfReport` (step, left
edge, truncation, the Chernoff bounds on the mass outside, total mass,
the law's mean and variance) and implements `Distribution`; `to_grid`
gives a `Grid` from 0. The kernel inverts along `Im s = θ` for the tilt
of the second PR. Python `invert_chf` and `ChfDistribution`, R
`invert_chf()`, `chf_distribution` and `chf_to_grid()`. Every step, left
edge, truncation, outside bound, moment, quantile and 2,837 masses of 11
grids match `aggregate` 2.1.0 (`validation/reference/chf_aggregate.csv`,
`validation/scripts/aggregate_chf.py`), the masses to `1e-13`.

**Built (second PR, tilting).** `Stable` holds an alpha-stable law in
Nolan's S1 form (its location read in S1 or S0), with its characteristic
function continued onto the upper half plane for `β = 1`, its tail
constants `A = (1 + β) C_α γ^α` and `B = (1 - β) C_α γ^α`, its density
bound `Γ(1 + 1/α) / (πγ)` and the tail series of Nolan's Thm. 3.10.
`ChfOptions::tilt` (`Tilt::Auto`, `Off` or `Fixed(τ)`) inverts a law
with one power tail along `Im s = θ`, `τ = θW` e-folds across the window:
the left edge is the support bound or the `1e-40` Chernoff edge, the
right edge `δ₁ + (A/ε)^(1/α)`, the bucket capped at `min(γ/10,
πγ/(52 ln 2)^(1/α))`, and the automatic `τ* = ½ ln(ρ / (ε κ))` balances
the damped wrap `ρ e^(-τ)` (`ρ` from the Hurwitz zeta) against the
amplified round-off `ε κ e^τ`. The mass beyond the window is left out and
reported, and `β = -1` is the reflection, its mass below the window added
to the first bucket. `ChfReport` gains the tilt on each side and the
modelled edge error. Python `Stable` and `invert_chf(tilt=)`, R
`stable_distribution()` and `invert_chf(tilt =)`. Eleven stable grids
(`α` 0.7, 1, 1.1, 1.5 and 1.8, both skews, S0, a fixed tilt, no tilt, a
given bucket and `|β| < 1` untilted) match `aggregate` 2.1.0
(`validation/reference/chf_tilt_aggregate.csv`,
`validation/scripts/aggregate_chf_tilt.py`, 2,991 values), every mass to
`1e-11` (round-off amplified by up to `e^14.6` at the heavy end) and the
tilts and edge errors to `1e-9`.

**Built (#780, first PR, the laws of Lévy processes).**
`prospicio_prob::levy` holds three laws light on both sides, each with
its characteristic function on the closed upper half plane, its cumulant
generating function and domain and its first three moments, as
`ChfLaw` variants: the normal inverse Gaussian `NIG(α, β, δ, μ)`
(Barndorff-Nielsen 1997; SciPy's `norminvgauss(a, b, loc, scale)` is `α =
a / scale`, `β = b / scale`), the variance gamma `VG(σ, ν, θ)` with a
location (Madan, Carr and Chang 1998; the Laplace law at `θ = 0`, `ν =
1`) and the CGMY tempered stable law with a location (Carr, Geman, Madan
and Yor 2002; `Y < 2`, not 0 or 1, `Γ(−Y)` by reflection). Python
`NormalInverseGaussian`, `VarianceGamma`, `TemperedStable`; R
`normal_inverse_gaussian_distribution()`, `variance_gamma_distribution()`,
`tempered_stable_distribution()`. Nine grids (two NIG, a VG with the
Laplace law and one whose slow decay walks the bucket down, CGMY at `Y`
0.5, 1.5, −0.5 and 1.8) match `aggregate` 2.1.0
(`validation/reference/chf_levy_aggregate.csv`,
`validation/scripts/aggregate_chf_levy.py`, 2,447 values) at the first
PR's tolerances. Like `Stable`, they are not yet `Distribution`s.

**Built (#780, second PR, the Tweedie at any power).**
`levy::TweediePower` is Jørgensen's exponential dispersion model in its
reproductive form (mean `μ`, dispersion `φ`, variance `φ μ^p`) at any `p`
outside `(0, 1]`: `K(s) = λ(κ(θ + s/λ) − κ(θ))` with `λ = 1/φ`, `θ = (α −
1) μ^(1−p)`, `α = (p − 2)/(p − 1)` and `κ(θ) = ((α − 1)/α) (θ/(α −
1))^α`, `−ln(−θ)` at `p = 2` (Jørgensen 1997, eq. 4.13): the normal at
`p = 0`, the extreme stable laws below it, the compound Poisson-gamma
with its atom for `1 < p < 2`, the gamma at 2, the inverse Gaussian at 3
and the positive extreme stable laws above 2, each tilted by its own `θ`
so both tails are light. `p = 1` (a lattice law) and `p = ∞` (a power
tail) are refused, as in `aggregate`. Python `TweediePower` (and
`TweediePower.from_mean_cv`), R `tweedie_power_distribution(power, mean,
dispersion)` or with `cv`. Ten grids from `p = −3` to `p = 5` match
`aggregate` 2.1.0 (`validation/reference/chf_tweedie_aggregate.csv`,
`validation/scripts/aggregate_chf_tweedie.py`, 2,720 values) at the first
PR's tolerances, the `1 < p < 2` grids to the bit of the compound form's.

**Built (#780, third PR, the two-sided stable split).** A stable law
with `|β| < 1` under the tilt is split as `aggregate` splits it
(`_two_sided_setup`, `_two_sided_masses`): `Stable::halves` gives `X₊ ~
S(α, 1, γ₊, δ₁)` and `X₋ ~ S(α, −1, γ₋, 0)`, `γ± = γ((1 ± β)/2)^(1/α)`;
each half is inverted on `2n` buckets tilted toward its light side (the
plus half with the bucket factor, the reflected minus half without, so it
is applied once), a normal of variance `σ²` moved from the wide half to
the narrow one when the narrow half's truncation is above round-off, the
two convolved linearly by FFT on `4n` points and cropped to the `n`
buckets, within the range where every entry is complete, that leave equal
mass below and above, the mass below added to the first bucket. The step
is capped at `min(γ/10, πγ/(104 ln 2)^(1/α))`; the report's tilt is the
pair `(τ₋, τ₊)` and its edge error the larger of the one-sided model on
each side of the whole law and the mass left out. Ten grids (`α` 0.8 to
1.8, `β` −0.9 to 0.99, a scale and location, S0, a fixed tilt and a given
step) match `aggregate` 2.1.0 (`validation/reference/chf_split_aggregate.csv`,
`validation/scripts/aggregate_chf_split.py`, 2,718 values), the masses to
`1e-10` and the edge error to `1e-7` relative. A symmetric law is left out
of the reference: its crop is a tie between two windows a bucket apart
that round-off decides.

**Built (#780, fourth PR, the stable algebra).** `Stable::add` (laws with
a common `α`: `γ^α` adds, `β` is the `γ^α`-weighted average, locations
add), `shift`, `scale_by` (any real `c ≠ 0`, with `−(2/π)βγc ln|c|` at
`α = 1`), `copies(t)` (`t @ X`, `φ^t`), `prob_above_loc` and
`from_compound_pareto` (the generalized central limit theorem: `γ^α = λ
θ^α Γ(1 − α) cos(πα/2)`, the compound's mean and right tail), as
`aggregate`'s `Stable` operators; Python `x + y`, `c * x`, `x + b`, `-x`,
`x - y`, `x / c`, `t @ x`, `Stable.copies`, `Stable.from_compound_pareto`,
R `stable_add()`, `stable_scale()`, `stable_copies()`,
`stable_from_compound_pareto()`. 330 values of 26 results match
`aggregate` 2.1.0 to `1e-13` (`validation/reference/stable_algebra_aggregate.csv`,
`validation/scripts/aggregate_stable_algebra.py`), and every operation's
characteristic function equals the operands' to `1e-13`.

**Built (the TVaR, for the Excel lane's `PRO.CAP.CHF`).** The user,
2026-11-20: Excel is a front end like Python and R, so a TVaR its function
needs is built here first. `ChfDistribution::tvar(p)` is `aggregate`'s
`AggregateCHF.tvar`, its `GridDistribution` kernel: `risk::tvar_weighted`
over the buckets of positive mass, their masses as inverted (not
renormalized, so mass the window misses counts for nothing, as
`quantile` reads them), the largest such point from the next-to-last
cumulative mass on. At `p = 1` it is that largest point, where
`aggregate` divides by `1 − p = 0` when round-off takes the masses' sum
past 1 before the last bucket. Python `ChfDistribution.tvar`, R
`TVaR()` on a `chf_distribution`. 84 values (twelve laws of every family,
`p` from 0 to 0.999) match `aggregate` 2.1.0 to `1e-9` relative, the
tilted stable laws to `1e-8` (the tilt's amplified round-off at the heavy
end over `1 − p`; at most 4e-9 seen)
(`validation/reference/chf_tvar_aggregate.csv`,
`validation/scripts/aggregate_chf_tvar.py`), and on a gamma it is the
tail mean of the quantiles to 1e-3 and the closed form to within a bucket.

**Proposed for the user's acceptance:**

- (a) *The engine lives in `prospicio-prob`*, not `prospicio-aggregate`,
  so that the laws of #780 can be `Distribution`s through it
  (`prospicio-prob` cannot depend on the aggregate crate); `rustfft` joins
  its dependencies (pure Rust, so the WASM build keeps it). Since #973 the
  transforms come through `prospicio_math::fft`: the two-sided laws'
  convolution is three real transforms on one plan, and the inversion
  keeps its complex inverse of the spectrum filled by Hermitian symmetry.
  A real inverse of the half spectrum (numpy's `irfft`) differs from it in
  the last bits, which a tilt multiplies by up to `e^{θx}`: enough to take
  a tilted stable law's outside mass past its 1e-9 parity with `aggregate`
  (`knowledge/findings/fft-aliasing-from-one-transform.md`).
- (b) *Tilting comes with the totally skewed stable law* (built in the
  second PR).
  `aggregate` tilts only a law with a power tail (its `tilt` is a
  `ValueError` on any other), and none of the first PR's laws has one; a
  light law barely wraps, and a tilt only amplifies its truncation ringing
  by `e^{θx}` (checked in the unit tests). The two-sided stable split and
  the other laws stay in #780.
- (c) *The masses are never renormalized*, as in `aggregate`; the
  `Distribution` statistics are those of the masses over their sum, the
  window's, and `cdf(x)` sums the masses at grid points at or below `x`
  (`aggregate`'s `cdf(kind='previous')`), `quantile(p)` the first grid
  point whose cumulative mass reaches `p`.
- (d) *Inversion windows and probability grids.* A `ChfDistribution`
  may start anywhere and keep unnormalized masses. A `Grid` must
  include zero on its lattice (#1368). The original `to_grid` conversion
  still rescales the sum to one and requires a nonnegative window.
- (e) *A user's `φ` needs `step` and `x_min`*, as `aggregate`'s `from_chf`
  does, and is called on the real line only, at the frequencies `-t_j`
  (`aggregate`'s convention); `x_min` without `step` is an error. Python
  passes a list of floats and reads back complex numbers, R a numeric
  vector and a complex vector; their errors come back as the message.
- (f) *Left out*: the DecL statement, `validation_df`, `sharpen`,
  `recommended_grid` and the pricing methods on the object (the masses go
  to the pricing functions through `to_grid`), and an Excel function (the
  Excel lane's, if wanted).
- (g) *`|β| < 1` under the tilt is split into its two totally skewed
  halves* (built in #780's third PR; until then it was an error); a fixed
  tilt on a law with no power tail is an error, as in `aggregate`.
- (m) *A given step above the split's limit is an error* (#937, the
  issue's proposed fix): the split moves a normal from the wide half to
  the narrow one, which the wide half can give up only while `(πγ/h)^α >=
  104 ln 2`, so `invert` refuses a given `step` above `πγ / (104 ln
  2)^(1/α)` and names that step. The automatic bucket is capped below it
  already. `aggregate` 2.1.0 does not check: at `α = 1.5`, `β = 0.5`,
  `bs = 0.5` on `2^10` buckets its masses sum to 21.2, as prospicio's did.
- (l) *The laws are `Distribution`s through the engine*: `invert(law,
  options)` returns a `ChfDistribution`, which implements `Distribution`
  (cdf, quantile, draws, moments of the masses), so `Stable`,
  `NormalInverseGaussian`, `VarianceGamma`, `TemperedStable` and
  `TweediePower` stay parameter types with closed forms (moments, the
  characteristic and cumulant generating functions) and no `Distribution`
  of their own, which would have to choose a grid; this closes #780.
- (k) *A tie in the crop is broken toward the lower window*: a symmetric
  law leaves two windows a bucket apart with gaps equal to round-off, and
  the first minimum is kept, as `numpy.argmin` keeps it, so the two
  engines can place such a law a bucket apart.
- (h) *`Stable` holds the parameters and the closed forms*; its
  distribution is `invert`'s grid (item (l)), and its algebra (sums,
  scaling) is built in #780's fourth PR.
- (i) *A stable law takes its own scale and location*:
  `ChfLaw::affine` refuses a stable base, since the S1 location of `cX +
  b` is not `c δ₁ + b` at `α = 1`.
- (j) *Python's `tilt=1` is one e-fold and `tilt=True` the automatic
  tilt* (a `bool` is read before a number), as in `aggregate`; R takes
  `TRUE`, `FALSE` or a number.

## Validation

Every family ships with SciPy (and, where it differs, actuar) parity rows
in `validation/reference/`, generated by a checked-in script, with
tolerances recorded per row.

Layer third moments integrate survival only up to the smaller of the layer
end and the severity's upper endpoint. For a uniform loss on [0, 1000],
a limit of one million gives the full third moment of 250 million.

Third moments match mpmath at 30 digits
(`validation/scripts/mpmath_third_moments.py`) to `1e-10`: 16 severities by
`3 ∫ x² S(x) dx`, independent of the closed forms (two truncated Paretos
and a GPD with a bounded support among them), five counts by an exact sum
(a Poisson mean of 1,000 included), and two Tweedies from the compound
Poisson–gamma. Unit tests check the divergent cases, the forwarding and the
default pmf sum (a gamma-mixed Poisson against its negative binomial).

## Open questions

All decided on 2026-10-01, following the recommendations:

1. ~~Enum vs trait objects~~: concrete structs plus a closed `Dist` enum at
   the boundary (bindings, serialization, model outputs); hot loops stay
   generic over `D: Distribution`. The enum is introduced with the second
   family.
2. ~~Grid origin~~: severity grids start at 0 for v0.3. Signed grids (net
   cash flow, P&L) wait until capital needs them.
3. ~~Weights on `Sampled`~~: decided, see "Decisions for `Sampled`".
4. ~~Frequency distributions~~: a separate `Counting` trait over integer
   support, exposing the (a, b, 0) / (a, b, 1) form Panjer needs.

### Signed grids (#1368)

A grid can reserve `zero_index` points below zero. Its coordinate at index
`j` is `(j - zero_index) * step`. Requiring zero on the lattice keeps a
zero-claim year representable even for a severity with a negative mean.
The usual constructors keep their zero origin and reject signed sources
as before. The explicit window constructors accept both signs. A point at
zero is an ordinary atom, with the same CDF and quantile rules as the other
points. Operations that require nonnegative losses still check support.
`ChfDistribution` remains useful for Fourier inversion on an arbitrary
window that need not contain zero.

The R discretization report appends `lower_tail_mass` after the seven
original fields. The fifth entry remains `source_mean`.

A discretization collects probability outside the window at the nearest
endpoint. Report the two tails separately. On a window from `a` to `b` the
local moment rule approximates the clipped variable `min(max(X,a),b)`.
The first mass is one minus the layer mean between the first two points
divided by the step. Each interior mass is the difference of adjacent
layer means divided by the step and the last is the last layer mean
divided by the step. Their first moment telescopes to the clipped mean.
Rounding uses midpoints instead, so it also works without finite moments.

For a fixed count, convolution adds the two origins. For a random count
the shift depends on the count. Place each signed lattice index in its
residue class modulo the transform length *before* evaluating the count
generating function. Read the negative indices from the high end of the
inverse transform. Compare successive buffer sizes for wrap-around and
collect left and right overflow at their respective output endpoints.
The forward Panjer recursion applies to nonnegative jumps and, by
reflection, nonpositive jumps. A law with jumps in both directions
requires the FFT.

A signed window must cover both severity tails and both compound tails.
Include zero and choose the number of steps on each side using their
own extents. Check the resulting mass and first three moments against
the original signed law. Use a nonzero scale for a near-zero mean or a
symmetric third central moment. A satisfactory mean alone can hide equal
truncation errors on opposite sides.
