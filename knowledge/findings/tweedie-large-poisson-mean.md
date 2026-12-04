---
type: Finding
title: A Tweedie with power near 2 has a Poisson mean up to 9e16, where summing the Poisson-gamma mixture claim by claim underflows or never ends; sums from the Poisson mode, then a power-of-two quadrature over real claim counts, match independent sums and the gamma limit
description: At mean 1, dispersion 1/20 the compound Poisson-gamma has lambda = 2e7 expected claims at power 1.999999 and 9e16 at the largest double below 2, where a floating-point claim count no longer moves by 1. Summing from one claim gave cdf = sf = 0; summing every count from the mode never ended at 9e16. Loader's weights from the mode, every count up to lambda = 1e6 and a trapezoidal rule over real counts above it, give values within 1e-10 of independent SciPy sums and of the gamma limit; lower quantiles near 1e-31 need a search in log y.
tags: [probability, tweedie, numerics, logistic-credibility]
status: draft
verified: { by: process:ci, at: 2026-12-03T18:00:00Z }
generated: { by: claude-code/t3-worktree, at: 2026-12-03T18:00:00Z }
sources:
  - id: script
    resource: ../validation/scripts/tweedie_large_lambda.py
    title: Independent windowed Poisson mixture of regularised gamma functions (SciPy), the reference values
  - id: unit
    resource: ../crates/prospicio-prob/src/tweedie.rs
    title: distribution_and_quantiles_hold_as_the_power_nears_2 and large_lambda_weights_and_the_atom (run in CI)
  - id: edges
    resource: ../validation/scripts/tweedie_extremes.py
    title: 60-digit sums of the density at subnormal totals and severity shapes near 1e9
  - id: public
    resource: ../validation/tests/models_logistic_credibility_profile.rs
    title: The Tweedie predictive interval near power 2 through LogisticCredibilityFit::predictive (run in CI)
---

# What was found

* **Where it fails.** The Tweedie with `1 < p < 2` is a Poisson number,
  mean `λ = μ^(2-p) / (φ (2-p))`, of gamma claims. As `p` nears 2 at fixed
  mean and dispersion `λ` grows like `1 / (φ (2 - p))`: 2·10⁷ at `μ = 1`,
  `φ = 0.05`, `p = 1.999999`. Summing the mixture from one claim upward,
  capped at 10⁷ terms, never reaches the mode, every weight underflows, and
  the distribution function, the survival function and the distribution
  function at 100 means are all 0; the quantile's bracket then doubles
  forever.[^unit]
* **What works.** Start at the Poisson mode and walk out both ways until a
  term falls below `10⁻¹⁷` of the running sum. Take the Poisson weights in
  Loader's saddle-point form `-½ ln(2πn) - stirlerr(n) - bd0(n, λ)`: the
  naive `n ln λ - λ - ln n!` loses about `10⁻⁹` to cancellation at
  `λ = 2·10⁷`. Sum the distribution and survival functions separately so the
  upper tail keeps its relative precision. Each value then costs about
  `O(√λ)` gamma evaluations (a few hundred thousand at `λ = 2·10⁷`), so a
  quantile wants a root finder that needs few evaluations (Illinois, about
  ten) rather than bisection (about fifty).[^unit]
* **How accurate.** Against an independent sum over every count within 40
  standard deviations of the mode (omitted Poisson mass below `10⁻¹⁸⁰`;
  equal to the sum over all counts at `p` = 1.5 and 1.9) at `p` = 1.5,
  1.9, 1.99, 1.999, 1.99999 and 1.999999, the distribution and survival
  functions agree within `10⁻¹⁰` and the 2.5%, 50% and 97.5% quantiles
  within `10⁻⁹` relative. At `p = 1.999999`: distribution function at 1
  0.52974271847, 2.5% quantile 0.6108259554, 97.5% quantile
  1.4835426568.[^script][^unit][^public]
* **The series density.** Its terms are log-concave in the claim count, so
  integer ternary search finds the peak in `O(log λ)` evaluations where a
  linear scan took `O(λ)`: a logistic credibility fit with the Tweedie at
  `p = 1.999999` went from minutes per row set to seconds.[^public]
* **At the largest double below 2.** At `p = 2 - 2⁻⁵²`, `λ = 9·10¹⁶`, above
  `2⁵³`, so `n + 1 == n` and a walk over every count never ends. The sum
  over the integers equals the integral over real `n` to about
  `exp(-2π² s²)` and the trapezoidal rule at step `h` has error about
  `exp(-2π² (s/h)²)` (Poisson summation), where `s = min(√λ, √(λ/(1+2α)))`
  is the scale over which the terms change; with `h` a power of two between
  `s/32` and `s/16` every grid point is exact and a call takes a few hundred
  terms. Up to `λ = 10⁶` every count is still summed; where both run they
  agree to `10⁻¹¹` relative. The mixture tends to `Gamma(λα, θ)` with an
  error of order `α` (`4.5·10⁻⁸` at `α = 10⁻⁶`), an independent check at
  `α ≤ 10⁻¹²`, met within `10⁻¹¹`.[^script][^unit]
* **The score's cancellation.** The density's derivative in `ln φ` is
  `λ + y/θ - (1+α) E[N | y]`; at `λ = 9·10¹⁶` that difference rounded to
  -16 against the true -0.04. Returned as the posterior excess
  `E[N | y] - λ`, from exact grid offsets, it keeps its precision.[^unit]
* **Tiny lower tails.** At mean 1, dispersion 20 and power 1.99999 the
  severity shape is `10⁻⁵` and the 2.5% quantile `1.0353·10⁻³¹`; a root
  search on `y` from a linear bracket stops near `10⁻¹⁶` (absolute
  tolerance), so it searches in `ln y`. `prospicio_math`'s `illinois`
  returns the midpoint of its bracket when the secant point stalls on an
  end, as when the distribution function rounds to `1e-16` above the
  target at the root: 6e-7 from the median at `p = 2 - 2⁻⁴⁵`. A bisection
  step there keeps the bracket closing.[^script][^unit]
* **Extreme densities.** The gamma density's Poisson mean `y / θ` depends
  on `y`: at mean 1, dispersion 20, power 1.99999 it is subnormal below
  `y ≈ 2·10⁻³⁰⁷` and 0 at `5·10⁻³²⁴`, which made the density NaN; taken
  through `ln y - ln θ` it is 675.11310087378 at `y = 10⁻³¹⁰` against a
  60-digit sum. With severity shapes near `10⁹` (power `1 + 10⁻⁹`,
  `λ ≈ 1100`) the terms' width is `10⁻³` claims, so the count rounded from
  the real peak can sit thousands below its neighbour in log and the sum
  overflowed to `+∞`; starting at the largest count and rescaling fixes
  it, within `10⁻⁷` of `-1.1·10⁵`, the rounding of `α`.[^edges]
* **What cannot be resolved.** Refusing parameters at construction broke
  inputs whose moments had always worked, with a reason that was not
  always true (mean 1, dispersion `10⁻¹⁷`, power `1 + 10⁻¹³` has
  `λ = 10¹⁷`, not `10²⁸`). They construct again; `Tweedie::unresolved`
  names the reason and the distribution functions are NaN there. Letting
  the grid step coarsen to `s / 3` (error `exp(-2π² 9)`) moves the
  exactness limit from `λ ≈ 10²⁸` to about `10³⁰`. The cap of ten million
  terms is a chosen computational budget, not an impossibility: at mean 1,
  dispersion `10⁻¹¹`, power `1 + 10⁻⁹` a window of ±12 Poisson standard
  deviations holds 7,589,469 counts and omits at most `1.08·10⁻³¹`, while
  the grid rule asks for `2.5·10⁷`. Construction still needs the derived
  gamma scale `θ = φ (p-1) μ^(p-1)` to be a positive finite double. The
  boundary values (`F(+∞) = 1`, empty layers 0, unlimited ground-up layer
  moments from the mean and variance) stay exact where the sums are not
  computed.[^unit]
* **Extreme scales and moments.** The Tweedie variance `φ μ^p` can be
  finite even when `μ^p` overflows or underflows. At `(μ, φ, p) =
  (1e-200, 1e150, 1.75)`, the variance and unlimited ground-up second
  moment both round to `1e-200`. For `(1e-100, 1e180, 1.5)`, the third
  moment is approximately `1.5e160`. Separating binary exponents keeps
  the intermediate factors in range. The same calculation gives gamma
  scale `2.4703282292062327e-174` at `(1e300, 2^-1074, 1.5)`.
  These cases are checked in `validation/tests/distributions_tweedie_layer_boundaries.rs`.
* **The density near power 1.** The density has a limit of its own,
  separate from `Tweedie::unresolved`. At mean 1, dispersion `10⁻¹⁸`, power
  `1 + 10⁻¹³` the gamma shapes at the peak reach `10³⁰`, and a change of
  `θ` in its last bit moves `y / θ` by about a standard deviation, so the
  double parameters do not determine the density: a 90-digit sum from those
  doubles gives 19.804327303741738 at `y = 1` (18.653034757244716 at
  dispersion `10⁻¹⁷`), where prospicio had returned -1621.8 (18.6516),
  because the peak search stopped after a number of steps proportional to
  `n` and fell back on Laplace's approximation. The density is now NaN
  there, checked by the rounding `4ε(|nα - y/θ| + 5√(nα))` of the centre
  term against `10⁻⁶ + 10⁻¹² |ln f|`; at power `1 + 10⁻⁷`, dispersion
  `10⁻⁹` and at power `1 + 10⁻¹³`, dispersion 0.5 it matches the sums to
  within that, its gamma terms carrying the fused multiply-add remainders
  of `nα` and `y / θ`.[^edges]
* **The dispersion score near power 1.** The GLM score in `ln φ` is the
  posterior mean of `(λ - n) + (y/θ - nα)`. Formed as
  `y/θ - αλ - (1 + α)(E[N | y] - λ)` it multiplies the rounding of the
  claim excess by `1 + α`, up to `4.5·10¹⁵` at power `1 + 2⁻⁵²`: at mean 1,
  dispersion 0.7, `y = 3.5` it gave 4 against 2.8571428571428576 from a
  90-digit sum. `Tweedie::ln_pdf_with_dispersion_score` forms it about the
  series' central count `c`, as `(y/θ - cα) + (λ - c) - (1 + α) E[N - c | y]`,
  where one count carries the posterior and `E[N - c | y]` is near 0. The
  rounding of `α = (2-p)/(p-1)` and of `θ` also moves `y/θ - nα` by about
  `ε nα` (`2·10⁻³` at `α = 10¹³`, against an exact-parameter score of
  -0.829 at mean 2.5, dispersion 0.3, power `1 + 10⁻¹²`), and where the
  posterior spans several counts the weights shift with it, so the
  remainders (`2 - p` and `p - 1` are exact; quotient and products by fused
  multiply-add, `μ^(p-1)` through `expm1`) go into the density's terms as
  well as the score: correcting the score alone gave 4.60 against 4.50 at
  power `1 + 10⁻⁷`. It then matches the sums at the exact parameters to
  `10⁻¹⁴` relative at powers `1 + 2⁻⁵²` to 1.5, and to `10⁻⁸` at power
  `1 + 10⁻⁷`, dispersion `10⁻⁹`, where `(1 + α)` multiplies a mean over ten
  counts.[^unit] A subnormal `θ` is rounded far beyond `ε` (`1.6·10⁻¹³`
  relative at mean and dispersion `2⁻¹⁰²²`, power `1 + 2⁻⁵²`; `2·10⁻⁸` at
  `10⁻³⁰⁰`), which moved `y/θ ≈ 4.5·10¹⁵` by 707 and `4·10⁷`, so `y/θ` is
  taken at the exact parameters from `y`, `φ`, `p - 1` and `μ^-(p-1)` with a
  double-double significand, not from the stored `θ`; the score then
  matches the sums to `10⁻¹³` (1.3964185322086123, 691.77552789826684).
  The same product rounds `θ` and `λ` once near the subnormal range, ties
  to even. The rounding errors of `ln_1p` and `expm1` can put the computed
  value on either side of an exact midpoint (at dispersion `2⁻¹⁰⁷⁴`, power
  1.5, mean 225, `θ = 7.5` smallest subnormals rounded to 7 instead of 8),
  so the significand carries an error bound, and a value within it of a
  midpoint is decided exactly: with every power a multiple of `1/s`, `s` up
  to 64, product and midpoint raised to the power `s` are compared as
  integers. In the normal range the bound (about `2ε`) exceeds half a unit
  in the last place, so more than one midpoint can be in reach (mean
  `f64::from_bits(0x49384f03e93ff9f5)`, dispersion 9 smallest subnormals,
  power 1.515625: scale bits `…fe6` from the cell's own midpoint, exact
  `…fe7`); the double is found by walking from the estimate while the
  exact product lies beyond a neighbouring midpoint. At a power of two,
  the gap to the preceding double can be half the gap to the next one.
  Rounding both ends of the error interval accounts for that change and
  for the transition from the largest finite double to infinity.
  The public variance regression compares six cases at these boundaries
  with exact squared midpoints for power 1.5. A product with
  exponent below -1076 is zero. 104 adjacent-mean cases from exact
  rational arithmetic, ten normal-range ties `(k²)^1.5 = k³` and 90
  held-out scales and variances (walk started up to six doubles away)
  agree.[^unit]
  The score is ill-conditioned there in its inputs: one unit
  in the last place of `y` moves it by about `ε y/θ` (0 and 5.71 either side
  of `y = 3.5` at power `1 + 2⁻⁵²`).[^edges]

[^script]: `validation/scripts/tweedie_large_lambda.py`, run 2026-12-03 (`uv run`), parts 1 to 3.
[^unit]: `crates/prospicio-prob/src/tweedie.rs` unit tests, run 2026-12-03 in debug and release on Windows.
[^public]: `validation/tests/models_logistic_credibility_profile.rs`, run 2026-12-03 in release on Windows.
[^edges]: `validation/scripts/tweedie_extremes.py`, parts 1, 2, 4 and 5, run 2026-12-03 (`uv run`).
