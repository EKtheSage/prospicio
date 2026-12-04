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
  exactness limit from `λ ≈ 10²⁸` to about `10³⁰`.[^unit]

[^script]: `validation/scripts/tweedie_large_lambda.py`, run 2026-12-03 (`uv run`), parts 1 to 3.
[^unit]: `crates/prospicio-prob/src/tweedie.rs` unit tests, run 2026-12-03 in debug and release on Windows.
[^public]: `validation/tests/models_logistic_credibility_profile.rs`, run 2026-12-03 in release on Windows.
[^edges]: `validation/scripts/tweedie_extremes.py`, parts 1 and 2, run 2026-12-03 (`uv run`).
