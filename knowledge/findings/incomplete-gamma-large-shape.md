---
type: Finding
title: The regularised incomplete gamma function's power series needs about 9 sqrt(a) terms near x = a, so a fixed cap of 1e5 terms truncates it beyond shapes of about 1e8; Temme's uniform expansion above shape 1e4 matches arbitrary-precision sums
description: prospicio_math::special::gamma_inc stopped its series and continued fraction after 1e5 terms without a convergence check. At shape 2e12 it returned a truncated sum, so a Tweedie at power 1.5 and dispersion 1e-12 (gamma shapes near 2e12) had F(mean) = 0.386 against 0.5000000997 and a 95% interval holding 88.7%. Temme's expansion with seven Taylor-polynomial coefficients, used above shape 1e4, matches mpmath's series to 1e-14 (4 + z^2) relative out to 37 standard deviations, and the Tweedie at power 1.5 then matches a Fourier inversion of the difference of Poissons.
tags: [math, special-functions, incomplete-gamma, tweedie, numerics]
status: draft
verified: { by: process:ci, at: 2026-12-04T02:00:00Z }
generated: { by: claude-code/t3-worktree, at: 2026-12-04T02:00:00Z }
sources:
  - id: gamma
    resource: ../validation/scripts/gamma_large_shape.py
    title: Regularised incomplete gamma by mpmath's power series in arbitrary precision, shapes 2000 to 1e7
  - id: skellam
    resource: ../validation/scripts/tweedie_extremes.py
    title: The Tweedie at power 1.5 as a difference of Poissons, by Fourier inversion (part 3)
  - id: unit
    resource: ../crates/prospicio-math/src/special.rs
    title: gamma_inc_at_large_shapes_matches_an_arbitrary_precision_series (run in CI)
  - id: tweedie
    resource: ../crates/prospicio-prob/src/tweedie.rs
    title: power_15_meets_the_difference_of_poissons (run in CI)
---

# What was found

* **The cap.** Near `x = a` the terms of `P(a, x)`'s power series,
  `x^n / ((a+1) ... (a+n))`, fall like `exp(-n² / 2a)`, so reaching `1e-17`
  of the sum takes about `9 √a` terms, and Lentz's continued fraction for
  `Q` about as many. A cap of `10⁵` terms with no convergence check stops
  short beyond `a ≈ 10⁸` and returns the partial sum.[^unit]
* **Where it showed.** A Tweedie at power 1.5 has severity shape 1, so its
  conditional distributions are `Gamma(n, θ)` with `n` near `λ`. At mean 1,
  dispersion `10⁻¹²` (`λ = 2·10¹²`) the distribution function at the mean
  was 0.386 and the survival function 0.614; the true value is
  `(1 + e^(-2λ) I₀(2λ)) / 2 = 0.50000009973557`, and the 95% interval
  [0.9999986524, 1.0000019769] held 88.71%.[^skellam]
* **Temme's expansion.** `Q = ½ erfc(η √(a/2)) + e^(-aη²/2) / √(2πa) Σ c_k(η) a^(-k)`,
  `η²/2 = λ - 1 - ln λ`, `λ = x / a` (DLMF 8.12). The coefficients follow
  from `c_0 = 1/(λ - 1) - 1/η` and
  `c_k = c'_(k-1) / η + (-1)^k g_k / (λ - 1)`, `g_k` Stirling's
  coefficients; in exact rational arithmetic the pole at `η = 0` cancels
  at every order, which checks the `g_k`. Their Taylor series in `η`
  converge for `|η| < 2√π`. Above shape `10⁴` only `|η| < 0.39` matters
  (beyond, `aη²/2 > 760` and the tail is below the smallest double), where
  degree 31 leaves less than `10⁻¹⁶` and seven terms less than `10⁻²⁸`. A
  quadrature in mpmath was not a reliable oracle in the far tails; its own
  incomplete gamma fails to converge at large shapes, so the reference is
  the power series summed in arbitrary precision with enough working
  digits for `1 - P`.[^gamma]
* **Accuracy.** Against that reference at shapes 2000, 9999.5, 10000.5,
  `10⁵`, `10⁶` and `10⁷`, from 37 standard deviations below the mean to 37
  above: within `10⁻¹⁴ (4 + z²)` relative, the `z²` being the conditioning
  of `e^(-aη²/2)`; values below the smallest double are 0. At `a = 2·10¹²`,
  `P(a, a) - 1/2 = 1 / (3 √(2πa))` within `10⁻¹⁵`.[^gamma][^unit]
* **The Tweedie check.** With Erlang severities,
  `F(y) = P(M ≥ N)` for independent `M ~ Poisson(y / θ)` and
  `N ~ Poisson(λ)`, computed by Fourier inversion on the lattice,
  `F = ½ + p₀/2 + (1/2π) ∫₀^π Im φ(t) cot(t/2) dt`, with no gamma function.
  For `λ = 10⁴` to `2·10¹²` the Tweedie agrees within
  `10⁻¹³ + 4ε √(2λ)`, the rounding of `y / θ` against a spread of
  `√(2λ)` claims.[^skellam][^tweedie]

[^gamma]: `validation/scripts/gamma_large_shape.py`, run 2026-12-03 (`uv run`).
[^skellam]: `validation/scripts/tweedie_extremes.py`, part 3, run 2026-12-03 (`uv run`).
[^unit]: `crates/prospicio-math/src/special.rs` unit tests, run 2026-12-03 in debug on Windows.
[^tweedie]: `crates/prospicio-prob/src/tweedie.rs` unit tests, run 2026-12-03 in release on Windows.
