---
type: Finding
title: A Tweedie with power near 2 has a Poisson mean in the millions, where summing the Poisson-gamma mixture from one claim underflows; summing from the Poisson mode with saddle-point weights matches an independent sum to 1e-10
description: At mean 1, dispersion 1/20 and power 1.999999 the compound Poisson-gamma has lambda = 2e7 expected claims. prospicio_prob::Tweedie summed at most 1e7 terms from one claim, so its distribution and survival functions were both 0 and its quantile never ended. Sums from the Poisson mode with Loader's saddle-point weights give cdf(1) = 0.52974271847 and the 97.5% quantile 1.4835426568, within 1e-10 and 1e-9 of an independent windowed SciPy sum at powers 1.5 to 1.999999.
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

[^script]: `validation/scripts/tweedie_large_lambda.py`, run 2026-12-03 (`uv run`).
[^unit]: `crates/prospicio-prob/src/tweedie.rs` unit tests, run 2026-12-03 in debug and release on Windows.
[^public]: `validation/tests/models_logistic_credibility_profile.rs`, run 2026-12-03 in release on Windows.
