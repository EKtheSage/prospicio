---
type: Finding
title: A t or Clayton factor conditioned exactly on the year's rank keeps each reinsurer's probability of default and puts far more defaults in the worst years, if its gamma draws stay in logs
description: Panel::factor draws the t factor's chi-square mixing variable given the year's t score (Gamma((nu + 1) / 2)) and the Clayton frailty given the year's survival rank (Gamma(1 / theta + 1)), so each reinsurer keeps p and joint defaults follow the copula in closed form; gamma draws below shape 1 underflow to 0 for much of their mass and student_t_quantile loses its tails, so both are worked around; on 200,000 fixed years, Re A (p = 0.05, rho = 0.3) defaults in the worst 1% of years with probability 0.41 (Gaussian), 0.64 (t, 3 degrees of freedom) and 0.98 (Clayton, theta 2), and every check is within 2.26 standard errors of its closed form
tags: [reinsurance, credit-risk, reinsurer-default, copula, student-t, clayton, tail-dependence, wrong-way-risk, gamma, numerics, determinism]
status: stable
generated: { by: claude-code/local-session, at: 2026-11-30T22:00:00Z }
verified: { by: process:ci, at: 2026-11-30T22:00:00Z }
sources:
  - id: factor
    resource: ../crates/prospicio-aggregate/src/reinsurance/factor.rs
    title: prospicio_aggregate::DefaultFactor and the panel's tail draws
  - id: serial
    resource: ../crates/prospicio-aggregate/src/serial.rs
    title: the panel's JSON, its "factor" key and format versions
  - id: test
    resource: ../validation/tests/aggregate_reinsurer_default_tail.rs
    title: validation/tests/aggregate_reinsurer_default_tail.rs
  - id: design
    resource: ../docs/design/reinsurer-default.md
    title: docs/design/reinsurer-default.md, "Tail dependence" and decision (n)
---

# Finding

* Tying a tail copula to the year's loss needs the draw conditioned on the
  year's rank, not a fresh copula draw. For the t factor the year's score
  is `y = t_nu^{-1}(1 - U)`, and given `Z / sqrt(W) = y` the chi-square
  mixing variable is Gamma(`(nu + 1) / 2`, rate `(nu + y^2) / 2`); drawing
  it and then `Phi(sqrt(W) (t_nu^{-1}(p) - sqrt(rho) y) / sqrt(1 - rho))`
  averages to the conditional t, `t_{nu+1}((q - sqrt(rho) y) sqrt((nu + 1)
  / ((1 - rho)(nu + y^2))))`. For the Clayton factor the frailty given the
  copula's first variable `s = 1 - U` is `G s^theta` with `G`
  Gamma(`1 / theta + 1`, 1), and `exp(-G s^theta (p^{-theta} - 1))`
  averages to `dC(s, p) / ds`. Both keep `p` over the years and give the
  copula's joint default.[^factor]
* `prospicio_prob::Gamma` below shape 1 multiplies a draw at shape plus 1
  by `U^{1/shape}`, which underflows to exactly 0 for much of the mass:
  a payout's later periods draw Gamma(`1 / theta`) for the Clayton
  frailty, and at `theta = 200` a frailty of 0 would default every
  reinsurer whatever its `p`. Taking the boost in logs, `ln G + ln U /
  shape`, and writing the Clayton exponent as `ln G + theta (ln v - ln p)
  + ln(1 - p^theta)` (with `v` the rank's `s` or the boost's uniform)
  leaves one term that can be infinite, so the probability is 0 or 1 but
  never NaN, for `theta` from `f64::MIN_POSITIVE` to `f64::MAX`. At a
  huge `theta` the middle term must keep the sign of `v - p` however close
  they are: at `theta = f64::MAX`, `s = 0.125` and `p` one ulp above it,
  `ln s - ln p` rounded to 0 and gave 0.546 where the answer is 1, so
  within a factor 2 of `p` the panel takes `ln_1p((v - p) / p)`, `v - p`
  being exact there (Sterbenz's lemma).[^factor]
* `student_t_quantile` reflects through `1 - p`, so its relative error is
  about `eps / p` in the probability it returns: 3e-5 at `p = 1e-12`, 18% to
  67% at `1e-16`, and below that the same quantile as at `1.1e-16`.
  `student_t_cdf` keeps its lower tail, so within `1e-6` of either end the
  panel bisects on it. `student_t_cdf` itself drifts at very large degrees
  of freedom (about `1e-3` relative at `1e12`, where `nu / (nu + t^2)`
  rounds near 1), so above `1e10` the panel takes the normal's quantile.
  `y^2` overflows for small `nu` (quantiles reach `1e154` at `nu = 1e-3`),
  so `sqrt(W) y` is computed as `sqrt(2 G) y / hypot(sqrt(nu), y)`. Far
  below that the quantiles leave `f64`'s range altogether and the later
  periods' mixing variable underflows: at `nu = 1e-12`, `p = 0.01` and
  `rho = 0.3`, a reinsurer defaulted in 25% of the years in period 1 and
  84% by period 3, against 1% and 2.97%. `nu` must be at least 0.25 (tails
  four times heavier than the Cauchy's), where every quantile the panel
  takes, down to `2^-53` from either end, is below about `1e65` and reads
  back through `student_t_cdf` to 1e-9 relative, and a 3-period payout on
  20,000 tied years keeps `1 - (1 - p)^k` within 3 standard
  errors.[^factor] [^test]
* The Clayton copula has one parameter for the panel, so the reinsurers'
  correlations are unused under it (a panel with correlations 0 and 0.5
  draws the same bits); the t factor keeps one loading per reinsurer, and
  `rho = 0` stays independent default although the year still draws its
  mixing variable.[^factor]
* On 200,000 fixed gross losses (lognormal quantiles, year `i` has rank
  `i`) with reinsurers at `p` 0.05, 0.02 and 0.1 and `rho` 0.3, 0.6 and 0,
  each reinsurer's frequency of default, its frequency in the worst 1% of
  years and its mean credit loss, and the three pairs' joint default,
  under the Gaussian, a t with 3 degrees of freedom and a Clayton with
  `theta = 2`, are all within 2.26 standard errors of their closed forms
  (Gauss-Legendre over the rank interval with the library's quantiles; the
  bivariate t as an integral over the mixing variable of
  `bivariate_norm_cdf`; `C(p_r, p_s)`). In the worst 1% of years Re A
  defaults with closed-form probability 0.413 (Gaussian), 0.635 (t) and
  0.981 (Clayton). A four-period payout keeps `1 - (1 - p)^4` at `nu =
  0.5` and `theta = 200`, and the bits are the same on 1, 2, 3 and 8
  threads for every method; the file runs in about 9 s in a debug
  build.[^test]
* The Gaussian factor's lack of tail dependence is a joint
  extreme-quantile limit, not a fall back to the average: for `rho > 0` a
  reinsurer's conditional probability of default still tends to 1 as the
  year gets worse, but `P(Y_r < Phi^{-1}(q) | Y_0 < Phi^{-1}(q)) -> 0` as `q
  -> 0`, so at realistic `p` (0.05% to 1%) and `rho < 1` its defaults in
  the 1-in-100 or 1-in-200 years, and its joint defaults, are far rarer than
  under the t or Clayton (0.413 against 0.635 and 0.981 for Re A
  above).[^test]
* The panel's JSON writes `"factor"` only for a tail factor, at panel
  version 3 and tower version 13, with or without a set-off (a set-off
  alone is 2 and 12, a Gaussian panel 1 and 11), so a Gaussian panel's
  documents are unchanged byte for byte and every older reader refuses a
  tail factor by its version. serde_json sorts the keys, so a panel document with a
  factor starts `{"factor":`, not `{"format":`.[^serial]

[^factor]: crates/prospicio-aggregate/src/reinsurance/factor.rs, unit tests `the_t_draw_given_the_rank_averages_to_the_conditional_t`, `the_clayton_draw_given_the_rank_averages_to_the_copulas_derivative`, `extreme_factors_never_give_nan`, `t_quantiles_keep_their_tails`, `t_quantiles_stay_finite_at_the_smallest_df`, `a_huge_theta_keeps_which_side_of_p_the_rank_is`, `bad_factors_are_refused` and `clayton_ignores_the_correlations`.
[^serial]: crates/prospicio-aggregate/src/serial.rs, unit test `a_factor_round_trips_bit_for_bit_at_the_newer_versions`.
[^test]: validation/tests/aggregate_reinsurer_default_tail.rs, run 2026-11-30.
