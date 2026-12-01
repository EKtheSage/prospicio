---
type: Finding
title: A fresh standard normal factor in each settlement period keeps a reinsurer's one-year probability of default over a long payout
description: Drawing each later settlement period's factor as a fresh standard normal from the year's own stream, after period 1's draws, keeps each reinsurer's one-year probability in every period it survives to (cumulative default 1 - (1 - p)^K), keeps the Vasicek correlation within a period, leaves the wrong-way risk in the year of the losses, and makes a one-period payout Panel::apply bit for bit; 200,000 fixed years agree with the conditional closed forms within 1.97 standard errors
tags: [reinsurance, credit-risk, reinsurer-default, payout-pattern, vasicek, quadrature, determinism]
status: stable
generated: { by: claude-code/local-session, at: 2026-11-30T12:00:00Z }
verified: { by: process:ci, at: 2026-11-30T12:00:00Z }
sources:
  - id: panel
    resource: ../crates/prospicio-aggregate/src/reinsurance/panel.rs
    title: prospicio_aggregate::Panel::apply_payout, by_reinsurer_payout and Payout
  - id: test
    resource: ../validation/tests/aggregate_reinsurer_default_payout.rs
    title: validation/tests/aggregate_reinsurer_default_payout.rs
  - id: design
    resource: ../docs/design/reinsurer-default.md
    title: docs/design/reinsurer-default.md, "Over a long payout" and decision (e)
---

# Finding

* Period 1 of a payout draws exactly as `Panel::apply` (the factor from
  the year's rank, `v_i`, then one uniform per reinsurer), and each later
  period appends to the same stream one uniform for a fresh factor
  `Z_k = -Phi^{-1}(u_k)` and one uniform per reinsurer, in default or
  not. Because `Z_k` is standard normal, `E[p_r(Z_k)] = p_r`, so a
  reinsurer first defaults in period `k` with probability
  `(1 - p)^{k-1} p` and is in default by period `K` with probability
  `1 - (1 - p)^K`, as `Panel::apply_term`'s years are, while two
  reinsurers defaulting in the same period keep the correlation
  `sqrt(rho_r rho_s)`. The wrong-way risk stays in period 1: given the
  year, `P(first default in k) = (1 - pbar_i) (1 - p)^{k-2} p` for
  `k >= 2`, with `pbar_i` period 1's probability averaged over the year's
  rank interval.[^panel]
* A one-period payout (every pattern `[1.0]`) draws nothing more and is
  `Panel::apply` and `Panel::by_reinsurer` bit for bit, provenance
  included, only if period 1's unpaid share is set to exactly 1 rather
  than summed from the pattern (a pattern such as `[0.1, 0.2, 0.7]` sums
  to 1 within an ulp, not exactly) and the exposure and the split over
  layers keep the one-year expression `s * x` for a period-1
  default.[^panel]
* The later periods' unpaid shares must be divided by the pattern's own
  sum: a pattern is accepted when it sums to 1 within 1e-9, and summed
  tails alone let `[0.0, 0.6, 0.4000000005]` owe `1.0000000005` of the
  ceded loss in period 2, so a 1e9 cession recovered `-0.5`. With tails
  and total both summed from the last period back, `1 = u_1 >= u_2 >= ...
  >= 0` holds in floating point, and a period after only zero shares owes
  exactly everything. The line's loss `s * x` is formed before the unpaid
  share multiplies it, since `(1e-200 * 1e-150) * 1e300` underflows to 0
  where `(1e-200 * 1e300) * 1e-150` is 1e-50.[^panel]
* Because period 1's draws are those of `by_reinsurer`, the payout's
  `default` less `by_reinsurer`'s at the same seed is exactly the
  defaults in the later periods, with no extra component. The joint
  default of two reinsurers in the later periods is
  `s (1 - (1 - p_a)^{K-1} - (1 - p_b)^{K-1} + s^{K-1})` with
  `s = 1 - p_a - p_b + Phi_2(q_a, q_b; sqrt(rho_a rho_b))`, since period 1's
  factor is standard normal over the years and the later factors are
  independent of it.[^test]
* On 200,000 fixed gross losses (lognormal quantiles, so year `i` has rank
  `i` and the only randomness is the default draws), two layers paid over
  two and four periods, collateral and recovery, the 15 checks (means and
  variances by reinsurer, means by layer, the panel's mean and variance,
  default by period 4, the wrong-way means by Gauss-Legendre quadrature
  over the rank interval, and the joint default in the later periods
  against `bivariate_norm_cdf`) fall within 1.97 standard errors at seeds
  2026 and 7, with the standard errors from the same conditional moments
  (the law of total variance over the fixed years). The bits are the same
  on 1, 2, 3 and 8 threads, and the file runs in about 0.5 s in a debug
  build.[^test]

[^panel]: crates/prospicio-aggregate/src/reinsurance/panel.rs, unit tests `one_period_is_apply_bit_for_bit`, `certain_default_is_in_period_one` (a four-period payout against `apply`, exactly) and `a_payout_draws_the_documented_stream`.
[^test]: validation/tests/aggregate_reinsurer_default_payout.rs, run 2026-11-30.
