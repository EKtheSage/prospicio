---
type: Finding
title: Setting premiums owed off against a defaulted reinsurer's recoveries needs a clamp, an opt-in for each premium column and a version bump
description: A tower's swing premium is the whole year's premium and its commissions are computed on the whole premium, so a set-off counts each column only when asked and takes the fixed premium unpaid and the swing premium already paid as given amounts; clamping what is owed on each layer at 0 keeps every credit loss between 0 and the ceded loss, per layer or across a reinsurer's layers; the panel's JSON needs a new version because older readers ignore unknown keys; 200,000 fixed years agree with the conditional closed forms within 1.68 standard errors
tags: [reinsurance, credit-risk, reinsurer-default, set-off, reinstatement-premium, commission, json, quadrature, determinism]
status: stable
generated: { by: claude-code/local-session, at: 2026-11-30T18:00:00Z }
verified: { by: process:ci, at: 2026-11-30T18:00:00Z }
sources:
  - id: panel
    resource: ../crates/prospicio-aggregate/src/reinsurance/panel.rs
    title: prospicio_aggregate::Setoff and Panel::setoff
  - id: layer
    resource: ../crates/prospicio-aggregate/src/reinsurance/layer.rs
    title: Layer::premium_for, ceding_commission_for and the swing-rated premium
  - id: serial
    resource: ../crates/prospicio-aggregate/src/serial.rs
    title: the panel's JSON, format versions
  - id: test
    resource: ../validation/tests/aggregate_reinsurer_default_setoff.rs
    title: validation/tests/aggregate_reinsurer_default_setoff.rs
  - id: design
    resource: ../docs/design/reinsurer-default.md
    title: docs/design/reinsurer-default.md, "Set-off" and decision (c)
---

# Finding

* What the cedant owes a defaulted reinsurer cannot all be read from a
  tower's result. A fixed premium has no component (it is the layer's
  `premium`), and whether it is still unpaid at default is the contract's
  (an instalment, premium withheld), so the set-off takes it as an amount
  by layer. `("swing_premium", l)` is the whole year's swing-rated
  premium, `(basic + lcm X).clamp(min, max)`, which replaces the fixed
  premium, not an adjustment over a deposit, so the part already paid is
  given too and only `(W - D)^+` is owed. The ceding commission,
  brokerage and no-claims bonus are computed on `premium_for(ceded)`, the
  year's whole premium (reinstatement premiums carry none), so deducting
  them by default would wipe out the set-off of a reinstatement premium on
  a layer whose deposit and commission settled at inception: each column
  is counted only when the caller asks.[^layer][^panel]
* On layer `l` the cedant owes `P_l = (U_l + RP_l + (W_l - D_l)^+ -
  K_l)^+`. Clamping at 0 matters: a profit commission or a ceding
  commission above the premium still owed is a debt of the reinsurer's,
  which the panel does not model, and letting `P_l` go negative would
  raise the exposure above the ceded loss. With the clamp, a per-layer
  set-off gives `E_r = sum s_rl (X_l - P_l)^+` split by `s_rl (X_l -
  P_l)^+`, and a counterparty set-off `E_r = (sum s_rl X_l - sum s_rl
  P_l)^+` split by `s_rl X_l` (the set-off belongs to no layer); either way
  the credit loss `(1 - R) (E_r - C)^+` is at most `s_rl X_l` on every
  layer, so `0 <= credit_loss_l <= X_l` and `recovered_l >= 0`. The two
  differ when one layer has a debt and no loss: its unpaid premium sets off
  another layer's recovery only across layers.[^panel]
* `P_l`'s terms can be huge and cancel: a reinstatement premium and a
  ceding commission of `2^54` each with an unpaid premium of 1. Summed
  plainly, `1 + 2^54` rounds to `2^54` before the commission is taken
  off, the debt comes to 0 and the credit loss on a ceded 4 is 4, not 3.
  Summing with Knuth's two-sum, keeping each addition's error, gives the
  debt of 1 whatever the order.[^panel]
* A layer's lines are accepted when they sum to 1 within 1e-9, so lines
  `0.5000000005` and `0.5` on a ceded `1e12` once made the reinsurers'
  credit losses and the net after default 500 above the ceded loss (497
  with an unpaid premium and collateral of 1), while the layer's own credit
  loss was capped at `1e12`. Dividing such lines by their sum (and
  leaving lines that sum to exactly 1 as written, bit for bit), then
  cutting a layer that rounding still leaves an ulp over and its
  reinsurers' credit losses on it by the same factor, makes the layers',
  the reinsurers' and the net after default agree to rounding in all six
  methods.[^panel]
* Keeping the exposure's expression `sum s_rl X_l` (and the split's
  `s * x`) when nothing is owed makes a panel with a set-off and no debts
  the plain panel bit for bit, apart from the provenance parameter
  `default_setoff`; the set-off moves no random draw.[^panel]
* The panel's reader ignores keys it does not know, so a reader from
  before the set-off would load a document carrying one and drop it,
  overstating the credit loss without an error. Stamping a panel with a
  set-off at panel format version 2, and a tower's document carrying one at
  version 12, makes such a reader refuse it, while documents without a
  set-off stay at 1 and 11 byte for byte. Tests that took version 12 as
  "too new" (the JavaScript package's and the JSON validation file) moved
  to 13. A `"factor"` key other than `null` in a panel is refused, not
  ignored, so a document with a systematic factor this build does not
  read fails instead of loading as Gaussian.[^serial]
* On 200,000 fixed gross losses (lognormal quantiles, so year `i` has rank
  `i`) with a reinstatement at 100% and a flat ceding commission on one
  layer and a profit commission and unpaid premium on the other, what is
  owed is a closed form of the ceded losses; per layer and counterparty,
  with independent default and with the factor (probabilities, and the
  joint probability of two reinsurers, averaged over the rank interval by
  Gauss-Legendre quadrature), the 32 checks (for each set-off and model, means and variances by
  reinsurer, means by layer, the panel's mean and variance) fall within
  1.68 standard errors. The bits are the same on 1, 2, 3 and 8
  threads for `apply`, labelled `apply`, `by_reinsurer`, the term and the
  payout, and the file runs in about 2 s in a debug build at seeds 2026
  and 1130.[^test]

[^layer]: crates/prospicio-aggregate/src/reinsurance/layer.rs, `premium_for`, `ceding_commission_for` and `swing_rated`.
[^panel]: crates/prospicio-aggregate/src/reinsurance/panel.rs, unit tests `a_set_off_with_nothing_owed_is_no_set_off_bit_for_bit`, `a_counterparty_set_off_nets_one_layers_premium_against_anothers_loss`, `commissions_reduce_what_is_owed_and_never_raise_the_credit_loss`, `a_premium_and_commission_that_cancel_leave_a_small_unpaid_premium`, `lines_that_sum_to_one_only_to_1e9_reconcile_the_layers_and_the_reinsurers` and `lines_that_sum_to_exactly_one_are_used_as_written`.
[^serial]: crates/prospicio-aggregate/src/serial.rs, unit tests `a_set_off_round_trips_bit_for_bit_at_the_newer_versions` and `refuses_bad_panels`.
[^test]: validation/tests/aggregate_reinsurer_default_setoff.rs, run 2026-11-30.
