---
type: Finding
title: A short-rate penalty and an audit adjustment, earned on the day they are booked, keep unearned premium rolling forward on every earning grid
description: The short-rate return is the pro-rata unearned less the share kept, written on the last day in force with the share kept earned that day; an audit is written and earned on its date; both placed by date, not on the earning method's time axis, so the half-month and twenty-fourths grids cannot push them into the next window
tags: [pricing, earned-exposure, short-rate, audit, premium-accounting, dates]
status: stable
generated: { by: claude-code/local-session, at: 2026-11-30T12:00:00Z }
verified: { by: process:ci, at: 2026-11-30T12:00:00Z }
sources:
  - id: earned
    resource: ../crates/prospicio-pricing/src/earned.rs
    title: prospicio_pricing::earned (Policy::cancelled_short_rate, Policy::audited, ShortRate, ShortRateTable)
  - id: test
    resource: ../validation/tests/pricing_earned_short_rate.rs
    title: validation/tests/pricing_earned_short_rate.rs
  - id: design
    resource: ../docs/design/primary-rating.md
    title: docs/design/primary-rating.md, decision (d)
---

# Finding

A calendar window's unearned premium is what its policies have written by
its end less what they have earned by then, so it rolls forward as opening
plus written less earned only if every amount written and every amount
earned at once fall in the same window [earned].

Pro-rata earning runs on the earning method's time axis. On the
half-month grid a date is taken to the nearest start or middle of a month,
so 31 January sits on 1 February; on the twenty-fourths grid every policy
date is taken to the middle of its month. A written transaction is placed
by its date. Two amounts are earned at once rather than over time:

- the short-rate penalty, the share `p` of the pro-rata unearned premium
  `U` that the insurer keeps at a cancellation, while `(1 - p) U` is
  returned on the last day in force;
- an audit adjustment, written and earned on its date.

Placed on the earning axis, an audit on 31 January would be earned in
February on the half-month grid while written in January, leaving a
January unearned balance equal to the audit. Placed by date, with what is
earned at once netted against what is written booking by booking, both
amounts stay in the window of the day they are booked on, and unearned
from the cancellation on is zero on the daily and half-month grids [test].

On the twenty-fourths grid a cancellation on the first of a month still
earns pro rata up to the middle of that month, after the return was
written on the last day of the previous month: the rule takes every
policy date to mid-month, with or without a short rate.

A short-rate table of earned share `s(t)` by elapsed share `t` gives
`p = (s(t) - t) / (1 - t)`, so pro-rata earned plus the penalty is
`s(t)` of the premium; a penalty of 0 reproduces the pro-rata
cancellation bit for bit [test]. A hand-computed case: 3,650 for 2023,
cancelled on 1 July (181 days elapsed, 184 unearned) at a 10% penalty
writes 3,650 - 1,656 = 1,994 and earns 1,810 + 184 = 1,994 [test].
