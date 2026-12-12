---
type: Finding
title: The investor's premium after buying reinsurance
description: A paid reinstatement reduces the investor's premium and raises the loss ratio on retained losses. Commissions received increase the margin separately.
tags: [reinsurance, reinstatements, investor, cash-flows]
status: stable
generated: { by: codex/local-session, at: 2026-12-12T06:55:00Z }
verified: { by: process:cargo-test, at: 2026-12-12T07:17:07Z }
sources:
  - id: example
    resource: ../validation/tests/aggregate_investor.rs
    title: Investor amounts, the deal book and single-simulation collateral runs
  - id: ledger
    resource: ../docs/design/pnl.md
    title: The commission signs of a buy group and the investor example in decision 10
---

# The investor's premium after buying reinsurance

A 50% quota share on a premium of 100 costs 50. Buy 10 xs 10 for 2 on
the losses that remain, with one reinstatement at 100%. A single loss of
30 leaves 15 after the quota share. The excess layer pays 5, using half
its limit, so the investor pays another 1 to reinstate it.[^example]

The investor has 47 of premium and 10 of loss. Its loss ratio is
`10 / 47`. The 20% ceding commission on the quota share pays the investor
10, bringing the margin to `47 - 10 + 10 = 47`. Counting that credit in
the premium would change the loss ratio to `10 / 57`.[^ledger]

With no interest, fees or expenses, all losses paid and the commission
collected with premium, the monthly investor flows sum to the margin.
A collateral requirement of 125% of written premium on this year is
58.75 once written. Using the original premium of 100 for that account
would require 125 even with the correct loss ratio.[^example]
