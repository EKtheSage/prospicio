---
type: Finding
title: Premium and loss mixes imply different monthly shares
description: A three-to-one premium mix can give 75% written and 37.5% earned at month one while a simulation with the reverse loss mix has paid 25%.
tags: [pricing, cashflow, classes, premium]
status: stable
generated: { by: codex/local-session, at: 2026-12-12T10:06:00Z }
verified: { by: process:ci, at: 2026-12-12T10:06:00Z }
sources:
  - id: test
    resource: ../../validation/tests/aggregate_premium_patterns.rs
    title: Hand calculation with reversed class order, partial earning and large premiums
---

# One deal, two sets of weights

Two classes have premiums of 3 and 1. The first writes everything and
earns half in month one. The second writes and earns nothing until month
two. The deal has written 3/4 and earned 1.5/4 after one month. These
shares stay fixed across simulated losses.

If the first class pays immediately and the second in month two, a loss
mix of 1 and 3 pays just 1/4 in month one. With no losses the paid share
is undefined. Using premium weights as the fallback gives 3/4 while
the payment remains zero. The two weighting calculations coincide only
for particular mixes or schedules (#1394).
