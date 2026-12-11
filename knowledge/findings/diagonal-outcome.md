---
type: Finding
title: The expected emergence of a completed triangle gives every method one actual-less-expected rule, and the CDR is the opening reserve less the actual and the closing reserve
description: The completed triangle's projected cells give the chain ladder's latest (f - 1) and the Bornhuetter-Ferguson method's expected loss times the change in percent developed from one rule, reserve (1/CDF(k) - 1/CDF(l)) / (1 - 1/CDF(l)), so actual less expected for a new diagonal needs no method of its own; measuring the actual from the opening latest value makes CDR = opening reserve - actual - closing reserve exact per origin, restatements included. No call before issue 1388 gave these signed amounts.
tags: [reserving, completed-triangle, cdr, actual-vs-expected, roll-forward, bornhuetter-ferguson, tail]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-11T00:00:00Z }
verified: { by: process:ci, at: 2026-12-11T00:00:00Z }
sources:
  - id: design
    resource: ../docs/design/reserving-v02.md
    title: Decision 40, the outcome of a new diagonal, and decision 38, the completed triangle
  - id: test
    resource: ../validation/tests/reserving_diagonal_outcome.rs
    title: Hand values on a 4 x 4 triangle for the chain ladder, a constant tail and the Bornhuetter-Ferguson method
---

# Finding

A reserving roll-forward compares the increment an opening fit expected
over the new diagonal with the increment that came, and the opening
ultimate with the refit's. Before #1388 the library had no call for these
signed amounts: `ClaimsDevelopmentResult` and the one-year fits hold the
CDR's standard error or a simulated distribution of it, the GLM monitor
and the diagonal backtest compare actual with expected on GLM rows or as
a ratio within one triangle, and the IFRS 17 roll-forward takes actual and
expected cash flows as inputs.[^design]

The completed triangle (decision 38) already holds what the expected
increment needs. Its projected cell at age `k` of an origin at latest age
`l` is `latest + reserve (1/CDF(k) - 1/CDF(l)) / (1 - 1/CDF(l))`. For the
chain ladder that is `latest CDF(l) / CDF(k)`, so the expected increment
to the next age is `latest (f - 1)`; for the Bornhuetter-Ferguson method
it is `expected loss (1/CDF(k) - 1/CDF(l))`. On the test's triangle the two
expect 17 and 62.86 against 16 and 60 for the same origins.[^test]

With the actual measured from the opening triangle's latest value,
`opening ultimate - closing ultimate = (U0 - L0) - (L1 - L0) - (U1 - L1)`,
the opening reserve less the actual and the closing reserve, exactly, even
when the closing triangle restates an earlier cell.

[^design]: `docs/design/reserving-v02.md`, decisions 38 and 40.
[^test]: `validation/tests/reserving_diagonal_outcome.rs`, `bornhuetter_ferguson_expects_its_reserve_to_emerge_by_the_pattern` and `the_chain_ladder_without_a_tail`.
