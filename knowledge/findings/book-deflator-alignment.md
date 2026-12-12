---
type: Finding
title: A discounted book uses calendar months and the original simulation order
description: A delayed investor payment must use the matching calendar month of the same economic path, including after a progress boundary.
tags: [pricing, cashflow, esg, discount]
status: stable
generated: { by: codex/local-session, at: 2026-12-12T10:35:00Z }
verified: { by: process:ci, at: 2026-12-12T10:35:00Z }
sources:
  - id: test
    resource: ../validation/tests/aggregate_discount_cashflows.rs
    title: Reordered month keys and a book with 257 paths
  - id: esg
    resource: ../crates/prospicio-esg/src/scenarios.rs
    title: Deflators carry the steps per year as a model parameter
---

# Discounting a later inception

A deal starts in month one with flows of -10 and 12. The book has flows
of 0, -10 and 12. A path with factors 1, 0.9 and 0.75 gives a book value
of zero. Using the first two factors instead would give 0.8. The time
shift therefore matters even when the deal is alone in the book.

For paths whose month-one factor is 0.75 and whose month-two factor is
`0.5 + j / 512`, simulation 256 has value 4.5. Reusing the first path
after the first block of 256 simulations would give -1.5 (#1396).

The same timing applies when a paid reinstatement changes the premium.
With 75% written in the first month and collateral of 150% of written
premium, an investor contributes 3/8 of net premium at inception.
Net premiums of 18 and 17 with retained losses of 0 and 10 produce
flows of (-6.75, 24.75) and (-6.375, 13.375). At an inception offset
of one month, factors (0.875, 0.75) and (0.75, 0.5) in book months
one and two give present values of 12.65625 and 1.90625[^test].
