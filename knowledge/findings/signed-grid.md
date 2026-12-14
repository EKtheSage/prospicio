---
type: Finding
title: The zero point of a loss grid
description: Shifting the first point changes lattice coordinates, the limited expectation at a negative limit and the location of the no-claim amount.
tags: [grid, distributions, aggregate]
status: stable
generated: { by: codex/local-session, at: 2026-12-14T09:00:00Z }
verified: { by: process:ci, at: 2026-12-14T09:00:00Z }
sources:
  - id: marginal
    resource: ../validation/tests/probability_signed_grid.rs
    title: Signed univariate checks, including clipping and decimal boundaries
  - id: r_amounts
    resource: ../R/prospicio/tests/test-probability-signed-grid.R
    title: Tail averages and ledger results from a signed grid
  - id: joint
    resource: ../validation/tests/aggregate_signed_grid.rs
    title: Independent pairs enumerated in amount coordinates
---

# The zero point of a loss grid

The probability at array index zero can represent a loss below zero. For a
step `h` and a zero at `z`, index `j` means `(j - z) h`. A no-claim atom
goes at `z`. With two independent grids the first possible sum is the sum
of their origins, including when the steps differ.

On a signed grid the limited expectation `E[min(X, a)]` at zero is the
mean contribution from negative amounts. It can be strictly negative.
Differences between consecutive limited expectations preserve the local
first moment on either side of zero. The two tails outside the lattice
move to their respective endpoints. Reporting both tails distinguishes
a missing recovery from a missing large loss.

A discrete tail average or a profit and loss ledger needs the original
coordinates, even when empty bins are omitted. On a grid from -2 to 2
with weights 1, 2, 2, 1, 2 the mean and TVaR at zero are both 0.125.
Using the indices as amounts gives 2.125 and understates the seller's
margin by 2. The R test checks both calculations.[^r_amounts]

[^r_amounts]: R/prospicio/tests/test-probability-signed-grid.R

With unequal steps, projecting a total to the larger step preserves the
mean but can increase the variance. In the joint check a quarter of the
mass lies at odd amounts projected to the nearest two even amounts.
Splitting each equally adds exactly 0.25 to the variance.

At decimal steps, comparing the requested amount to the actual lattice
points avoids losing a boundary atom when division by `h` rounds down.
The marginal checks cover those boundaries and the joint checks enumerate
each pair of possible losses.
