---
type: Finding
title: The zero point of a loss grid
description: Shifting the first point changes lattice coordinates, the limited expectation at a negative limit and the location of the no-claim amount.
tags: [grid, distributions, aggregate]
status: stable
generated: { by: codex/local-session, at: 2026-12-14T09:00:00Z }
verified: { by: process:ci, at: 2026-12-14T09:00:00Z }
sources:
  - id: compound
    resource: ../validation/tests/aggregate_signed_compound.rs
    title: Signed compound results against exact probabilities and 100,000 simulated years
  - id: marginal
    resource: ../validation/tests/probability_signed_grid.rs
    title: Signed univariate checks, including clipping and decimal boundaries
  - id: r_amounts
    resource: ../R/prospicio/tests/test-probability-signed-grid.R
    title: Tail averages and ledger results from a signed grid
  - id: r_order
    resource: ../R/prospicio/tests/test-aggregate-grid-report-order.R
    title: R sizing, report and audit positions
  - id: py_order
    resource: ../python/tests/test_aggregate_grid_report_order.py
    title: Column order in Python grid audit rows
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

## Why one shift cannot correct a random count

A claim is equally likely to be -2 or 1. There are two opportunities for
a claim, each with probability one half. The annual probabilities from
-4 through 2 are (1, 0, 4, 2, 4, 4, 1) / 16. At zero the probability is
1/4 because no claims occurred. Treating the two severity amounts as
indices 0 and 3 loses the distinction between no claims and claims of -2.
Each claim has to enter the FFT at its own signed coordinate.

On a symmetric severity of -1 or 1 with the same count, clipping to the
three points -1, 0 and 1 moves 1/16 of probability from each side. The
mean remains zero. The variance falls from one to 5/8. A check based on
the mean alone misses both losses of tail mass.

A narrow output window also needs a wider internal buffer. Take four
independent opportunities for a claim, each with probability 1/2, and
a uniform severity on -1, 0, 1 and 2. The probability of reaching 8 is
`(1/8)^4 = 1/4096`. In a circular transform of length 16 the point 8
shares an index with -8. Clipping to -1 through 1 would assign that
mass to the left tail. The test compares both tails and every returned
probability with exact integer convolution on 378 combinations.

A single fixed loss of -1 is a point mass. Small transform residuals
at remote lattice points can give its computed variance a positive
value. When the true variance is zero, check concentration at one atom
to within `1e-12`. A fixed -0.5 split evenly over -1 and 0 preserves
the mean and fails that check.

A total near `2^21` can wrap all the way to zero on both the full
transform and its half-length comparison. Let `X` be one claim in grid
steps, `S` the total, `d` the sign of its mean and `w` the larger of the
two grid lengths. The probability that `d S` does not exceed the far
endpoint is at most `e G(E[exp(-d X / w)])`, where `G` is the count
generating function. On that event, `exp(-d S / w)` is at least `1/e`.
The tests compare both tails for a Poisson count beyond the midpoint
and a binomial count concentrated near the full period.

## Report positions

For a Poisson count of mean 2 and a gamma severity of shape 2 and scale 3,
a grid with `log2 = 9` has 512 points and no points below zero. In an R
recommendation, placing `zero_index` second would silently change
`size[[2]]` from 512 to 0. The equivalent risk in a discretization
report is reading a tail probability of 0 in place of a mean of 6.
The R reports append new fields after their original entries.[^r_order]
Single and portfolio audits in both languages keep the original 16
columns through `note` before the new columns.[^py_order][^r_order]

[^r_order]: R/prospicio/tests/test-aggregate-grid-report-order.R
[^py_order]: python/tests/test_aggregate_grid_report_order.py
