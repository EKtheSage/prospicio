---
type: Finding
title: The net of two capped losses
description: Deriving a net amount after capping gross and ceded at their last grid points loses part of the retained loss.
tags: [aggregate, reinsurance, fft]
status: stable
generated: { by: codex/local-session, at: 2026-12-14T09:46:00Z }
verified: { by: process:ci, at: 2026-12-14T09:46:00Z }
sources:
  - id: pairs
    resource: ../validation/tests/aggregate_joint_reinsurance.rs
    title: A two-claim calculation and a simulation of 100,000 years
---

# The net of two capped losses

Consider two independent opportunities for a loss of four, each with
probability one half. An occurrence layer pays three excess of one.
With probability one quarter both losses occur. Gross is eight, ceded
is six and retained is two. On a unit grid ending at four, the cell
for gross and ceded is (4, 4). Its net cannot be recovered from the
two displayed coordinates.

The full bivariate FFT buffer still has (8, 6) in this example. Forming
the retained amount there puts the quarter of probability at (4, 2)
in the gross and net view. Capping both coordinates first would put it
at (4, 0). A longer buffer is still needed when circular aliasing is
material.

For a cover of two excess of two on the same claims, taking an annual
deductible of one leaves a recovery of three in the two-claim year.
Placing half gives a cession of 1.5 and retained loss of 6.5. On a unit
retained axis, splitting that mass between six and seven preserves its mean.

## Annual recoveries and fractional shares

For two losses of four and an annual cover of three excess of four,
the full recovery is three. A grid ending at four would give zero if
the gross total were capped before the annual deductible.

For a single loss of two, a deductible of 0.5 and a 60% share,
the recovery is 1.5 before the share and 0.9 after it. The retained
amount of 1.1 puts 90% of the conditional probability at one and 10%
at two on a unit lattice. Splitting the recovery of 1.5 between one
and two first would put some probability at zero net. Project the
retained amount from 1.1 directly to avoid that error.

## Impossible conditions inside the window

With at most two claims of one or two, gross loss cannot exceed four.
For a cover of one excess of one, gross above three fixes the net at
two. On a grid with 64 points, an FFT residual near `1e-15` above four
can give a spurious conditional mean larger than the whole book.
The finite-count test checks both thresholds and checks that a layer
paying everything or nothing leaves the corresponding correlation
undefined.
