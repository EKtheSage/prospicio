---
type: Reference Implementation
title: R ChainLadder Mack.S.E per cell
description: R ChainLadder 0.2.21's MackChainLadder()$Mack.S.E, the standard error of every cumulative cell, the reference for the per-cell standard error of Mack's completed triangle; prospicio matches all 756 projected cells to 1e-9, and installing ChainLadder on R 4.3 needs an archived Deriv.
resource: https://cran.r-project.org/package=ChainLadder
tags: [reserving, mack, completed-triangle, parity, r]
status: stable
generated: { by: claude-code/cloud-session, at: 2026-12-02T00:00:00Z }
verified: { by: process:ci, at: 2026-12-02T00:00:00Z }
sources:
  - id: masks
    resource: ../validation/scripts/reserving_averages_r.R
    title: Weighted RAA and GenIns averages and standard errors
  - id: parity
    resource: ../validation/tests/reserving_averages.rs
    title: matches_r_mack_chain_ladder_with_weights
  - id: design
    resource: ../docs/design/reserving-v02.md
    title: Design note, reserving v0.2, decision 38 item 15
  - id: script
    resource: ../validation/scripts/reserving_completed_mack_r.R
    title: Generator of validation/reference/reserving_completed_mack_r.csv
  - id: test
    resource: ../validation/tests/reserving_completed_mack.rs
    title: The parity test
---

# Use

`MackChainLadder(tri, ...)$Mack.S.E` is a matrix of the origins by the
ages, with one more column (the ultimate) under `tail = TRUE`: the
standard error of each cumulative cell, 0 on the observed ones. Its
process and parameter parts are `Mack.ProcessRisk` and
`Mack.ParameterRisk`, and the last column is the origin's standard
error.[^script] It is Mack's recursion stopped at each age, which is what
`MackFit::completed` puts in `prediction_error`.[^design]

# Parity

Every projected cell matches to a relative 1e-9 on RAA, GenIns and ABC
with alpha 0, 1 and 2, Mack's sigma rule and a log-linear tail (`tail =
TRUE`), 756 cells.[^test] The tail column's cell of the oldest origin,
fully developed in the triangle, carries the tail's risk alone.

# Excluding links

R uses the weights both to fit historical links and to divide the future
process variance. Zero weights on future cells made 135 origin errors
and 15 totals infinite. Set only the excluded historical links to zero.
On GenIns, dropping both extremes leaves just the second origin at the
seventh link. ChainLadder 0.2.21 divides the estimated sigma by the
square root of the first origin's weighted volume there, yielding infinity.
The generator substitutes the retained origin's volume for that link and
runs ChainLadder's own recursive and total error calculations again.[^masks]
The reference now checks 165 finite standard errors, including 23,577.30
in total on RAA with the latest three periods.[^parity]

# Installing it

In a cloud session with R 4.3.3, `install.packages("ChainLadder")` fails
on its dependency chain (systemfit, car, pbkrtest, doBy) because CRAN's
current Deriv needs a newer R; installing Deriv 4.1.6 from the CRAN
archive first (`install.packages(".../Archive/Deriv/Deriv_4.1.6.tar.gz",
repos = NULL, type = "source")`) lets the rest build from source. The
user library (`R_LIBS_USER`) must exist before `install.packages` can
write to it.

[^design]: Design note, decision 38 item 15.
[^script]: `validation/scripts/reserving_completed_mack_r.R`.
[^test]: `validation/tests/reserving_completed_mack.rs`.
[^masks]: `validation/scripts/reserving_averages_r.R`.
[^parity]: `validation/tests/reserving_averages.rs`.
