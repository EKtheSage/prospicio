---
type: Finding
title: Meyers' CRC completed triangle on group 353 against the lower triangle
description: On Meyers' illustrative insurer (CAS Loss Reserve Database group 353, paid), CRC's completed triangle at the default settings holds 44 of the 45 known lower-triangle cells inside their own 5% to 95% range at seeds 0 to 3 on the R build and seed 0 on the Python build; the one outside, 1994 at 60 months, sits at about 1.03 of its range, so a check must not pin the count at 44.
tags: [reserving, bayes, meyers, completed-triangle, guides, validation]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-02T00:00:00Z }
sources:
  - id: run
    resource: process:local-session, issue #1252 (branch t3/completed-triangle-guides)
    title: Meyers("crc") paid on group 353 at seeds 0 to 3 (R package, x86_64-pc-windows-gnu) and seed 0 (Python extension, x86_64-pc-windows-msvc), release builds, Windows 11, 2026-12-02
  - id: guide
    resource: ../docs/guides/reserving-meyers.md
    title: The guide's completed-triangle checks, run by python/tests/test_guides.py and R/prospicio/tests/test-guides.R
  - id: data
    resource: ../validation/data/clrd_comauto_353.csv
    title: Group 353, the full 10 by 10 square of paid, incurred and premium
---

# Finding

`Meyers("crc")` fitted on the upper triangle of group 353's paid claims, at
the default 4 chains of 1,000 warm-up and 2,000 kept draws and 10,000
simulations, completed with `completed(tri, "paid")` at the default levels
(5%, 50% and 95%), against the 45 lower-triangle cells the database holds:

| | R build, seeds 0 to 3 | Python build, seed 0 |
|---|---|---|
| cells inside their 5% to 95% range | 44 of 45 | 44 of 45 |
| cells below their median | 22 of 45 | 22 of 45 |
| the cell outside | 1994 at 60 months | 1994 at 60 months |
| its position in its range (0 at 5%, 1 at 95%) | 1.02 to 1.04 | 1.03 |
| the lowest position of any cell | 0.12 to 0.14 (1993 at 72 months at seed 0) | 0.17 (1993 at 72 months) |

* Each row's last mean equals the mean of that origin's simulated ultimate
  to about 1e-11, and every projected cell has 5% at or below 50% at or
  below 95%.
* 1994 at 60 months is the cell just after its latest diagonal. It falls
  just above its 95% at every measured seed and on both builds, but by 2% to
  4% of its range, so a different toolchain's NUTS path (see
  [the platform finding](nuts-path-across-platforms.md)) can put it inside.
  The guides check "at least 43 of 45", which holds either way.
* The youngest year, 1997, comes in below its median from 36 months on.
  Its 24-month cell (outcome 2,683) is near its median (2,611 on R, 2,616
  on Python), so which side it falls is not stable.
* A row's percentiles need not rise with age: the late development effects
  are close to the 120-month one and uncertain, so a draw can put a cell
  before 120 months above the ultimate, and a row's 95% can fall from one
  late age to the next.

The coverage is of correlated cells: the cells of one origin share its
simulated ultimate and pattern, so 45 cells are far fewer than 45
independent tests. Meyers' own validation reads one total per triangle over
200 triangles for that reason.
