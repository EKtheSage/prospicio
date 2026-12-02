---
type: Finding
title: A fit's cell levels change no simulated draw, but a summary answers only the levels it was fitted with
description: The bootstraps' and the Bayesian models' cell_levels only choose which percentiles of each projected cell are summarised after the simulation; the same seed gives the same draws, means and standard deviations whatever the levels, while completed() reads a level from the summary only when the fit was summarised at it, so a cache of fits has to key on the levels (or keep the cells).
tags: [reserving, completed-triangle, bootstrap, bayes, xll, caching]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-02T00:00:00Z }
verified: { by: process:ci, at: 2026-12-02T12:00:00Z }
sources:
  - id: tests
    resource: ../crates/prospicio-xll/tests/completed.rs
    title: the_odp_bootstraps_grids_are_the_crates_at_the_levels_asked_for, macks_bootstrap_grid_is_the_crates and the Bayesian ODP and BF grids' tests, through the Excel catalogue against the crate's fits (#1251)
  - id: decision
    resource: ../docs/design/xll.md
    title: Decision 68, completed triangles on the sheet, and its kept-fit keys
  - id: core
    resource: ../docs/design/reserving-v02.md
    title: Decision 38, items 7, 12 and 13, the completed triangle's cell summaries
---

# Finding

`OdpBootstrap`, `MackBootstrap`, `BayesOdp` and `BayesBfNormalised` take
`cell_levels`, the percentile levels at which each projected cell of the
completed triangle is summarised during the fit (5%, 50% and 95% by
default; none for the worksheet's Bayesian BF views). Two facts follow,
both checked through the Excel add-in's catalogue against the crate's own
fits in `crates/prospicio-xll/tests/completed.rs` (#1251):

- **The levels change no draw.** The ODP bootstrap at 2,000 simulations
  and seed 3 gives the same completed means with levels 75% and 99.5% as
  with the default levels, and each origin's mean ultimate is its latest
  value plus the mean reserve of `PRO.RES.ODP` with the same simulations
  and seed. Mack's bootstrap (1,000 simulations, seed 11), the
  Bayesian ODP on RAA and the normalised Bayesian BF on GenIns (2 chains
  of 200 draws each) give the same means and standard deviations
  whatever the levels.
- **A summary answers only its own levels.** `completed(&triangle,
  column, &levels)` reads the summary when it holds every level asked
  for (a subset works), else the kept cells, else fails with
  `Error::Completed` naming `cell_levels`. A cache of fits keyed on the
  model's inputs alone therefore fails for a new level. The add-in keys
  its kept Bayesian fits on the cell levels too, using the default
  levels' fit for any subset of 5%, 50% and 95% (`docs/design/xll.md`,
  decision 68).
