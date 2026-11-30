---
type: Finding
title: "A coarsened triangle cell is observed only if a source cell falls in its valuation window"
description: "Coarsening with grain() marks a cell observed only when a sub-origin has an observed source cell in that cell's own development period, so a missing diagonal stays missing; repeating the last cumulative value cut a Chain Ladder reserve from 240 to 80. Adding IFRS 17 contracts at their own curve moves the allocated present value as the current one, so the accumulated OCI does not jump and the periods' OCI sums to nil."
tags: [prospicio-reserving, grain, triangle, ifrs17, oci]
status: stable
generated: { by: claude-code/local-session, at: 2026-11-29T12:00:00Z }
verified: { by: process:ci, at: 2026-11-29T12:00:00Z }
sources:
  - id: test
    resource: ../validation/tests/reserving_v050_fixes.rs
    title: Regression tests for grain's valuation windows, the OCI of added contracts and the coverage units' length, run in every cargo test
  - id: same-grain
    resource: same-grain.md
    title: The same data at the same grains
---

# A coarsened triangle cell is observed only if a source cell falls in its valuation window

`Triangle::grain` sums each new origin's sub-origin increments valued by each new valuation. Before v0.5.0 a cell counted as observed whenever any earlier increment existed, so a quarterly triangle whose 2021Q1 origin had no cell in 2022 gained an observed 2021 at 24 months equal to its 12-month value. On the data of [the same-grain finding](/findings/same-grain.md) laid out by quarter, that cut the Chain Ladder reserve from 240 to 80. A cell is now observed only if some sub-origin has an observed source cell in the cell's own development period (the window of one new development period ending at its valuation). This covers both a missing trailing diagonal and an unobserved period inside the triangle. Complete periods and sub-origins that start later are unchanged.

For IFRS 17, `Group::add_contracts` used to measure the group's allocated present value again at the averaged locked-in curve while it added the new contracts' present value at their own curve to the current one. At the moment of the addition the accumulated OCI (allocated less current) moved, for example by 0.407 when contracts at 6% joined a group at 4%, and no period's OCI showed it, so the periods' OCI no longer summed to nil when the group expired (B130(b)). The allocated present value now adds the contracts' own measurement, as the current one does. The averaged curve's effect on the group's measurement is the next period's finance expense in profit or loss, and the balancing OCI sits beside it.
