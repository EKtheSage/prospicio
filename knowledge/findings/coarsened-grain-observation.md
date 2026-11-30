---
type: Finding
title: "A coarsened triangle cell is observed only if every reporting sub-origin is observed at its valuation"
description: "Coarsening with grain() marks a cell observed only when every sub-origin that has reported by its valuation is observed at that valuation; repeating the last cumulative value cut a Chain Ladder reserve from 240 to 80, and a window rule still counted one sub-origin's missing December as nil. IFRS 17 contracts added at another curve keep the accumulated OCI unchanged, and the allocated present value then accretes at the averaged locked-in rates times a constant, so the gap between the two measurements runs off in profit or loss over the group's life instead of in one period."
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

# A coarsened triangle cell is observed only if every reporting sub-origin is observed at its valuation

`Triangle::grain` sums each new origin's sub-origins' cumulative values at each new valuation. Before v0.5.0 a cell counted as observed whenever any earlier increment existed, so a quarterly triangle whose 2021Q1 origin had no cell in 2022 gained an observed 2021 at 24 months equal to its 12-month value. On the data of [the same-grain finding](/findings/same-grain.md) laid out by quarter, that cut the Chain Ladder reserve from 240 to 80.

A first fix marked a cell observed if any sub-origin had a source cell in the cell's own development period. That still fabricated values: with 2021Q1 observed in December 2021 and 2021Q2 observed in June and September but not December, the annual 2021 cell at December was observed at 90, 2021Q2's December counted as nil. The rule now is: a sub-origin counts once it has an observed cell at or before the valuation, and every sub-origin that counts must be observed at the valuation itself, or the coarsened cell is missing. A sub-origin with no rows, a later start or no observed cell yet adds nothing, which keeps chainladder-python 0.10.1's results on sparse triangles (an empty 2020Q2 gives 7; a segment starting in 2020Q3 gives `[nan, nan, 1, 3]` by quarter). An incremental triangle is coarsened through its cumulative values. `from_long` has already filled an incremental table's missing rows up to the valuation with zero increments, so there a missing row counts as nil and only a masked cell is missing.

For IFRS 17, `Group::add_contracts` used to measure the group's allocated present value again at the averaged locked-in curve while it added the new contracts' present value at their own curve to the current one. At the moment of the addition the accumulated OCI (allocated less current) moved, for example by 0.407 when contracts at 6% joined a group at 4%, and no period's OCI showed it, so the periods' OCI no longer summed to nil when the group expired (B130(b)). A first fix added the contracts' own measurement to the allocated present value and then reset it to the locked-in one at the next period end. That kept the OCI identities but put the whole gap between the two measurements into one period's finance expense in profit or loss. The allocated present value now accretes from the addition at the averaged curve's rates times a constant `K`, solved so that it is the present value of the group's cash flows. Profit or loss then takes a smooth accretion every period, the gap runs off over the remaining life, and over that life the finance expense in profit or loss equals that of the two groups standing alone.

Taking only the locked-in accretion in profit or loss and putting the gap in OCI cannot work: either the allocated value keeps a permanent offset, so the accumulated OCI is not nil at expiry, or a period's OCI no longer equals the change in the accumulated OCI. The gap has to pass through profit or loss, and the constant spread spreads it.
