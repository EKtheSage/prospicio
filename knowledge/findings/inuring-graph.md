---
type: Finding
title: Independent branches in a reinsurance programme
description: Summing the cessions in earlier stages gives the wrong subject loss when only some of those layers inure to the next one.
tags: [aggregate, reinsurance, event, inuring]
status: stable
generated: { by: codex/local-session, at: 2026-12-14T10:43:00Z }
verified: { by: process:ci, at: 2026-12-14T10:43:00Z }
sources:
  - id: cases
    resource: ../validation/tests/aggregate_inuring_graph.rs
    title: Independent pairs, shared predecessors, annual exhaustion and grid examples
  - id: tower
    resource: ../crates/prospicio-aggregate/src/reinsurance/inuring.rs
    title: Compiling inuring pairs into the predecessors of each layer
---

# Independent branches in a reinsurance programme

A loss of 16 meets four quota shares. X takes 25% of gross and Y
takes 12.5% of gross. Only X inures to A. Only Y inures to B.

| Layer | Subject | Rate | Ceded |
|---|---:|---:|---:|
| X | 16 | 25% | 4 |
| Y | 16 | 12.5% | 2 |
| A | 12 | 12.5% | 1.5 |
| B | 14 | 25% | 3.5 |

The total ceded is 11 and net is 5. A two-stage programme would
give both A and B a subject of 10. That gives total ceded 9.75
and net 6.25. The output order alone cannot recover the intended
calculation.

When one predecessor inures to two branches that meet again,
its payment is deducted once on the combined branch. For an annual
limit, the deduction on each event is the share of that payment
allocated to the event. The test cases also check a scoped
cession followed by an occurrence covering several losses.
