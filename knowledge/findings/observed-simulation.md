---
type: Finding
title: Block boundaries preserve the random stream of every simulation
description: An absolute row index keeps event and bootstrap draws repeatable when a caller checks progress.
tags: [simulation, reproducibility, reserving, aggregate]
status: stable
generated: { by: codex/local-session, at: 2026-12-12T07:21:00Z }
verified: { by: process:ci, at: 2026-12-12T08:27:00Z }
sources:
  - id: blocks
    resource: ../validation/tests/shared_run_observer.rs
    title: Draw and cash flow comparisons with and without progress
---

Using a row's position within each block as a stream number would repeat
the first block. Its absolute position instead keeps the same stream
across boundaries and worker counts. An incomplete final block still
contributes every row exactly once.[^blocks]

The running mean for one deal accumulates rows in their original order.
For each portfolio row the sum over deals keeps the original deal order
too. The block boundary therefore changes neither reduction.[^blocks]

[^blocks]: Observed simulation and cash flow tests.
