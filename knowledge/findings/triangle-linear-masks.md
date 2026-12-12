---
type: Finding
title: Recovering case reserves from incurred and paid
description: A round trip through incurred amounts preserves case reserves only on the common observation mask.
tags: [reserving, triangle]
status: stable
generated: { by: codex/local-session, at: 2026-12-12T08:10:00Z }
verified: { by: process:ci, at: 2026-12-12T08:10:00Z }
sources:
  - id: masks
    resource: ../validation/tests/reserving_linear_column.rs
    title: Case reserves and observation masks on two segments
---

A case reserve of zero and a missing case reserve convey different
information. With 25 paid and observed case zero, incurred is 25.
With 5 paid and no case observation, incurred is unknown. Subtracting
paid from that unknown total cannot recover a case amount.[^masks]

[^masks]: Rust tests for incurred and case reserves.
