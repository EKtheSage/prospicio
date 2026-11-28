---
type: Finding
title: "Zero-weight policy limits contribute no loss exposure"
description: "Policy limit profiles ignore zero-weight bands when computing moments and quantiles."
tags: [prospicio-prob, zero-weight-limits]
generated: { by: codex/implementation, at: 2026-11-28T19:15:43+00:00 }
verified: { by: process:ci, at: 2026-11-28T19:15:43+00:00 }
sources:
  - id: regression
    resource: https://github.com/EKtheSage/prospicio/issues/1168
    title: Issue 1168 and its numerical example
---

# Zero-weight policy limits contribute no loss exposure

For a Pareto loss with minimum 100 and shape 1.5, capping at 1000 gives variance 40438.43832875572. A policy band with zero probability makes no contribution even when its own second moment is infinite. Any positive uncapped share in this example gives infinite variance.

The regression test is in `validation/tests/prob_zero_weight_limits.rs`.
