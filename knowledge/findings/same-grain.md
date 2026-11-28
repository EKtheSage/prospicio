---
type: Finding
title: "Same-grain triangles retain the observed development pairs"
description: "Requesting the current triangle grains preserves the observation mask and fitted reserves."
tags: [prospicio-reserving, same-grain]
generated: { by: codex/implementation, at: 2026-11-28T18:54:14+00:00 }
verified: { by: process:ci, at: 2026-11-28T18:54:14+00:00 }
sources:
  - id: regression
    resource: https://github.com/EKtheSage/prospicio/issues/1161
    title: Issue 1161 and its numerical example
---

# Same-grain triangles retain the observed development pairs

With paid rows [100, 150, 180], [200] and [100], the two link ratios are 1.5 and 1.2. The two immature origins have 300 paid and a combined reserve of 240. Carrying 200 into the missing second age changes the fitted reserve to 80.

The regression test is in `validation/tests/reserving_same_grain.rs`.
