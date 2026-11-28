---
type: Finding
title: "A uniform band's variance depends only on its width"
description: "Truncated severity variance retains precision on narrow bands far from zero."
tags: [prospicio-prob, truncated-variance]
generated: { by: codex/implementation, at: 2026-11-28T19:11:48+00:00 }
verified: { by: process:ci, at: 2026-11-28T19:11:48+00:00 }
sources:
  - id: regression
    resource: https://github.com/EKtheSage/prospicio/issues/1164
    title: Issue 1164 and its numerical example
---

# A uniform band's variance depends only on its width

Conditioning a uniform loss on (a, a + w] gives variance w² / 12 at every admissible a. Subtracting second raw moments of order a² can overwhelm this variance. On a finite band, the conditional distribution and survival functions give centered lower and upper partial moments around the median, in units of distance from it.

The regression test is in `validation/tests/prob_truncated_variance.rs`.
