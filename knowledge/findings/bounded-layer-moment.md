---
type: Finding
title: "A wide layer over a bounded severity ends at the support endpoint"
description: "Wide reinsurance layers integrate the third moment up to the severity's upper endpoint."
tags: [prospicio-prob, bounded-layer-moment]
generated: { by: codex/implementation, at: 2026-11-28T19:08:39+00:00 }
verified: { by: process:ci, at: 2026-11-28T19:08:39+00:00 }
sources:
  - id: regression
    resource: https://github.com/EKtheSage/prospicio/issues/1163
    title: Issue 1163 and its numerical example
---

# A wide layer over a bounded severity ends at the support endpoint

For X uniform on [0, b] and attachment a in [0, b], any limit at least b - a gives a third layer moment of (b - a)^4 / (4b). A quadrature panel extending far beyond b can place all of its nodes where survival is zero.

The regression test is in `validation/tests/prob_bounded_layer_moment.rs`.
