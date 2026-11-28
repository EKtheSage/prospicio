---
type: Finding
title: "A shared paid pattern requires common segment maturities"
description: "Incurred-basis discounting checks the development ages before sharing a paid pattern across segments."
tags: [prospicio-reserving, shared-pattern-ages]
generated: { by: codex/implementation, at: 2026-11-28T19:04:06+00:00 }
verified: { by: process:ci, at: 2026-11-28T19:04:06+00:00 }
sources:
  - id: regression
    resource: https://github.com/EKtheSage/prospicio/issues/1162
    title: Issue 1162 and its numerical example
---

# A shared paid pattern requires common segment maturities

Four shares on ages [12, 24, 36, 48] describe different payments from the same shares on [24, 36, 48, 60]. A joint incurred-basis fit can share a payment pattern only when the age grids match, including a fitted tail age. Each segment can still be discounted on its own grid.

The regression test is in `validation/tests/reserving_shared_pattern_ages.rs`.
