---
type: Finding
title: ESG path dimensions and allocation limits
description: Scenario simulation rejects output shapes whose element counts or byte layouts cannot be represented.
tags: [aggregate, numerical-methods]
generated: { by: codex/local-session, at: 2026-11-28T12:00:00Z }
verified: { by: process:ci, at: 2026-11-28T12:00:00Z }
sources:
  - id: regression
    resource: ../validation/tests/aggregate_esg_scenario_dimensions.rs
    title: Regression tests
---

# ESG path dimensions and allocation limits

Each path includes the initial time point. The observation count is `paths * (years * steps_per_year + 1)`, and the bond-price count multiplies this by the number of maturities. A representable element count can exceed the `isize::MAX` byte limit for a `Vec<f64>`. Both layouts must be checked before reserving either vector.
