---
type: Finding
title: A valuation cutoff on annual origins and quarterly development
description: Quarterly ages from different annual origins can fall in the same valuation month.
tags: [reserving, triangle, valuation]
status: stable
generated: { by: codex/local-session, at: 2026-12-12T07:47:00Z }
verified: { by: process:ci, at: 2026-12-12T09:18:00Z }
sources:
  - id: dates
    resource: ../validation/tests/reserving_as_at.rs
    title: RAA and quarterly valuation cutoff tests
---

At March 2021 the observation at 15 months for origin year 2020 and
the one at 3 months for 2021 both belong to the latest diagonal. A cut
that removes empty ages must preserve their original month numbers.
Their positions in the shortened vector do not determine the valuation
dates.[^dates]

[^dates]: Annual origins with quarterly development in the valuation tests.
