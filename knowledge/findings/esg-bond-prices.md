---
type: Finding
title: Short-rate bond prices at numerical boundaries
description: Vasicek bond prices remain accurate near zero mean reversion.
tags: [aggregate, numerical-methods]
generated: { by: codex/local-session, at: 2026-11-28T12:00:00Z }
verified: { by: process:ci, at: 2026-11-28T12:00:00Z }
sources:
  - id: regression
    resource: ../validation/tests/aggregate_esg_vasicek_bonds.rs
    title: Regression tests
---

# Short-rate bond prices at numerical boundaries

At speed 1e-10, initial and long-run rates 0.03 and volatility 0.01, a one-year Vasicek bond costs 0.9704617077755176. The zero-reversion limit is exp(-r*t + sigma^2*t^3/6), from the integrated Brownian short rate.

For a = 25, b = r = 0.03 and sigma = 0.1, the 30-year CIR bond price is 0.40657258115137265. Scaling the affine denominator by exp(-h*t) removes the overflowing exponential. See `validation/tests/aggregate_esg_cir_bonds.rs`.
