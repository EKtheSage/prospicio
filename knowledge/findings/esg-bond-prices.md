---
type: Finding
title: Short-rate bond prices at numerical boundaries
description: Vasicek and Hull-White bond prices remain accurate near zero mean reversion, Hull-White's tending to Ho-Lee's.
tags: [aggregate, numerical-methods]
generated: { by: codex/local-session, at: 2026-11-28T12:00:00Z }
verified: { by: process:ci, at: 2026-11-28T12:00:00Z }
sources:
  - id: regression
    resource: ../validation/tests/aggregate_esg_vasicek_bonds.rs
    title: Regression tests
  - id: stability
    resource: ../validation/tests/aggregate_esg_stability.rs
    title: Hull-White and Svensson stability tests
---

# Short-rate bond prices at numerical boundaries

At speed 1e-10, initial and long-run rates 0.03 and volatility 0.01, a one-year Vasicek bond costs 0.9704617077755176. The zero-reversion limit is exp(-r*t + sigma^2*t^3/6), from the integrated Brownian short rate.

Hull-White's closed-form variance of the integrated factor, `s2/a^2 [t + 2/a e^(-a t) - 1/(2a) e^(-2 a t) - 3/(2a)]`, loses about `3/(a t)^3` ulps: on a flat 3% annual curve with sigma = 0.05, the bond from year 5 to year 10 at x = 0 cost 0.8626087843841639 at a = 1e-8, exactly the forward ratio `P(0,10)/P(0,5) = 1.03^-5` with the convexity lost, instead of Ho-Lee's `1.03^-5 exp(-sigma^2 t tau (t + tau) / 2) = 0.6310980683`. Writing the variance as `s2 t^3 r(a t)`, with `r` summed as `sum_(n>=3) (-1)^(n+1) (2^(n-1) - 2) x^(n-3) / n!` below `x = 1/2`, gives the 120-digit decimal value to 1e-13 at every speed from 0.5 to 1e-12 and Ho-Lee's to about `a` beyond.

The step covariances of correlated factors and their integrals (`ρ ∫ f g` of their kernels) cancel in the same way: at a = 1e-8 and a monthly step the closed form for two integrals gave 0.139 for `Δ³/3 = 1.93e-4`. Each closed form is used only where it loses at most a digit, and the 8-point Gauss-Legendre rule when every speed times the step is below 1; every pair of kernels then matches a 4096-panel reference to 1e-13 for speeds times the step from 1e-300 to 200.

For a = 25, b = r = 0.03 and sigma = 0.1, the 30-year CIR bond price is 0.40657258115137265. Scaling the affine denominator by exp(-h*t) removes the overflowing exponential. See `validation/tests/aggregate_esg_cir_bonds.rs`.
