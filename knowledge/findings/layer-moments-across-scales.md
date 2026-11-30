---
type: Finding
title: "Layer moments need panels at the loss's own scale, centred moments far from zero, and NaN guards before clamps"
description: "A wide layer's third moment, a far truncated window's layer variance and a shifted mixture's variance each lose all precision unless computed on the right scale; f64::max turns a NaN attachment into zero."
tags: [prospicio-prob, layer-moments, truncated, mixture, nan]
generated: { by: claude/implementation, at: 2026-11-29T12:00:00+00:00 }
verified: { by: process:ci, at: 2026-11-29T12:00:00+00:00 }
sources:
  - id: regression
    resource: https://github.com/EKtheSage/prospicio/blob/main/validation/tests/distributions_layer_stability.rs
    title: The regression tests for layer moments across scales
---

# Layer moments need panels at the loss's own scale

Four findings from the 0.5.0 probability fixes:

- **One quadrature panel misses the loss.** `3 ∫ (x - a)² S(x) dx` over `[0, 1e8]` for a gamma with scale 2 puts all eight Gauss-Legendre nodes where `S` is zero, and the adaptive rule converges at once on 0 (the true value is 48). Clamping the end to `quantile(1.0)` (#1163) helps only bounded families. Panels that start at a quarter of the mean excess `stop_loss(a) / S(a)` (or of the distance to the quantile where `S` has halved) and double from there resolve every scale. The same integrands need an absolute floor and a budget on the halving: a survival function formed as a difference, as a truncated one is, has rounding noise that a purely relative test chases to depth 40, about 2^40 panels.
- **A truncated window far from zero.** For a truncated severity, the layer loss is a constant `c` (the part below the window) plus `Z`, the loss clamped to the window. So `Var = Var(Z)` and `E[Y²] = Var(Z) + (c + E[Z])²`, sums that do not cancel. On a window narrow against its distance from zero, or whose probability is small against `S(upper)`, the moments of `Z` are integrated in distance from its median, as #1164 did for the whole window. An exponential with mean `1e4` on `(1e6, 1e6 + 10]` had `layer_variance(inf, 0)` of 8.33349609 against 8.33333292. The task's example with mean `1e-4` cannot be built: `S(1e6)` underflows and the window has no probability.
- **A mixture's variance.** `Σ w (σ² + μ²) - m²` is `inf - inf = NaN` with a component of infinite mean, and cancels to 0 for unit-width pieces near `1e8` (true variance 1/3). The law of total variance, `Σ w σ² + Σ w (μ - m)²`, with an infinite-mean guard, gives `inf` and 1/3 to about `1e-8`, which is what the components' means near `1e8` can carry.
- **`f64::max` drops NaN.** `NaN.max(0.0)` is `0.0` (IEEE maxNum), so clamping an attachment priced a NaN layer as one from zero (`layer_third_moment(10, NaN)` gave 42.0). Every layer method now returns NaN for a NaN argument before it clamps.
