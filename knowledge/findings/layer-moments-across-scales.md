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

Six findings from the 0.5.0 probability fixes:

- **One quadrature panel misses the loss.** `3 ∫ (x - a)² S(x) dx` over `[0, 1e8]` for a gamma with scale 2 puts all eight Gauss-Legendre nodes where `S` is zero, and the adaptive rule converges at once on 0 (the true value is 48). Clamping the end to `quantile(1.0)` (#1163) helps only bounded families. Panels that start at a quarter of the mean excess `stop_loss(a) / S(a)` (or of the distance to the quantile where `S` has halved) and double from there resolve every scale. The same integrands need an absolute floor and a budget on the halving: a survival function formed as a difference, as a truncated one is, has rounding noise that a purely relative test chases to depth 40, about 2^40 panels.
- **A truncated window far from zero.** For a truncated severity, the layer loss is a constant `c` (the part below the window) plus `Z`, the loss clamped to the window. So `Var = Var(Z)` and `E[Y²] = Var(Z) + (c + E[Z])²`, sums that do not cancel. On a window narrow against its distance from zero, or whose probability is small against `S(upper)`, the moments of `Z` are integrated in distance from its median, as #1164 did for the whole window. An exponential with mean `1e4` on `(1e6, 1e6 + 10]` had `layer_variance(inf, 0)` of 8.33349609 against 8.33333292. The task's example with mean `1e-4` cannot be built: `S(1e6)` underflows and the window has no probability.
- **A mixture's variance.** `Σ w (σ² + μ²) - m²` is `inf - inf = NaN` with a component of infinite mean, and cancels to 0 for unit-width pieces near `1e8` (true variance 1/3). The law of total variance, `Σ w σ² + Σ w (μ - m)²`, with an infinite-mean guard, gives `inf` and 1/3 to about `1e-8`, which is what the components' means near `1e8` can carry.
- **`f64::max` drops NaN.** `NaN.max(0.0)` is `0.0` (IEEE maxNum), so clamping an attachment priced a NaN layer as one from zero (`layer_third_moment(10, NaN)` gave 42.0). Every layer method now returns NaN for a NaN argument before it clamps.
- **`a + limit` drops a narrow limit.** At `a = 2^54`, `ulp(a) = 4`, so `a + 1 == a` and every closed form in `a` and `a + limit` gave the layer 1 xs a of an exponential with mean 2^54 a moment of 0 (the true value is `e^-1` for each of the first three). Short of that, the difference cancels to a relative error of about `ulp(a) / limit`. A layer narrower than `1e-3 a` is now integrated in `u = x - a` over `[0, limit]` (`narrow_layer` in `severity.rs`), and the third moment clamps the width as `limit.min(upper - a)` rather than forming `(a + limit) - a`. The macro-built second moment keeps its closed form `2 (p2 - a p1)` for wider layers unless that difference is below `1e-3 p2`, which costs nothing where it does not cancel.
- **A power-law tail outlives `f64`.** `S(x) = (100 / x)^3` underflows near `x = 1e110` (`(1e-108)^3` is below the smallest subnormal), while the octaves of `3 x^2 S(x)` each add `3e6 ln 2` for ever: the doubling panels met `S = 0` and returned a finite subtotal for an infinite third moment. On an unbounded support the integrand is now cut where `S` falls below `1e-250 S(a)`, still a normal number, and the octave in which it faded is replaced by the geometric series `o r / (1 - r)` from the octave before, with `r` the ratio of the last two whole octaves (`2^(3 - alpha)` on a power law): `r >= 1 - 1e-7` is infinite. At `alpha = 3.01` about 15% of `E[X^3]` lies past `x = 1e85`, which the series recovers to `1e-8`. A support that ends from a moderate `S` is told apart by `S` half way back, and light tails stop on the falling-octave rule long before `S` is that small.
