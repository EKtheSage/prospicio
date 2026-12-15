---
type: Finding
title: The shared quadrature of a survival function over an infinite range can lose the power law it carries on beyond its cut, and from a start far up a light tail it adds one that is not there
description: "severity::survival_piece integrates j u^(j-1) S(a + u) over an infinite range on doubling panels, stops where S has fallen to the larger of 1e-250 S(a) and 2.2e-308, and carries the integrand on as a power law from the ratio of its last two octaves. Under a power tail S ~ x^(1/k) (Hosking's k < 0) that part is (cut / S(a))^(1 + j k) of the integral. Measured on the kappa distribution against mpmath, 18,690 values: it was lost for some arguments (a second moment 56% low at k = -0.4995, h = 0.5; a third 3.3e-3 low at k = -0.33, h = -1; a second 8.2e-10 low at k = -0.42 from the point where S is 1e-250), every large error equal to that part to two digits, and infinite for a moment that exists where 1 + j k is about 1e-7 and below. From a start where S is below about 1e-270 under a light tail there are too few octaves before the cut and a tail is added that is not there (the exponential's expected excess 6e-8 off from 670 scales, 2% off from 700). Where (1 + j k) ln(S(a) / cut) is at least ln 1e12 and S(a) at least 1e-260, all 9,498 values are right to 4e-13."
tags: [prospicio-prob, severity, quadrature, heavy-tail, kappa, numerics]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-10T12:00:00Z }
sources:
  - id: code
    resource: ../crates/prospicio-prob/src/severity.rs
    title: severity::survival_piece and decaying_with, the branch for an infinite extent
  - id: kappa
    resource: ../crates/prospicio-prob/src/kappa.rs
    title: prospicio_prob::Kappa, the rule in excess_moment and the unit tests of the values it keeps and refuses
  - id: note
    resource: ../docs/design/distributions.md
    title: Design note, the kappa's severity paragraph
---

# What the quadrature does

`severity::survival_piece` integrates `j u^(j-1) S(a + u)` over an infinite
range on panels that double. It treats `S` as zero from
`cut = max(1e-250 S(a), 2.2e-308)` down, and when the integrand has faded
there (and not ended, as at the end of a support) it replaces the octave
in which it faded by a geometric series from the octave before it, with
the ratio of the last two whole octaves.[^code] Under a power tail,
`S(x) ~ x^(1/k)` with Hosking's `k < 0` (tail index `-1/k`), the part
beyond the cut is `(cut / S(a))^(1 + j k)` of the integral from `a`: all
but nothing for `1 + j k` of 0.1 from the bulk (`1e-25`), 3% for 0.006 and
most of it near the order at which the moment ceases to exist.

# What was measured

On `prospicio_prob::Kappa`, whose expected excess and layer moments
without a limit went through this branch, against mpmath at 60 digits (the
series of `S` in `w = (1 - k x)^(1/k)` integrated term by term, which a
direct quadrature confirms), 18,690 values over `k` from just above -1 to 0,
`h` from -50 to 1, orders 1 to 3 and starts from the lower end to the
point where `S` is `1e-400`:[^kappa][^note]

- The carried part is right to rounding for most arguments and lost for
  some, with no pattern found in the shapes: of 504 values with `1 + j k`
  between 0.0178 and 0.0316, five were off by more than `1e-9` and the
  median error was `6e-16`. Each large error is the carried part to two
  digits: a second moment `1743.94` for `3994.01` at `k = -0.4995`,
  `h = 0.5` (`10^(-250 * 0.001) = 0.56` lost), a third `3.3e-3` low at
  `k = -0.33`, `h = -1`, a second `1.0e-5` low at `k = -0.49`, `h = -1`.
- From a start up the tail the cut is `2.2e-308` and not `1e-250 S(a)`
  once `S(a)` is below `2.2e-58`, so the part is larger: a second moment
  `8.2e-10` low at `k = -0.42` from the point where `S` is `1e-250`
  (`(2.2e-58)^0.16 = 6e-10`).
- With `1 + j k` of about `1e-7` and below the ratio of the octaves is
  read as a divergent series, and the result is infinite for a moment that
  exists: an expected excess of plus infinity under a mean of `1e7`.
- Under a light tail (`k = 0`, and any `k` from a start where `S` is below
  about `1e-270`) there are too few octaves before the cut, where `S` is
  not a power of the distance, and a tail is added that is not there: the
  exponential's expected excess was `6e-8` off from 670 scales, 2% off
  from 700, and its third moment from 702 infinite. From a start where
  `S` is zero in floats the result is zero, which is wrong under a heavy
  tail or a large scale (`2e-200` for the layer `1e200` xs `1e200` at
  `k = -0.5`).
- Where `(1 + j k) ln(S(a) / cut) >= ln 1e12` and `S(a) >= 1e-260`, all
  9,498 values are right to `4e-13`; of the 9,192 others, 7,895 were right
  to `1e-11`.

# What the kappa does

`Kappa` returns NaN for a moment without a limit outside that region
(from the bulk: `j k < -0.952`), and zero from a start where `S` is below
`1e-260` when the moment of the excess up to the end of the support,
`alpha^j S(a) (1 - k a)^j j! / Π (1 + i k)`, is below the smallest
positive float. Its unit tests assert the kept values against closed
forms and mpmath, and the refusals.[^kappa] A quadrature up to the point
where `S` is the power to rounding, with that closed tail from there,
would give the values that are now NaN; it is the Probability lane's open
item `[kappa-closed-tail]`.

# Not asserted by a test

The failures are measurements of 2026-12-10 on Windows x86_64 and are not
asserted by a test in CI: the kappa refuses the arguments at which they
occur. No other family was measured. A severity that reaches this branch
with a power tail and an order close to the last that exists (a wrapper
over a heavy-tailed family, a custom severity) has the same exposure.

[^code]: `crates/prospicio-prob/src/severity.rs`
[^kappa]: `crates/prospicio-prob/src/kappa.rs`
[^note]: `docs/design/distributions.md`
