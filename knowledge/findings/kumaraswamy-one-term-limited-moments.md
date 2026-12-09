---
type: Finding
title: A Kumaraswamy's limited and tail moments are one incomplete beta term each, and its functions keep their digits at extreme shapes only in logarithms
description: "With z = (u / scale)^a, E[min(X, u)^j] = E[X^j] I_z(j/a, b + 1) and E[X^j; X > u] - u^j S(u) = E[X^j] I_{1-z}(b + 1, j/a), which is the partial moment scale^j b B(z; 1 + j/a, b) plus u^j S(u) to 1e-12 without that sum's cancellation: at shapes 1 and 40 the expected excess over 99% of the scale, 1e-82 of the mean, agrees with its closed form to 1e-12. The distribution function, the survival function and the quantile hold 1e-12 at shapes of 1e-3 and 1e3 when 1 - z is -exp_m1(a ln(u / scale)) above a half and ln(u / scale) is ln_1p of the exact distance to the top; the logarithm of the rounded ratio is off by more than 1e-6 a part in 1e12 below the top."
tags: [prospicio-prob, kumaraswamy, beta, severity, limited-moments, incomplete-beta, numerics]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-09T22:00:00Z }
verified: { by: process:ci, at: 2026-12-09T22:00:00Z }
sources:
  - id: code
    resource: ../crates/prospicio-prob/src/kumaraswamy.rs
    title: prospicio_prob::Kumaraswamy and its unit tests, run in every cargo test
  - id: validation
    resource: ../validation/tests/probability_kumaraswamy.rs
    title: The inverse pair over a grid of shapes, the beta at a = 1 and b = 1, limited expected values against the survival function integrated
  - id: note
    resource: ../docs/design/distributions.md
    title: Design note, the Kumaraswamy's decisions
---

# Facts

Each fact here is asserted by a unit test of `prospicio_prob::kumaraswamy`
or by `validation/tests/probability_kumaraswamy.rs`, both run by CI.[^code][^validation]
What no test asserts is in the last section and in the
design note.[^note]

* On `[0, θ]` with `z = (x / θ)^a`, the survival function is `(1 - z)^b`.
  Substituting `w = (x / θ)^a` in `j ∫_0^u x^(j-1) S(x) dx` gives
  `θ^j (j/a) ∫_0^z w^(j/a - 1) (1 - w)^b dw`, an incomplete beta integral
  with shapes `j/a` and `b + 1` whose whole is `E[X^j] = θ^j b B(1 + j/a, b)`.
  So `E[min(X, u)^j] = E[X^j] I_z(j/a, b + 1)` and
  `E[X^j; X > u] - u^j S(u) = E[X^j] I_{1-z}(b + 1, j/a)`.
* That is the partial moment `E[X^j; X <= u] = θ^j b B(z; 1 + j/a, b)` plus
  the rectangle `u^j S(u)`, to `1e-12` for `j` in 1 and 2 over five pairs
  of shapes, and `j ∫ x^(j-1) S(x) dx` by quadrature to `1e-12`
  (`the_limited_moments_are_the_partial_moments_and_the_rectangle`).
* With `a = 1` the expected excess over `u` is
  `θ (1 - u/θ)^(b + 1) / (b + 1)`. At `b = 40` and `u = 0.99 θ` it is
  `1e-82` of the mean, and the one term agrees with it to `1e-12`
  (`the_tail_moments_do_not_cancel_near_the_top`,
  `the_expected_excess_keeps_its_digits_near_the_top`).
* The incomplete beta function is called with `z` and `1 - z` each to its
  own digits: `1 - z = -exp_m1(a ln(x/θ))` where `z` is above a half, and
  `z` as a power below. With `a = 1e3` and `x = 0.9 θ`, `z = 1.7e-46`: the
  distribution function is `b z` to `1e-12` for `b` of `1e-3`, 1 and `1e3`,
  where `1 - (1 - z)^b` from the powers is zero
  (`the_powers_keep_their_digits_at_extreme_shapes`).
* `ln(x/θ)` in the upper half of the support is `ln_1p((x - θ)/θ)`: the
  difference is exact, and the ratio rounds to a part in `1e16`. A part in
  `1e12` below the top of `[0, 3]` with `a = 1e-3` and `b = 2`, the
  survival function is right to `1e-12`, and the same formula on the
  logarithm of the rounded ratio is off by more than `1e-6` (same test).
* `F(Q(p)) = p` and `Q(F(x)) = x` hold to `1e-12` over shapes from 0.2 to
  50 where each is well conditioned: with `e = x f(x) / F(x)`, the first
  where `e <= 1` and the second where `e >= 1`.

# Not asserted by a test

* A rounding of `x` moves `F(Q(p))` by `e` units in the last place and a
  rounding of `F` moves `Q(F(x))` by `1 / e`, so one of the two
  compositions cannot hold where `e` is far from 1: at `a = 50`,
  `b = 0.2`, `p = 0.99`, the quantile is `2e-12` of the scale below the top
  (`1 - z = 0.01^5`, over `a`) and `e = a b z (1 - z)^(b - 1) / F` is about
  `1e9`.
* On Windows x86_64 on 2026-12-09, `Beta::new(1.0, 40.0, 100.0)`, the same
  distribution, gave the expected excess over 99 within `1.9e-10` of the
  closed form: its tail moment is the difference of `E[X; X > u]` and
  `u S(u)`.
* The one term loses digits too where `j/a` is far below 1 and `z` is
  small, since it is then one less an incomplete beta near 1: measured the
  same day, `8e-13` at `a = 1e4`, `b = 1`, 0.1% below the top, and `4e-11`
  at `a = 1e6`, 0.001% below it.

[^code]: `crates/prospicio-prob/src/kumaraswamy.rs`
[^validation]: `validation/tests/probability_kumaraswamy.rs`
[^note]: `docs/design/distributions.md`
