---
type: Finding
title: A Kumaraswamy's limited and tail moments are one incomplete beta term each, formed without a beta function, and its functions keep their digits at extreme shapes only in logarithms
description: "With z = (u / scale)^a, p = j/a and q = b + 1, E[min(X, u)^j] = E[X^j] I_z(p, q) and E[X^j; X > u] - u^j S(u) = E[X^j] I_{1-z}(q, p). Formed as that product they fail twice: the ratio is zero where z underflows (0 for a limited expected value of 0.4 at a = 1e3), and the ratio and E[X^j] each take a difference of log-gammas of size b ln b (the mean 4e-3 off at b = 1e13). The beta function cancels: the first is u^j (1 - z)^q times the continued fraction alone, and E[X^j] takes the two large log-gammas as one difference from Stirling's series. The variance cancels at a large a and a small b and is E[X]^2 exp_m1 of a mixed difference of log-gammas, a short step integrated. The distribution function and the survival function hold 1e-12 at shapes of 1e-3 and 1e3 when 1 - z is -exp_m1(a ln(u / scale)) above a half and ln(u / scale) is ln_1p of the exact distance to the top. A product whose factors leave the floats' range one at a time (scale^k with the moment on [0, 1], u^j with (1 - z)^(b + 1)) is the exponential of the summed logarithms, and below an argument of 20 the recurrence takes the log-gammas up to the series."
tags: [prospicio-prob, kumaraswamy, beta, severity, limited-moments, incomplete-beta, numerics]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-09T23:30:00Z }
verified: { by: process:ci, at: 2026-12-09T23:30:00Z }
sources:
  - id: code
    resource: ../crates/prospicio-prob/src/kumaraswamy.rs
    title: prospicio_prob::Kumaraswamy and its unit tests, run in every cargo test
  - id: fraction
    resource: ../crates/prospicio-math/src/special.rs
    title: prospicio_math::special::beta_fraction and its unit test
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
  with shapes `p = j/a` and `q = b + 1` whose whole is
  `E[X^j] = θ^j b B(1 + j/a, b) = θ^j p B(p, q)`. So
  `E[min(X, u)^j] = E[X^j] I_z(p, q)` and
  `E[X^j; X > u] - u^j S(u) = E[X^j] I_{1-z}(q, p)`.
* That is the partial moment `E[X^j; X <= u] = θ^j b B(z; 1 + j/a, b)` plus
  the rectangle `u^j S(u)`, to `1e-12` for `j` in 1 and 2 over five pairs
  of shapes, and `j ∫ x^(j-1) S(x) dx` by quadrature to `1e-12`
  (`the_limited_moments_are_the_partial_moments_and_the_rectangle`).
* The beta function cancels in the product. With `C` the continued
  fraction of the incomplete beta ratio,
  `I_x(a, b) = x^a (1 - x)^b / (a B(a, b)) C(a, b; x)`, the two terms are
  `u^j (1 - z)^q C(p, q; z)` below the centre `(p + 1) / (p + q + 2)` and
  `u^j (1 - z)^q (p/q) C(q, p; 1 - z)` above it; the other of the pair is
  `E[X^j]` less the term. `prospicio_math::special::beta_fraction` is that
  fraction in the form of DiDonato and Morris (1992, Algorithm 708), built
  from `x`, `y = 1 - x` and `a - (a + b) x`: it gives `(y^-b - 1) / (b x)` at
  `a = 1` and `1 / y` at `b = 1` to `1e-14` at a shape of `1e13`
  (`beta_fraction_gives_the_incomplete_beta_and_keeps_large_shapes`).[^fraction]
  At equal shapes `a` one float below the centre it is `sqrt(π a)` to
  `1e-7` at `a = 1e8`, and NaN at `1e10`, where it has not settled within
  its 10,000 terms; it is NaN at a shape of `1e300`, where a convergent
  leaves the floats' range (same test).
* The side of the centre is chosen by `z` below a half and by `1 - z`
  against `(q + 1) / (p + q + 2)` above. With `b = 1` and `a` of `1e-8`,
  `1e-9`, `1e-12` and `1e-15`, the limited expected value from half the
  pivot to twice it is `u (a + 1 - u^a) / (a + 1)` to `1e-13`, the whole
  mean and second moment by the layer route are `a / (a + 1)` and
  `a / (a + 2)` to `1e-13`, and the skewness is the beta's to `1e-9`
  (`a_limit_at_the_centre_has_its_parts_at_a_tiny_a`).
* A product whose factors leave the floats' range one at a time is the
  exponential of the sum of their logarithms: `θ^k` with the moment on
  `[0, 1]`, and `u^j` with `(1 - z)^q`. With `k/a` a whole number `r` the
  moment on `[0, 1]` is the product of `i / (b + i)` for `i` to `r`: at
  shapes 0.1 and `1e13` on `[0, 1e50]` the mean, the third and the fourth
  moment agree with it to `1e-11` and the skewness and the excess
  kurtosis to `1e-9`; at shapes `1e-3` and `1e3` on `[0, 1e300]` the mean,
  the variance and the standard deviation to `1e-10`, and a layer of 0.2%
  of the pivot across it is the survival function there times its width
  to `1e-5`; at `a = 1`,
  `b = 1e13` on `[0, 1e300]` the expected excess over `1e290` is
  `θ (1 - u/θ)^(b + 1) / (b + 1)` to `1e-11`; and the log density on
  `[0, 2^-997]` at a shape of `1e9` is its closed form to `1e-13`
  (`a_factor_outside_the_floats_range_leaves_the_product`).
* Where `z` underflows the limited moment is `u^j`: at `a = 1e3`, `b = 2`,
  the limited expected value at 0.4 and at 0.48 of the scale is the limit
  itself to `1e-14`, and a layer below is paid in full
  (`the_limited_moments_hold_where_the_power_underflows`).
* With `a = 1` the expected excess over `u` is
  `θ (1 - u/θ)^(b + 1) / (b + 1)`. At `b = 40` and `u = 0.99 θ` it is
  `1e-82` of the mean, and the one term agrees with it to `1e-12`
  (`the_tail_moments_do_not_cancel_near_the_top`,
  `the_expected_excess_keeps_its_digits_near_the_top`). For `b` from `1e3`
  to `1e13` and `u b` of 0.01, 1, 3 and 30, it and the limited expected
  value agree with their closed forms to `1e-13`
  (`the_limited_moments_keep_their_digits_at_a_large_b`).
* `E[X^k] = θ^k Γ(1 + r) Γ(1 + b) / Γ(1 + r + b)` with `r = k/a`. With `x`
  one more than the larger of `r` and `b` and `s` the smaller,
  `ln Γ(x) - ln Γ(x + s) = -(x - 1/2) ln_1p(s/x) - s ln(x + s) + s` and the
  difference of the two Stirling tails; from `x = 20` this replaces the two
  log-gammas, and below it the recurrence takes `x` up to 20 first,
  `ln Γ(x) - ln Γ(x + s) = ln_1p(s/x) + ln Γ(x + 1) - ln Γ(x + 1 + s)`. With a
  whole `b` the mean is the product of `1 / (1 + r/i)` for `i` to `b`, to
  `1e-15` at `a` from 40 to `2.65e6` and `b` of 3, 9 and 18, and the
  expected excess over the median at `a = 1e6`, `b = 9` agrees with the
  survival function integrated to `5e-9`
  (`the_mean_keeps_its_last_digits_at_a_large_a_and_a_small_b`). At `a = 1`
  the moments of orders 1 to 4 are
  `k! / ((b + 1) ... (b + k))` to `1e-13` for `b` up to `1e15`, and at
  `b = 1` they are `a / (a + k)` to `1e-13` for `a` down to `1e-15`
  (`the_moments_keep_their_digits_at_a_large_b_and_a_small_a`). The
  skewness and the excess kurtosis at `a = 1` agree with the beta's closed
  forms to `1e-9` for `b` from `1e7` to `1e15`
  (`the_shape_statistics_hold_at_a_large_b`).
* With `r = 1/a`, `D = ln E[X²] - 2 ln E[X]`
  `= -∫_0^b ∫_0^r ∫_0^r ψ''(1 + v + s + t) ds dt dv`, and the variance is
  `E[X]² exp_m1(D)`. With a step below a quarter integrated by the 8-point
  Gauss-Legendre rule and a longer one differenced, it is
  `a / ((a + 1)² (a + 2))` at `b = 1` to `1e-13` for `a` up to `1e12` and
  `θ² b / ((b + 1)² (b + 2))` at `a = 1` to `1e-13` for `b` down to `1e-12`
  (`the_variance_does_not_cancel_at_a_large_a_or_a_small_b`).
* The distribution function takes `z` and `1 - z` each to its own digits:
  `1 - z = -exp_m1(a ln(x/θ))` where `z` is above a half, and
  `z` as a power below in the lower half of the support and as
  `exp(a ln(x/θ))` in the upper half, where `a` multiplies the rounding
  of the ratio: with `a = 1e6` and `b = 1e3`, a part in a million below
  the top of `[0, 2500]`, `[0, 1e300]` and `[0, 1]`, the survival function
  is `exp(b ln_1p(-z))` with `z` from the exact distance to the top, to
  `1e-12`, and a part in `2^20` below it, where the scaling is exact, the
  survival function, the expected excess and the log density on
  `[0, 2500]` are those on `[0, 1]` to `1e-12`
  (`the_power_in_the_upper_half_does_not_take_the_rounded_ratio`). With
  `a = 1e3` and `x = 0.9 θ`, `z = 1.7e-46`: the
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
* As `p / b` falls to zero the quantile is `θ (p / b)^(1/a)`. Where
  `ln_1p(-p) / b` is below the smallest normal number, `1 - e^s` is `-s`
  and its logarithm `ln(-ln_1p(-p)) - ln b`: the quantile agrees with the
  power to `1e-13` at `p = 1e-312` with `b = 1e13`, at `p = 1e-30` with
  `b = 1e300`, and on both sides of the change
  (`the_quantile_of_a_small_probability_over_a_large_b`).
* The quantile is the exponential of a logarithm of size `|ln(Q/θ)|`, so
  over 2,000 consecutive floats of `p` it steps back by no more than
  `4 (1 + |ln(Q/θ)|)` units in the last place, at `a` of `1e-3`, 0.1 and 15
  (`the_quantile_is_monotone_to_the_rounding_of_its_logarithm`).
* The standard deviation is the family's own where the variance leaves
  the floats' range: `θ / sqrt(12)` to `1e-13` for the uniform on
  `[0, 1e-300]`, whose variance is zero, and `1e200` times that on `[0, 1]`
  on `[0, 1e200]`, where the variance is infinite. The variance and the
  standard deviation are NaN where `D` is below the smallest normal
  number (`b = 1`, `a` of `1e155` and `1e162`)
  (`the_standard_deviation_where_the_variance_leaves_the_range`).
* The skewness and the excess kurtosis are NaN where the power of the
  variance they divide by is below the smallest normal number: the
  excess kurtosis at shapes 0.1 and `1e9`, whose skewness holds to `1e-9`,
  and that of the uniform on `[0, 1e-80]`, which is -1.2 to `1e-9` on
  `[0, 1e-75]`
  (`the_shape_statistics_are_nan_where_a_power_of_the_variance_is_subnormal`,
  and `a_subnormal_power_of_the_variance_leaves_the_statistic_nan` in
  `prospicio_prob::shape` for the Weibull and the beta).
* A layer integral that changes from limited to tail moments at the mean
  loses a limit between the mean and the centre: at `a = 0.001`, `b = 7`
  on `[0, 2500]`, `E[min(X, u)²]` at `u = 2.5e-9` agrees with the survival
  function integrated to `1e-11` with the change at the centre
  (`a_limit_between_the_mean_and_the_centre_keeps_its_second_moment`).

# Not asserted by a test

* Before the change of 2026-12-09 (measured on Windows x86_64, the values
  the tests' comments quote): formed as `E[X^j]` times `beta_inc`, the
  limited expected value at `a = 1e3`, `b = 2` was 0 at 0.4 of the scale;
  at `a = 1` the mean was `5e-9` off at `b = 1e7`, `4e-3` at `1e13` and 77%
  at `1e15`, and the skewness 1.82 for 2 at `1e13`; `E[X²] - E[X]²` at
  `b = 1` was `1e-6` off at `a = 1e5` and 11% at `1e8`; with the layer
  integral split at the mean, the second moment above was 27% off.
* The fraction `beta_inc` sums (Numerical Recipes' `betacf`) starts with
  `1 - (a + b) x / (a + 1)`, a rounded difference when `a` is large and `x`
  near 1: with the front factor taken out but that fraction kept, the
  expected excess at `a = 1`, `b = 1e13`, `u = 3/b` was still `8e-4` off.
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
* The tail moment below the centre is `E[X^j]` less the limited moment and
  keeps a few units of `2^-52 E[X^j]` in absolute terms, which costs
  digits where `j/a` is far below 1 and the limited moment is most of the
  whole. Measured the same day against mpmath at 60 digits, after the
  recurrence: the expected excess over the median at `a = 1e6`, `3e-7` of
  the mean, `1.4e-9` off at `b = 9` and `2.3e-9` at `b = 1e3`; at
  `a = 1e5`, `b = 9`, `4e-6` of the mean, `7e-11`; at `b = 1`, `1e-14` at
  `a = 1e4`, 0.1% below the top, and `2e-11` at `a = 1e6`, 0.001% below
  it. Before the recurrence the mean itself was 19 units of `2^-52` off
  at `a = 1e6`, `b = 9` and 32 at `a = 1e5`, `b = 18.99` (0.4 across the
  series' start at `b = 19.01`), and the first of those expected excesses
  `1.6e-8` off.
* Against mpmath at 60 digits over 161 limits (`a` of `1e-3`, 0.1, 1, 15,
  `1e3`, `1e5` and `1e6`, `b` of `1e-3`, 0.5, 1, 9 and `1e3`, the quantiles
  at `1e-6`, 0.01, 0.3, 0.5, 0.9 and 0.999 that are above `1e-300` of the
  scale), the limited expected value was within `7e-15` and the expected
  excess within `1e-12` up to `a = 1e3`; a review run over other limits in
  that range reported up to `2.2e-14` for the first. The variance was
  within `8e-15` at `a = 3.9`, `b = 9` and at `a = 4`, `b = 18`, where both
  steps are long and it is the direct difference (`1e-13` and `1.8e-13`
  before the recurrence).
* The moments are right to about `2^-52` of the terms of their logarithm,
  of size `s ln(x + s)`: against mpmath, within `4e-16` at ten pairs of
  shapes with a moment of order 1, `1.4e-13` for a mean of `1.7e-241`
  (`a = 3.2e-5`, `b = 80`), `2.9e-13` for a third moment of `3.9e-304`
  (`a = 0.01`, `b = 1e3`) and `1e-12` for the mean of `4.9e-301` at shapes
  `1e-3` and `1e3` on `[0, 1e300]`, whose logarithm on `[0, 1]` is -1383.
* Before the second change of 2026-12-09 (Windows x86_64): the third
  moment at shapes 0.1 and `1e13` on `[0, 1e50]` was 0 for `2.7e-208` and
  the skewness -0.007 for 69,900; the mean at shapes `1e-3` and `1e3` on
  `[0, 1e300]` was 0 and the variance NaN; the expected excess at `a = 1`,
  `b = 1e13` on `[0, 1e300]` over `1e290` was 0 for `5.1e-148`; the log
  density on `[0, 1e-300]` was infinite from `a b = 1.8e8`; the limited
  expected value at `a = 1e-9`, `b = 1`, at the pivot, was NaN, as was the
  whole second moment by the layer route; the survival function at
  `a = 1e6`, `b = 1e3`, at 0.999999 of the scale was `4e-9` off on
  `[0, 2500]` and `5e-14` on `[0, 1]`; the quantile at `a = 1e3`,
  `b = 1e13`, `p = 1e-312` was 0 for 0.473; the standard deviation of the
  uniform on `[0, 1e-300]` was 0.
* The fraction's terms at equal shapes one float below the centre, counted
  the same day: 56 at `1e3`, 257 at `1e5`, 2,548 at `1e8`, 5,447 at `1e9`
  and 9,695 at `6e9`, about `5.5 a^(1/3)`; a tenth below the centre, 2 to
  18 for shapes from 10 to `1e13`.
* Over 2,000 consecutive floats of `p` around 0.5 the quantile stepped
  back 40 times at `a = 1e-3`, `b = 1`, by up to `2.3e-13` of itself
  (`Q = 9e-302`), 40 times at `a = 0.1` by up to `2.7e-15`, and 3 times at
  `a = 15` by one unit in the last place.
* Two limits are the shared quadrature's (`severity::survival_moment`)
  and the same for `Beta`: `layer_third_moment` from the ground up to the
  median was `1.4e-5` off at `a = 1e5`, `b = 9`, and `1.1e-5` off at
  `a = 1e5`, `b = 1` for the limit 0.99999, where `Beta::new(1e5, 1, 1)`
  returns the same value and the closed form is `u³ - 3 u^(a + 3) / (a + 3)`;
  the second moment of the layer above 0.999999 at shapes 1 and 0.5 was
  `9.9e-6` off `(8/15) 1e-15`, where `Beta::new(1, 0.5, 1)` agrees with
  it to 12 digits.

[^code]: `crates/prospicio-prob/src/kumaraswamy.rs`
[^validation]: `validation/tests/probability_kumaraswamy.rs`
[^fraction]: `crates/prospicio-math/src/special.rs`
[^note]: `docs/design/distributions.md`
