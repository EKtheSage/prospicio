//! The Kumaraswamy distribution on `[0, θ]` (#1337): its distribution
//! function and quantile as inverses of each other over a grid of shapes,
//! the two cases in which it is a beta distribution, and its limited
//! expected values against the survival function integrated. No reference
//! file: every value is a closed form, another family or a quadrature here.

use prospicio_math::integrate::gauss_legendre;
use prospicio_prob::{Beta, Dist, Distribution, Kumaraswamy, Severity};

const SHAPES: [f64; 6] = [0.2, 0.5, 1.0, 2.0, 7.0, 50.0];

/// `∫_lo^hi f` on panels that halve towards both ends, 60 times each, so
/// that an end where `f` has an unbounded derivative (a power below 1) is
/// resolved; what is left beyond the last panel is `2^-61` of the range.
fn integral(f: &dyn Fn(f64) -> f64, lo: f64, hi: f64) -> f64 {
    let panel = |from: f64, to: f64| {
        (0..8)
            .map(|i| {
                let at = |k: i32| from + (to - from) * f64::from(k) / 8.0;
                gauss_legendre(|x| Ok::<_, ()>(f(x)), at(i), at(i + 1)).unwrap()
            })
            .sum::<f64>()
    };
    let half = 0.5 * (hi - lo);
    (1..=60)
        .map(|k| {
            let (near, far) = (half * 0.5f64.powi(k), half * 0.5f64.powi(k - 1));
            panel(lo + near, lo + far) + panel(hi - far, hi - near)
        })
        .sum()
}

/// Each composition is asserted where it is well conditioned. With
/// `e = x f(x) / F(x)`, the relative change of `F` per relative change of
/// `x`, a rounding of `x` moves `F(Q(p))` by `e` units in the last place
/// and a rounding of `F` moves `Q(F(x))` by `1 / e`. Near the top with
/// `b < 1` the density is unbounded and `x` cannot hold the digits of `p`
/// (at `a = 50`, `b = 0.2`, `p = 0.99`, `e` is about `1e9`); where `F` is
/// flat, `p` cannot hold those of `x`. So `F(Q(p)) = p` is asserted where
/// `e <= 1` and `Q(F(x)) = x` where `e >= 1`, each to `1e-12`.
#[test]
fn the_distribution_function_and_the_quantile_are_inverse() {
    let (mut forward, mut backward) = (0, 0);
    for a in SHAPES {
        for b in SHAPES {
            let d = Kumaraswamy::new(a, b, 2500.0).unwrap();
            let elasticity = |x: f64| d.ln_pdf(x).exp() * x / d.cdf(x);
            for p in [
                1e-9, 1e-6, 1e-4, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.9999,
            ] {
                let x = d.quantile(p).unwrap();
                assert!((0.0..=2500.0).contains(&x), "{a} {b} {p}: {x}");
                if x > 0.0 && x < 2500.0 && elasticity(x) <= 1.0 {
                    assert!((d.cdf(x) / p - 1.0).abs() < 1e-12, "{a} {b} {p}");
                    forward += 1;
                }
            }
            for share in [1e-9, 1e-4, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.9999] {
                let x = 2500.0 * share;
                let p = d.cdf(x);
                assert!((d.survival(x) + p - 1.0).abs() < 1e-14, "{a} {b} {x}");
                if p > 0.0 && p < 1.0 && elasticity(x) >= 1.0 {
                    let back = d.quantile(p).unwrap();
                    assert!((back / x - 1.0).abs() < 1e-12, "{a} {b} {x}");
                    backward += 1;
                }
            }
            // Through the enum, the same numbers.
            let any = Dist::from(d);
            assert_eq!(any.quantile(0.3).unwrap(), d.quantile(0.3).unwrap());
            assert_eq!(any.cdf(700.0), d.cdf(700.0));
            assert_eq!(d.quantile(0.0).unwrap(), 0.0);
            assert_eq!(d.quantile(1.0).unwrap(), 2500.0);
        }
    }
    // Both kinds of point are met many times over the grid. Where `e` is 1
    // exactly (the uniform, shapes 1 and 1) rounding decides the side, so
    // the counts may differ by a few between platforms.
    assert!(forward > 100 && backward > 100, "{forward} {backward}");
}

/// The closed values on a case worked by hand: shapes 2 and 3 on
/// `[0, 10]`. At `x = 5`, `z = 1/4` and `F = 1 - (3/4)³ = 37/64`; the
/// median has `1 - z = 2^(-1/3)`; and
/// `E[X] = 10 * 3 B(3/2, 3) = 30 Γ(3/2) Γ(3) / Γ(9/2) = 32/7`, since
/// `Γ(9/2) = (7/2)(5/2)(3/2) Γ(3/2)`.
#[test]
fn shapes_two_and_three_by_hand() {
    let d = Kumaraswamy::new(2.0, 3.0, 10.0).unwrap();
    assert!((d.cdf(5.0) - 37.0 / 64.0).abs() < 1e-14);
    assert!((d.survival(5.0) - 27.0 / 64.0).abs() < 1e-14);
    assert!((d.quantile(37.0 / 64.0).unwrap() - 5.0).abs() < 1e-13);
    let median = 10.0 * (1.0 - 0.5f64.powf(1.0 / 3.0)).sqrt();
    assert!((d.quantile(0.5).unwrap() - median).abs() < 1e-13);
    assert!((d.mean() - 32.0 / 7.0).abs() < 1e-13);
    // `E[X²] = 100 * 3 B(2, 3) = 300 / 12 = 25`.
    assert!((d.variance() - (25.0 - (32.0f64 / 7.0).powi(2))).abs() < 1e-12);
}

/// `a = 1` gives the beta distribution with shapes 1 and `b`, and `b = 1`
/// the power distribution `F(x) = (x / θ)^a`, the beta with shapes `a` and
/// 1: the distribution function, the quantile, the mean, the variance, the
/// limited expected value and a layer agree to `1e-10`.
#[test]
fn shape_one_is_a_beta() {
    for shape in SHAPES {
        for (k, beta) in [
            (
                Kumaraswamy::new(1.0, shape, 400.0).unwrap(),
                Beta::new(1.0, shape, 400.0).unwrap(),
            ),
            (
                Kumaraswamy::new(shape, 1.0, 400.0).unwrap(),
                Beta::new(shape, 1.0, 400.0).unwrap(),
            ),
        ] {
            let close = |got: f64, want: f64, what: &str| {
                assert!(
                    (got / want - 1.0).abs() < 1e-10,
                    "{what}, shape {shape}: {got} against {want}"
                );
            };
            for x in [2.0, 40.0, 150.0, 320.0, 396.0] {
                close(k.cdf(x), beta.cdf(x), "cdf");
                close(k.survival(x), beta.survival(x), "survival");
                close(k.lev(x), beta.lev(x), "lev");
            }
            for p in [0.01, 0.3, 0.5, 0.9, 0.999] {
                close(
                    k.quantile(p).unwrap(),
                    beta.quantile(p).unwrap(),
                    "quantile",
                );
            }
            close(k.mean(), beta.mean(), "mean");
            close(k.variance(), beta.variance(), "variance");
            // A layer below the mean, one across it and one from zero.
            for (limit, attachment) in [(80.0, 120.0), (300.0, 10.0), (400.0, 0.0)] {
                close(
                    k.layer(limit, attachment),
                    beta.layer(limit, attachment),
                    "layer",
                );
            }
        }
    }
    // The power distribution in closed form: `E[min(X, u)]` is
    // `u - u^(a+1) / ((a + 1) θ^a)`.
    let power = Kumaraswamy::new(3.0, 1.0, 400.0).unwrap();
    let want = 100.0 - 100f64.powi(4) / (4.0 * 400f64.powi(3));
    assert!((power.lev(100.0) / want - 1.0).abs() < 1e-13);
}

/// `E[min(X, u)] = ∫_0^u S(x) dx`, with the survival function integrated
/// numerically, and `lev(u) + stop_loss(u) = mean`, over the grid of
/// shapes and limits across the support.
#[test]
fn the_limited_expected_value_is_the_survival_function_integrated() {
    for a in SHAPES {
        for b in SHAPES {
            let d = Kumaraswamy::new(a, b, 2500.0).unwrap();
            let mean = d.mean();
            for share in [0.001, 0.05, 0.3, 0.6, 0.9, 0.999] {
                let u = 2500.0 * share;
                let numeric = integral(&|x| d.survival(x), 0.0, u);
                let lev = d.lev(u);
                assert!((lev / numeric - 1.0).abs() < 1e-10, "{a} {b} {u}");
                let total = lev + d.stop_loss(u);
                assert!((total / mean - 1.0).abs() < 1e-12, "{a} {b} {u}");
                // A layer is the difference of two limited values.
                let layer = d.layer(500.0, u);
                let want = integral(&|x| d.survival(x), u, (u + 500.0).min(2500.0));
                assert!(
                    (layer - want).abs() < 1e-10 * mean,
                    "{a} {b} {u}: {layer} against {want}"
                );
            }
            assert_eq!(d.lev(2500.0), mean);
            assert_eq!(d.lev(f64::INFINITY), mean);
            assert_eq!(d.stop_loss(2500.0), 0.0);
            assert_eq!(d.lev(-3.0), -3.0);
        }
    }
}

/// With `a = 1` the survival function is `(1 - x / θ)^b`, so the expected
/// excess over `u` is `θ (1 - u / θ)^(b + 1) / (b + 1)`. At `b = 40` and
/// `u = 0.99 θ` that is `1e-82` of the mean, and the tail moment, one
/// incomplete beta term, holds it to its digits.
#[test]
fn the_expected_excess_keeps_its_digits_near_the_top() {
    for (b, u) in [(40.0, 396.0), (2.5, 399.99), (0.3, 200.0), (40.0, 20.0)] {
        let d = Kumaraswamy::new(1.0, b, 400.0).unwrap();
        // The difference first: it is exact, where `1 - u / θ` rounds.
        let y: f64 = (400.0 - u) / 400.0;
        let want = 400.0 * y.powf(b + 1.0) / (b + 1.0);
        assert!((d.stop_loss(u) / want - 1.0).abs() < 1e-12, "{b} {u}");
        let layer = d.layer(f64::INFINITY, u);
        assert!((layer / want - 1.0).abs() < 1e-12, "{b} {u}");
    }
}

/// Shapes of a thousand and of a thousandth, against closed forms on
/// `[0, θ]`. With `b = 1`, `S = 1 - (x / θ)^a`, so
/// `E[min(X, u)] = u (a + 1 - (u / θ)^a) / (a + 1)`, the bracket's
/// `1 - (u / θ)^a` as `-exp_m1(a ln(u / θ))`. With `a = 1`,
/// `S = (1 - x / θ)^b`, so `E[(X - u)+] = θ y^(b + 1) / (b + 1)` with
/// `y = 1 - u / θ`, and `E[min(X, u)]` is `θ / (b + 1)` less it. At
/// `a = 1e3` the power `(u / θ)^a` underflows to zero from `u = 0.4 θ` down,
/// where the limited expected value is `u`.
#[test]
fn the_limited_expected_value_holds_at_shapes_of_a_thousand_and_a_thousandth() {
    let scale = 2500.0;
    let close = |got: f64, want: f64, what: &str| {
        assert!((got / want - 1.0).abs() < 1e-12, "{what}: {got} {want}");
    };
    for a in [1e-3, 1e3] {
        let d = Kumaraswamy::new(a, 1.0, scale).unwrap();
        let lev = |u: f64| u * (a - (a * (u / scale).ln()).exp_m1()) / (a + 1.0);
        for share in [1e-6, 0.02, 0.4, 0.9, 0.999] {
            let u = scale * share;
            let what = format!("a = {a}, u = {u}");
            close(d.lev(u), lev(u), &what);
            close(d.lev(u) + d.stop_loss(u), d.mean(), &what);
            close(d.layer(0.5 * u, 0.5 * u), lev(u) - lev(0.5 * u), &what);
        }
        close(d.mean(), scale * a / (a + 1.0), "mean");
    }
    assert_eq!(Kumaraswamy::new(1e3, 2.0, scale).unwrap().lev(1000.0), 1000.0);
    // At `b = 1e3` the loss is within a few thousandths of the scale from
    // zero, and the expected excess underflows near the top.
    for (b, shares) in [
        (1e-3, [1e-6, 0.02, 0.4, 0.9, 0.999]),
        (1e3, [1e-6, 1e-4, 0.002, 0.02, 0.4]),
    ] {
        let d = Kumaraswamy::new(1.0, b, scale).unwrap();
        for share in shares {
            let u = scale * share;
            let what = format!("b = {b}, u = {u}");
            // In the upper half the difference `θ - u` is exact, where
            // `1 - u / θ` rounds; in the lower half `ln_1p` keeps `u / θ`.
            let ln_y = if share > 0.5 {
                ((scale - u) / scale).ln()
            } else {
                (-u / scale).ln_1p()
            };
            let ln_power = (b + 1.0) * ln_y;
            close(d.stop_loss(u), scale * ln_power.exp() / (b + 1.0), &what);
            close(d.lev(u), -scale * ln_power.exp_m1() / (b + 1.0), &what);
        }
        close(d.mean(), scale / (b + 1.0), "mean");
    }
}
