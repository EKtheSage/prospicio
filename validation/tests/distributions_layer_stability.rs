//! Layer moments that stay accurate across scales: third moments of wide
//! finite layers over unbounded severities, truncated severities far from
//! zero, mixtures with heavy-tailed or shifted components, and NaN
//! arguments, which give NaN rather than a moment of the layer from zero.

use prospicio_prob::evt::Gpd;
use prospicio_prob::{
    Grid, Affine, Beta, Burr, Dist, Distribution, Exponential, Gamma, InverseGamma, InverseGaussian,
    Loglogistic, Lognormal, Mixture, Pareto, PolicyLimits, Severity, SeverityDist, Truncated,
    Weibull,
};

fn sev(d: impl Into<Dist>) -> SeverityDist {
    SeverityDist::try_from(d.into()).unwrap()
}

fn close(got: f64, want: f64, rel: f64) -> bool {
    (got - want).abs() <= rel * want.abs()
}

/// `E[min((X - a)+, l)^3]` of an exponential with mean `t`, from its
/// memorylessness: `S(a) 6 t³ P(3, l / t)` with `P` the regularised lower
/// incomplete gamma function.
fn exponential_third(t: f64, l: f64, a: f64) -> f64 {
    let x = l / t;
    let p3 = if x < 1.0 {
        // `e^-x Σ_{k >= 3} x^k / k!`, which does not cancel for small `x`.
        let (mut term, mut sum) = (x * x * x / 6.0, 0.0);
        for k in 4..40 {
            sum += term;
            term *= x / f64::from(k);
        }
        (-x).exp() * sum
    } else if x > 700.0 {
        1.0
    } else {
        1.0 - (-x).exp() * (1.0 + x + x * x / 2.0)
    };
    (-a / t).exp() * 6.0 * t.powi(3) * p3
}

#[test]
fn third_moment_of_a_wide_layer_keeps_the_mass_near_the_attachment() {
    let g = Gamma::new(1.0, 2.0).unwrap();
    // The task's case: every node of one panel over [0, 1e8] lands where
    // S is zero.
    assert!(close(g.layer_third_moment(1e8, 0.0), 48.0, 1e-10));
    assert!(close(g.layer_third_moment(f64::INFINITY, 0.0), 48.0, 1e-12));
    for a in [0.0, 5.0, 50.0] {
        for l in [1.0, 1e2, 1e4, 1e8, 1e12, 1e100, 1e300] {
            let want = exponential_third(2.0, l, a);
            let got = g.layer_third_moment(l, a);
            assert!(close(got, want, 1e-10), "a {a} l {l}: {got} against {want}");
        }
    }
}

#[test]
fn third_moment_of_a_wide_layer_matches_the_full_third_moment() {
    let families: Vec<(&str, Box<dyn Severity>)> = vec![
        ("lognormal", Box::new(Lognormal::new(0.0, 0.5).unwrap())),
        ("weibull", Box::new(Weibull::new(0.7, 3.0).unwrap())),
        ("pareto", Box::new(Pareto::new(100.0, 4.5).unwrap())),
        ("burr", Box::new(Burr::new(3.0, 2.0, 10.0).unwrap())),
        ("inverse gaussian", Box::new(InverseGaussian::new(5.0, 2.0).unwrap())),
        ("inverse gamma", Box::new(InverseGamma::new(5.0, 10.0).unwrap())),
    ];
    for (name, d) in &families {
        let full = d.third_moment().unwrap();
        assert!(full.is_finite(), "{name}");
        let unlimited = d.layer_third_moment(f64::INFINITY, 0.0);
        assert!(close(unlimited, full, 1e-8), "{name}: {unlimited} against {full}");
        let wide = d.layer_third_moment(1e30, 0.0);
        assert!(close(wide, full, 1e-8), "{name}: {wide} against {full}");
    }
}

#[test]
fn third_moment_resolves_two_scales_of_a_mixture() {
    let m = Mixture::new(vec![
        (0.5, Box::new(Exponential::new(1.0).unwrap()) as _),
        (0.5, Box::new(Exponential::new(1e6).unwrap()) as _),
    ])
    .unwrap();
    for (l, a) in [(1e9, 0.0), (1e12, 0.0), (10.0, 0.0), (1e9, 3.0), (1e3, 1e5)] {
        let want = 0.5 * exponential_third(1.0, l, a) + 0.5 * exponential_third(1e6, l, a);
        let got = m.layer_third_moment(l, a);
        assert!(close(got, want, 1e-9), "l {l} a {a}: {got} against {want}");
    }
}

#[test]
fn bounded_severities_keep_their_third_moment() {
    let b = Beta::new(2.0, 3.0, 1.0).unwrap();
    let full = b.third_moment().unwrap();
    for l in [1.0, 10.0, 1e8, 1e300, f64::INFINITY] {
        assert!(close(b.layer_third_moment(l, 0.0), full, 1e-10), "{l}");
    }
}

#[test]
fn nan_arguments_give_nan() {
    let gamma = || sev(Gamma::new(2.0, 500.0).unwrap());
    let severities: Vec<(&str, Box<dyn Severity>)> = vec![
        ("gamma", Box::new(Gamma::new(1.0, 2.0).unwrap())),
        ("exponential", Box::new(Exponential::new(2.0).unwrap())),
        ("lognormal", Box::new(Lognormal::new(0.0, 1.0).unwrap())),
        ("weibull", Box::new(Weibull::new(0.7, 3.0).unwrap())),
        ("pareto", Box::new(Pareto::new(100.0, 2.5).unwrap())),
        ("burr", Box::new(Burr::new(3.0, 2.0, 10.0).unwrap())),
        ("beta", Box::new(Beta::new(2.0, 3.0, 10.0).unwrap())),
        ("loglogistic", Box::new(Loglogistic::new(3.0, 10.0).unwrap())),
        ("inverse gamma", Box::new(InverseGamma::new(5.0, 10.0).unwrap())),
        ("inverse gaussian", Box::new(InverseGaussian::new(5.0, 2.0).unwrap())),
        ("gpd", Box::new(Gpd::new(0.3, 10.0).unwrap())),
        ("severity dist", Box::new(gamma())),
        (
            "truncated",
            Box::new(Truncated::new(gamma(), 100.0, 3000.0).unwrap()),
        ),
        (
            "policy limits",
            Box::new(PolicyLimits::new(gamma(), vec![500.0, 2000.0], vec![0.5, 0.5]).unwrap()),
        ),
        ("affine", Box::new(Affine::new(gamma(), 2.0, 10.0).unwrap())),
        (
            "mixture",
            Box::new(
                Mixture::new(vec![
                    (0.5, Box::new(Gamma::new(1.0, 2.0).unwrap()) as _),
                    (0.5, Box::new(Pareto::new(100.0, 2.5).unwrap()) as _),
                ])
                .unwrap(),
            ),
        ),
    ];
    let nan = f64::NAN;
    for (name, d) in &severities {
        assert!(d.lev(nan).is_nan(), "{name} lev");
        assert!(d.stop_loss(nan).is_nan(), "{name} stop_loss");
        for (l, a) in [(nan, 10.0), (10.0, nan), (nan, nan), (f64::INFINITY, nan)] {
            assert!(d.layer(l, a).is_nan(), "{name} layer {l} {a}");
            assert!(d.layer_second_moment(l, a).is_nan(), "{name} second {l} {a}");
            assert!(d.layer_variance(l, a).is_nan(), "{name} variance {l} {a}");
            assert!(d.layer_third_moment(l, a).is_nan(), "{name} third {l} {a}");
        }
        // A limit of zero or below is still an empty layer.
        assert_eq!(d.layer_third_moment(0.0, 10.0), 0.0, "{name}");
        assert_eq!(d.layer_third_moment(-1.0, 10.0), 0.0, "{name}");
    }
}

/// An exponential with mean `t` truncated to `(lower, lower + w]` is
/// `lower` plus an exponential truncated to `(0, w]`: with `x = w / t`, its
/// mean less `lower` is `w (1/2 - x/12 + x³/720)` and its variance
/// `w² (1/12 - x²/240 + x⁴/6048)`, to `O(x^5)`.
fn near_uniform(t: f64, w: f64) -> (f64, f64) {
    let x = w / t;
    let offset = w * (0.5 - x / 12.0 + x.powi(3) / 720.0);
    let var = w * w * (1.0 / 12.0 - x * x / 240.0 + x.powi(4) / 6048.0);
    (offset, var)
}

#[test]
fn truncated_layers_far_from_zero_do_not_cancel() {
    let (lower, w) = (1e6, 10.0);
    let t = Truncated::new(sev(Exponential::new(1e4).unwrap()), lower, lower + w).unwrap();
    let (offset, var) = near_uniform(1e4, w);
    assert!(close(t.mean(), lower + offset, 1e-14), "{}", t.mean());
    for got in [
        t.variance(),
        t.layer_variance(w, lower),
        t.layer_variance(f64::INFINITY, 0.0),
        t.layer_variance(1e9, 0.0),
    ] {
        assert!(close(got, var, 1e-10), "{got} against {var}");
    }
    // The layer from the lower bound: Var + (mean - lower)².
    let second = t.layer_second_moment(w, lower);
    let want = var + offset * offset;
    assert!(close(second, want, 1e-11), "{second} against {want}");
    // A layer inside the window: between the window's moments.
    let inner = t.layer_variance(4.0, lower + 3.0);
    assert!(inner > 0.0 && inner < var, "{inner}");
}

#[test]
fn truncated_layer_variances_are_never_negative() {
    let windows = [
        (Exponential::new(1e4).unwrap(), 1e6, 1e6 + 10.0),
        (Exponential::new(1e4).unwrap(), 1e6, 1e6 + 1e-3),
        (Exponential::new(1e6).unwrap(), 1e8, 1e8 + 1.0),
        (Exponential::new(1.0).unwrap(), 0.0, 1e-9),
        (Exponential::new(1.0).unwrap(), 30.0, 40.0),
    ];
    for (inner, lower, upper) in windows {
        let t = Truncated::new(sev(inner), lower, upper).unwrap();
        let w = upper - lower;
        let full = t.variance();
        assert!(full > 0.0 && full <= w * w / 4.0, "{lower} {upper}: {full}");
        for (l, a) in [
            (f64::INFINITY, 0.0),
            (w, lower),
            (0.5 * w, lower),
            (0.5 * w, lower + 0.25 * w),
            (f64::INFINITY, lower + 0.5 * w),
        ] {
            let v = t.layer_variance(l, a);
            assert!(v >= 0.0 && v <= full * (1.0 + 1e-9), "{lower} {upper} {l} {a}: {v}");
            let second = t.layer_second_moment(l, a);
            let m = t.layer(l, a);
            assert!(second >= m * m, "{lower} {upper} {l} {a}");
        }
    }
}

#[test]
fn mixture_with_an_infinite_mean_has_infinite_variance() {
    let m = Mixture::new(vec![
        (0.5, Box::new(Pareto::new(100.0, 0.8).unwrap()) as _),
        (0.5, Box::new(Gamma::new(1.0, 2.0).unwrap()) as _),
    ])
    .unwrap();
    assert_eq!(m.mean(), f64::INFINITY);
    assert_eq!(m.variance(), f64::INFINITY);
    assert_eq!(m.layer_variance(f64::INFINITY, 0.0), f64::INFINITY);
    // A finite layer has a finite variance.
    let v = m.layer_variance(1e4, 0.0);
    assert!(v.is_finite() && v > 0.0, "{v}");
    // An infinite variance with a finite mean stays infinite.
    let m = Mixture::new(vec![
        (0.5, Box::new(Pareto::new(100.0, 1.5).unwrap()) as _),
        (0.5, Box::new(Gamma::new(1.0, 2.0).unwrap()) as _),
    ])
    .unwrap();
    assert!(m.mean().is_finite());
    assert_eq!(m.variance(), f64::INFINITY);
}

#[test]
fn mixture_of_shifted_narrow_components_keeps_its_variance() {
    let piece = |lo: f64| {
        sev(Truncated::new(sev(Exponential::new(1e6).unwrap()), lo, lo + 1.0).unwrap())
    };
    let m = Mixture::from_dists(vec![(0.5, piece(1e8)), (0.5, piece(1e8 + 1.0))]).unwrap();
    // Each piece is close to uniform on a unit interval: 1/12 within and
    // 1/4 between.
    let want = 1.0 / 3.0;
    assert!(close(m.variance(), want, 1e-6), "{}", m.variance());
    assert!(
        close(m.layer_variance(f64::INFINITY, 0.0), want, 1e-6),
        "{}",
        m.layer_variance(f64::INFINITY, 0.0)
    );
    // Total variance agrees with the second moment where nothing cancels.
    let g = Mixture::new(vec![
        (0.3, Box::new(Gamma::new(2.0, 3.0).unwrap()) as _),
        (0.7, Box::new(Lognormal::new(1.0, 0.5).unwrap()) as _),
    ])
    .unwrap();
    let raw = g.layer_second_moment(f64::INFINITY, 0.0) - g.mean().powi(2);
    assert!(close(g.variance(), raw, 1e-10));
    let raw = g.layer_second_moment(5.0, 2.0) - g.layer(5.0, 2.0).powi(2);
    assert!(close(g.layer_variance(5.0, 2.0), raw, 1e-10));
}

/// A single-parameter Pareto above 100 with shape `alpha` that implements
/// only the required [`Severity`] methods, so its third moments come from
/// the default quadrature of the survival function; `cutoff`, when finite,
/// ends the support there while `quantile(1)` still reports it unbounded.
struct PowerTail {
    alpha: f64,
    cutoff: f64,
}

impl PowerTail {
    fn new(alpha: f64) -> Self {
        Self {
            alpha,
            cutoff: f64::INFINITY,
        }
    }
}

impl Distribution for PowerTail {
    fn mean(&self) -> f64 {
        100.0 * self.alpha / (self.alpha - 1.0)
    }

    fn variance(&self) -> f64 {
        f64::NAN
    }

    fn cdf(&self, x: f64) -> f64 {
        1.0 - self.survival(x)
    }

    fn survival(&self, x: f64) -> f64 {
        if x >= self.cutoff {
            0.0
        } else if x <= 100.0 {
            1.0
        } else {
            (100.0 / x).powf(self.alpha)
        }
    }

    fn quantile(&self, p: f64) -> prospicio_core::Result<f64> {
        Ok(100.0 * (1.0 - p).powf(-1.0 / self.alpha))
    }
}

impl Severity for PowerTail {
    fn lev(&self, limit: f64) -> f64 {
        if limit <= 100.0 {
            return limit;
        }
        let a1 = self.alpha - 1.0;
        100.0 + 100.0 / a1 * (1.0 - (100.0 / limit).powf(a1))
    }

    fn layer_second_moment(&self, _limit: f64, _attachment: f64) -> f64 {
        f64::NAN
    }
}

#[test]
fn power_law_third_moment_diverges_past_survival_underflow() {
    // `S(x) = (100 / x)^α` underflows near `x = 1e110`, long before the
    // octaves stop contributing: for `α <= 3` each octave adds at least as
    // much as the one before, so the third moment is infinite.
    for alpha in [2.5, 3.0] {
        let got = PowerTail::new(alpha).layer_third_moment(f64::INFINITY, 0.0);
        assert_eq!(got, f64::INFINITY, "alpha {alpha}: {got}");
    }
}

#[test]
fn power_law_third_moment_converges_past_survival_underflow() {
    // `E[X^3] = 100^3 α / (α - 3)`. Near `α = 3` much of it lies past the
    // point where `S` underflows (at `α = 3.01` about 15% beyond 1e85).
    for (alpha, rel) in [(4.0, 1e-10), (3.5, 1e-9), (3.05, 1e-8), (3.01, 1e-8)] {
        let got = PowerTail::new(alpha).layer_third_moment(f64::INFINITY, 0.0);
        let want = 1e6 * alpha / (alpha - 3.0);
        assert!(close(got, want, rel), "alpha {alpha}: {got} vs {want}");
    }
}

#[test]
fn a_support_that_ends_is_not_taken_for_a_power_law() {
    // Flat at 1 up to 1e6 (`α` tiny), then zero: the octaves grow eightfold
    // up to the end, which must not read as a divergent tail.
    let d = PowerTail {
        alpha: 1e-9,
        cutoff: 1e6,
    };
    let got = d.layer_third_moment(f64::INFINITY, 0.0);
    assert!(close(got, 1e18, 1e-6), "{got}");
    // Light tails are unchanged: `E[X^3] = 6 θ^3` for an exponential.
    let gamma = Gamma::new(1.0, 2.0).unwrap();
    let got = gamma.layer_third_moment(f64::INFINITY, 0.0);
    assert!(close(got, 48.0, 1e-12), "{got}");
}

#[test]
fn a_layer_below_the_attachment_ulp_keeps_its_moments() {
    // At `a = 2^54`, `a + 1 == a`; the layer 1 xs a of an exponential with
    // mean 2^54 has `E[Y^k] = e^-1` to within `2^-54` for every `k`.
    let a = 2.0f64.powi(54);
    let want = (-1.0f64).exp();
    let exponential = Exponential::new(a).unwrap();
    let gamma = Gamma::new(1.0, a).unwrap();
    let severities: [(&str, &dyn Severity); 2] =
        [("exponential", &exponential), ("gamma", &gamma)];
    for (name, d) in severities {
        let got = [
            d.layer(1.0, a),
            d.layer_second_moment(1.0, a),
            d.layer_third_moment(1.0, a),
        ];
        for (k, m) in got.into_iter().enumerate() {
            assert!(close(m, want, 1e-12), "{name} moment {}: {m}", k + 1);
        }
    }
}

#[test]
fn narrow_layers_at_the_median_keep_their_moments() {
    // For `l = 1e-10 a`, `E[Y^k] = l^k S(a) (1 + O(l h(a)))`; a width
    // formed as `(a + l) - a` would be off by up to `ulp(a) / l`, 2e-6.
    let gamma = || sev(Gamma::new(2.0, 500.0).unwrap());
    let severities: Vec<(&str, Box<dyn Severity>)> = vec![
        ("gamma", Box::new(Gamma::new(2.0, 3.0).unwrap())),
        ("lognormal", Box::new(Lognormal::new(5.0, 1.0).unwrap())),
        ("weibull", Box::new(Weibull::new(0.7, 3.0).unwrap())),
        ("pareto", Box::new(Pareto::new(100.0, 2.5).unwrap())),
        ("burr", Box::new(Burr::new(3.0, 2.0, 10.0).unwrap())),
        ("beta", Box::new(Beta::new(2.0, 3.0, 10.0).unwrap())),
        ("loglogistic", Box::new(Loglogistic::new(3.0, 10.0).unwrap())),
        ("inverse gamma", Box::new(InverseGamma::new(5.0, 10.0).unwrap())),
        ("inverse gaussian", Box::new(InverseGaussian::new(5.0, 2.0).unwrap())),
        ("gpd", Box::new(Gpd::new(0.3, 10.0).unwrap())),
        (
            "truncated",
            Box::new(Truncated::new(gamma(), 100.0, 3000.0).unwrap()),
        ),
        ("affine", Box::new(Affine::new(gamma(), 2.0, 10.0).unwrap())),
        ("power tail", Box::new(PowerTail::new(3.5))),
    ];
    for (name, d) in &severities {
        let a = d.quantile(0.5).unwrap();
        let l = 1e-10 * a;
        let s = d.survival(a);
        let got = [
            d.layer(l, a) / l,
            d.layer_second_moment(l, a) / (l * l),
            d.layer_third_moment(l, a) / (l * l * l),
        ];
        for (k, m) in got.into_iter().enumerate() {
            if name == &"power tail" && k == 1 {
                continue;
            }
            assert!(close(m, s, 1e-8), "{name} moment {}: {m} vs {s}", k + 1);
        }
    }
}

#[test]
fn moderate_layers_below_the_attachment_keep_the_closed_form() {
    // Gamma(2, θ) has `S(x) = e^(-x/θ) (1 + x/θ)`, so with `t = l / θ`,
    // `E[Y^2] = 2 e^(-a/θ) θ² [(1 + a/θ) P1 + P2]`, where
    // `P1 = 1 - e^-t (1 + t)` and `P2 = 2 - e^-t (2 + 2t + t²)`.
    let (theta, a, l) = (3.0, 100.0, 99.0);
    let t: f64 = l / theta;
    let p1 = 1.0 - (-t).exp() * (1.0 + t);
    let p2 = 2.0 - (-t).exp() * (2.0 + 2.0 * t + t * t);
    let want = 2.0 * (-a / theta).exp() * theta * theta * ((1.0 + a / theta) * p1 + p2);
    let got = Gamma::new(2.0, theta).unwrap().layer_second_moment(l, a);
    assert!(close(got, want, 1e-12), "{got} vs {want}");

    // The families with closed limited moments: `E[Y^2]` for `l < a`
    // matches the difference of limited second moments,
    // `E[min(X, a + l)^2] - E[min(X, a)^2] - 2 a E[Y]`.
    let severities: Vec<(&str, Box<dyn Severity>)> = vec![
        ("burr", Box::new(Burr::new(3.0, 2.0, 10.0).unwrap())),
        ("inverse gamma", Box::new(InverseGamma::new(5.0, 10.0).unwrap())),
        ("inverse gaussian", Box::new(InverseGaussian::new(5.0, 2.0).unwrap())),
        ("beta", Box::new(Beta::new(2.0, 3.0, 10.0).unwrap())),
    ];
    for (name, d) in &severities {
        let a = d.quantile(0.3).unwrap();
        let l = 0.99 * a;
        let want = d.layer_second_moment(a + l, 0.0)
            - d.layer_second_moment(a, 0.0)
            - 2.0 * a * d.layer(l, a);
        let got = d.layer_second_moment(l, a);
        assert!(close(got, want, 1e-14), "{name}: {got} vs {want}");
    }
}

#[test]
fn truncated_layers_with_limits_that_round_keep_their_variance() {
    // Limits that `a + limit` rounds, on windows far from zero.
    let windows = [
        (Exponential::new(1e6).unwrap(), 1e8, 1e8 + 1.0),
        (Exponential::new(1e4).unwrap(), 1e6, 1e6 + 1e-3),
        (Exponential::new(1e4).unwrap(), 1e6, 1e6 + 10.0),
    ];
    for (inner, lower, upper) in windows {
        let t = Truncated::new(sev(inner), lower, upper).unwrap();
        let w = upper - lower;
        let full = t.variance();
        for (l, a) in [(0.3 * w, lower), (0.3 * w, lower + 0.25 * w), (0.7 * w, lower + 0.1 * w)] {
            let v = t.layer_variance(l, a);
            assert!(v >= 0.0 && v <= full * (1.0 + 1e-9), "{lower} {upper} {l} {a}: {v} vs {full}");
            let m = t.layer(l, a);
            assert!(m > 0.0 && m <= l, "{lower} {upper} {l} {a}: {m}");
            assert!(t.layer_second_moment(l, a) >= m * m, "{lower} {upper} {l} {a}");
        }
    }
}

#[test]
fn narrow_layers_over_many_atoms_are_exact_sums() {
    // A grid of 100000 atoms with step 1: the layer 50.3 xs 60000.2 spans
    // 51 atoms, and its moments are sums over them.
    let n = 100_000;
    let probs: Vec<f64> = (0..n)
        .map(|k| (-(k as f64) / 2e4).exp())
        .collect();
    let total: f64 = probs.iter().sum();
    let probs: Vec<f64> = probs.iter().map(|p| p / total).collect();
    let g = Grid::new(1.0, probs.clone()).unwrap();
    let (l, a) = (50.3, 60_000.2);
    let want = |j: i32| -> f64 {
        probs
            .iter()
            .enumerate()
            .map(|(k, p)| (k as f64 - a).clamp(0.0, l).powi(j) * p)
            .sum()
    };
    assert!(close(g.layer(l, a), want(1), 1e-12), "{}", g.layer(l, a));
    assert!(close(g.layer_second_moment(l, a), want(2), 1e-12));
}
