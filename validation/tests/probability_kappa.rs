//! Hosking's four-parameter kappa distribution (#1338): the reference table
//! of nine parameter sets (every sign of the two shapes) and of shapes of
//! `1e-10` in size, from the forms of `validation/scripts/kappa_reference.R`;
//! the ends of the covered range of parameters against mpmath
//! (`validation/scripts/mpmath_kappa.py`); the special cases against the
//! crate's own generalised Pareto and exponential distributions and against
//! closed distribution functions written here; Mielke's kappa distribution;
//! and the kappa as a severity among the other families.

use prospicio_prob::evt::Gpd;
use prospicio_prob::{
    Dist, Distribution, Exponential, Gamma, Grid, Kappa, Mixture, Severity, SeverityDist, Truncated,
};
use prospicio_validation::{Case, check, reference};

fn kappa(xi: f64, alpha: f64, k: f64, h: f64) -> Kappa {
    Kappa::new(xi, alpha, k, h).unwrap()
}

/// The value a reference row asks for, or `None` for a quantity that this
/// file does not know.
fn evaluate(c: &Case) -> Option<f64> {
    let d = Kappa::new(
        c.number("xi")?,
        c.number("alpha")?,
        c.number("k")?,
        c.number("h")?,
    )
    .ok()?;
    let arg = c.number("arg");
    Some(match c.get("quantity") {
        "quantile" => d.quantile(arg?).ok()?,
        "quantile_upper" => d.quantile_upper(arg?).ok()?,
        "cdf" => d.cdf(arg?),
        "survival" => d.survival(arg?),
        "ln_pdf" => d.ln_pdf(arg?),
        "lower" => d.lower_bound(),
        "upper" => d.upper_bound(),
        "mean" => d.mean(),
        "sd" => d.std_dev(),
        "skewness" => d.skewness(),
        "excess_kurtosis" => d.excess_kurtosis(),
        _ => return None,
    })
}

/// Quantiles, the distribution function and the ends of the support to
/// `1e-12` and the four moments to `1e-11`, on the nine sets, and the
/// quantile and the distribution function to `1e-12` where a shape is
/// `1e-10` in size, where `(1 - F^h) / h` taken directly has lost six
/// digits.
#[test]
fn the_reference_table_is_reproduced() {
    let cases = reference("kappa_reference.csv");
    // Nine sets of 15 rows (two ends, six quantiles, three values of the
    // distribution function, four moments), and ten sets of small shapes
    // of 12 rows.
    assert_eq!(cases.len(), 9 * 15 + 10 * 12);
    check(&cases, evaluate);
}

/// The distribution function, the survival function, the log density, the
/// quantile, the ends of the support and the moments at shapes of zero,
/// `1e-300`, `1e-12`, `1e-4`, 0.2 or 0.3 and 50 in size, of both signs, in
/// every pairing; at a scale of `1e-300` and of `1e300` and a location of
/// `-1e300` and of `1e300`; the moments at the shapes where their routes
/// change; and points near the lower end of a positive `h` under a `k` of
/// 50 or 12. Each row carries the tolerance that the rounding of its
/// argument allows, and near such a lower end that of `ln h + ln w`, which
/// cancels there: `1e-13` and that rounding for the distribution function,
/// the survival function and the quantile, `1e-12` for the mean and the
/// standard deviation and `1e-10` for the skewness and the excess kurtosis.
/// The severity methods are not in the table: the unit tests of the module
/// hold their ranges.
#[test]
fn the_ends_of_the_covered_range_agree_with_mpmath() {
    let cases = reference("kappa_mpmath.csv");
    assert!(cases.len() > 6000, "{}", cases.len());
    check(&cases, evaluate);
}

#[test]
fn at_h_one_it_is_the_generalised_pareto_and_the_exponential() {
    // Hosking's k is minus the shape of `Gpd`.
    let near =
        |got: f64, want: f64| got == want || (got - want).abs() <= 1e-12 * want.abs().max(1.0);
    for (xi, alpha) in [(0.0, 1.0), (-2.0, 3.0), (100.0, 25.0)] {
        for k in [-0.7, -0.2, -1e-6, 0.0, 1e-6, 0.3, 2.0] {
            let d = kappa(xi, alpha, k, 1.0);
            let g = Gpd::new(-k, alpha).unwrap().shifted(xi).unwrap();
            assert_eq!(d.lower_bound(), xi);
            for p in [0.0, 1e-9, 0.01, 0.5, 0.9, 0.999_999] {
                let (a, b) = (d.quantile(p).unwrap(), g.quantile(p).unwrap());
                assert!(near(a, b), "{xi} {k} {p}: {a} {b}");
                let x = b;
                assert!(near(d.cdf(x), g.cdf(x)), "{xi} {k} {p}");
                assert!(near(d.survival(x), g.survival(x)), "{xi} {k} {p}");
            }
            assert!(near(d.mean(), g.mean()), "{xi} {k}");
            assert!(near(d.variance(), g.variance()), "{xi} {k}");
        }
        let d = kappa(xi, alpha, 0.0, 1.0);
        let e = Exponential::new(alpha).unwrap();
        for p in [1e-9, 0.01, 0.5, 0.9, 0.999_999] {
            let y = e.quantile(p).unwrap();
            assert!(near(d.quantile(p).unwrap(), xi + y), "{xi} {p}");
            assert!(near(d.cdf(xi + y), e.cdf(y)), "{xi} {p}");
            assert!(near(d.survival(xi + y), e.survival(y)), "{xi} {p}");
        }
        assert!(near(d.mean(), xi + e.mean()) && near(d.variance(), e.variance()));
    }
    // A mean that does not exist is infinite, as the generalised Pareto's.
    let d = kappa(0.0, 1.0, -1.0, 1.0);
    assert_eq!(d.mean(), Gpd::new(1.0, 1.0).unwrap().mean());
    assert_eq!(d.variance(), f64::INFINITY);
}

#[test]
fn the_extreme_value_and_logistic_members_have_their_distribution_functions() {
    let (xi, alpha) = (3.0, 1.5);
    let zs = [-4.0, -1.0, -0.2, 0.0, 0.3, 1.0, 2.5, 6.0];
    // To 1e-13, and for a value far down a tail, the exponential of a
    // large number, to that many times more.
    let near = |got: f64, want: f64| {
        (got - want).abs() <= 1e-13 * want.abs() * want.ln().abs().max(1.0)
    };
    // Gumbel: F = exp(-exp(-z)); logistic: F = 1 / (1 + exp(-z)).
    let gumbel = kappa(xi, alpha, 0.0, 0.0);
    let logistic = kappa(xi, alpha, 0.0, -1.0);
    for z in zs {
        let x = xi + alpha * z;
        assert!(near(gumbel.cdf(x), (-(-z).exp()).exp()), "{z}");
        assert!(near(logistic.cdf(x), 1.0 / (1.0 + (-z).exp())), "{z}");
        assert!(near(logistic.survival(x), 1.0 / (1.0 + z.exp())), "{z}");
    }
    // Generalised extreme value: F = exp(-(1 - k z)^(1/k)); generalised
    // logistic: F = 1 / (1 + (1 - k z)^(1/k)); inside the support.
    for k in [-0.4, -0.1, 0.15, 0.6] {
        let gev = kappa(xi, alpha, k, 0.0);
        let glo = kappa(xi, alpha, k, -1.0);
        for z in zs {
            let t: f64 = 1.0 - k * z;
            if t <= 0.0 {
                continue;
            }
            let w = t.powf(1.0 / k);
            let x = xi + alpha * z;
            assert!(near(gev.cdf(x), (-w).exp()), "{k} {z}");
            assert!(near(glo.cdf(x), 1.0 / (1.0 + w)), "{k} {z}");
            assert!(near(glo.survival(x), w / (1.0 + w)), "{k} {z}");
        }
        // The quantiles: z = (1 - (-ln F)^k) / k and (1 - ((1 - F) / F)^k) / k.
        for p in [0.01f64, 0.3, 0.5, 0.9, 0.999] {
            let z = (1.0 - (-p.ln()).powf(k)) / k;
            assert!(near(gev.quantile(p).unwrap(), xi + alpha * z), "{k} {p}");
            let z = (1.0 - ((1.0 - p) / p).powf(k)) / k;
            assert!(near(glo.quantile(p).unwrap(), xi + alpha * z), "{k} {p}");
        }
    }
}

/// With `k = h = -1` the quantile at `F = 2/3` is 1: `y = 1/F - 1 = 1/2`
/// and `z = 1/y - 1 = 1`. `lmom` 3.3 returns infinity at this one point
/// (`knowledge/references/r-lmom-kappa.md`).
#[test]
fn the_quantile_at_two_thirds_of_the_logistic_member_with_k_of_minus_one_is_one() {
    let d = kappa(0.0, 1.0, -1.0, -1.0);
    assert!((d.quantile(2.0 / 3.0).unwrap() - 1.0).abs() < 1e-15);
    assert!((d.cdf(1.0) - 2.0 / 3.0).abs() < 1e-15);
}

#[test]
fn mielkes_kappa_distribution_is_a_member() {
    // Mielke (1973), with Hosking's (1994) mapping: for a, b, theta the
    // parameters are xi = b, alpha = b / (a theta), k = -1 / (a theta) and
    // h = -a, and the distribution function is
    // (x/b)^theta (a + (x/b)^(a theta))^(-1/a) on x > 0.
    //
    // To 1e-12 from a hundredth of b up. Nearer to zero the difference
    // x - xi cancels: the lower end is xi + alpha / k, which the parameters
    // put at zero only to rounding, so F there is right to about
    // 2^-52 theta b / x and no further (4e-9 at x = 1e-6).
    let (a, b, theta) = (2.0f64, 3.0f64, 1.5f64);
    let d = kappa(b, b / (a * theta), -1.0 / (a * theta), -a);
    assert!(d.lower_bound().abs() < 1e-15 && d.upper_bound() == f64::INFINITY);
    for x in [1e-6, 1e-3, 0.03, 0.3, 1.0, 2.5, 3.0, 4.0, 10.0, 250.0, 1e6] {
        let r: f64 = x / b;
        let want = r.powf(theta) * (a + r.powf(a * theta)).powf(-1.0 / a);
        let tolerance = if r >= 0.01 {
            1e-12
        } else {
            8.0 * f64::EPSILON * theta / r
        };
        let error = (d.cdf(x) / want - 1.0).abs();
        assert!(error < tolerance, "{x}: {} {want}", d.cdf(x));
    }
}

#[test]
fn a_kappa_with_a_finite_lower_end_is_a_severity_among_the_others() {
    // From a negative lower end (-3.94): a mixture holds it, its quantiles
    // bracket between the components', and what takes a loss from zero up
    // refuses it and the mixture.
    let negative = kappa(-2.0, 3.0, -0.2, 0.5);
    let lower = negative.lower_bound();
    assert!(lower < -3.9 && lower > -4.0);
    let severity = SeverityDist::try_from(Dist::from(negative)).unwrap();
    let gamma = SeverityDist::try_from(Dist::from(Gamma::new(2.0, 1.5).unwrap())).unwrap();
    let mix = Mixture::from_dists(vec![(0.4, severity.clone()), (0.6, gamma)]).unwrap();
    assert_eq!(mix.lower_bound(), lower);
    assert_eq!(mix.quantile(0.0).unwrap(), lower);
    let q = mix.quantile(0.3).unwrap();
    assert!((mix.cdf(q) - 0.3).abs() < 1e-12);
    let want = 0.4 * negative.mean() + 0.6 * 3.0;
    assert!((mix.mean() - want).abs() < 1e-12);
    // The limited value and the expected excess add up to the mean.
    assert!((mix.lev(1.0) + mix.stop_loss(1.0) - mix.mean()).abs() < 1e-9);
    assert!(Truncated::new(severity, 0.0, 10.0).is_err());
    assert!(Grid::rounding(&negative, 0.1, 256).is_err());
    assert!(Grid::rounding(&mix, 0.1, 256).is_err());
    // From a lower end above zero (732) it goes through a grid like any
    // loss: the grid's mean is the kappa's to the step.
    let positive = kappa(1000.0, 400.0, -0.1, 0.5);
    assert!(positive.lower_bound() > 700.0);
    let (grid, _) = Grid::rounding(&positive, 2.0, 1 << 15).unwrap();
    assert!((grid.mean() / positive.mean() - 1.0).abs() < 1e-3);
    // Its document reads back to the same distribution, bit for bit.
    let any = Dist::from(positive);
    let back = Dist::from_json(&any.to_json().unwrap()).unwrap();
    assert_eq!(back.family(), "kappa");
    for p in [0.1, 0.5, 0.9] {
        let (x, y) = (back.quantile(p).unwrap(), any.quantile(p).unwrap());
        assert_eq!(x.to_bits(), y.to_bits());
    }
}
