//! A severity whose origin lies below zero (#1340): an `Affine` with a
//! negative shift, and the generalised Pareto from a negative location that
//! already existed. What they compute is checked against closed forms and
//! against integrals of the lognormal's density taken here, and each
//! function that needs a loss from zero up is shown to refuse them, naming
//! the lower end of the support. No reference file: every value is a closed
//! form or a quadrature in this file, except the values at a positive
//! shift, which are those of the commit before the change.

use prospicio_aggregate::pml::{OccurrenceView, program_occurrence_exceedance};
use prospicio_aggregate::{
    AttritionalClass, AuditSettings, CollectiveModel, Layer, Sizing, Tower, VALIDATION_EPS,
    audit_grid, audit_portfolio_grid, compound_moments, fft_auto, program_occurrence_pml,
    recommend_grid, recommend_portfolio_grid, validate_grid,
};
use prospicio_core::{Error, StreamRng};
use prospicio_math::integrate::gauss_legendre;
use prospicio_pricing::exposure::{SeverityCurve, TabulatedCurve};
use prospicio_pricing::layer::{ilf, layer_cv, loss_elimination_ratio};
use prospicio_pricing::retro::InsuranceCharge;
use prospicio_prob::evt::Gpd;
use prospicio_prob::severity_fit::{Family, tail_moments};
use prospicio_prob::target_fit::{Statistic, Target, Wrapper, fit_targets_wrapped};
use prospicio_prob::{
    Affine, Counting, Dist, Distribution, Gamma, Grid, Lognormal, Mixture, NegativeBinomial,
    Pareto, Poisson, PolicyLimits, Severity, SeverityDist, Truncated,
};

const MEANLOG: f64 = 5.0;
const SDLOG: f64 = 0.5;
const SHIFT: f64 = -100.0;

fn sev(d: impl Into<Dist>) -> SeverityDist {
    SeverityDist::try_from(d.into()).unwrap()
}

/// A lognormal with its origin at -100: `X = exp(5 + 0.5 Z) - 100`, which
/// is negative with probability `Φ((ln 100 - 5) / 0.5)`, about 21%.
fn shifted() -> Affine {
    Affine::new(sev(Lognormal::new(MEANLOG, SDLOG).unwrap()), 1.0, SHIFT).unwrap()
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * b.abs().max(1.0)
}

/// `E[h(X)]` for the shifted lognormal, by integrating `h(x(z)) φ(z)` over
/// the standard normal `z` from -12 to 12 (the density beyond is below
/// `1e-32`, against values that grow as `exp(0.5 z)`), on panels of width
/// at most 1/32 that end at each of `kinks`: the points in `z` at which `h`
/// bends, so that no panel holds one.
fn expect(h: &dyn Fn(f64) -> f64, kinks: &[f64]) -> f64 {
    let mut ends = vec![-12.0, 12.0];
    ends.extend(kinks.iter().copied().filter(|z| z.abs() < 12.0));
    ends.sort_by(f64::total_cmp);
    let density = |z: f64| (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let integrand = |z: f64| h((MEANLOG + SDLOG * z).exp() + SHIFT) * density(z);
    let mut total = 0.0;
    for pair in ends.windows(2) {
        let n = ((pair[1] - pair[0]) * 32.0).ceil().max(1.0);
        let width = (pair[1] - pair[0]) / n;
        for i in 0..n as usize {
            let lo = pair[0] + width * i as f64;
            total += gauss_legendre(|z| Ok::<_, ()>(integrand(z)), lo, lo + width).unwrap();
        }
    }
    total
}

/// The `z` at which the loss is `x`, or far below the range when no loss
/// is as low.
fn z_at(x: f64) -> f64 {
    if x <= SHIFT {
        -99.0
    } else {
        ((x - SHIFT).ln() - MEANLOG) / SDLOG
    }
}

const LIMITS: [f64; 7] = [-150.0, -100.0, -50.0, 0.0, 50.0, 400.0, 5000.0];

#[test]
fn the_moments_of_a_shifted_lognormal_are_the_closed_forms() {
    let y = shifted();
    let w = (SDLOG * SDLOG).exp();
    let inner_mean = (MEANLOG + 0.5 * SDLOG * SDLOG).exp();
    assert!(close(y.mean(), inner_mean - 100.0, 1e-14));
    // The variance and the shape statistics are free of the shift.
    assert!(close(y.variance(), (w - 1.0) * inner_mean * inner_mean, 1e-14));
    let dist = Dist::from(y.clone());
    assert!(close(dist.skewness(), (w + 2.0) * (w - 1.0).sqrt(), 1e-13));
    let kurtosis = w.powi(4) + 2.0 * w.powi(3) + 3.0 * w * w - 6.0;
    assert!(close(dist.excess_kurtosis(), kurtosis, 1e-13));
    // E[X^k] from E[L^j] = exp(j μ + j² σ² / 2) by the binomial theorem.
    let raw = |j: i32| (f64::from(j) * MEANLOG + 0.5 * f64::from(j * j) * SDLOG * SDLOG).exp();
    let third = raw(3) - 300.0 * raw(2) + 30_000.0 * raw(1) - 1e6;
    let fourth = raw(4) - 400.0 * raw(3) + 60_000.0 * raw(2) - 4e6 * raw(1) + 1e8;
    assert!(close(y.third_moment().unwrap(), third, 1e-12));
    assert!(close(y.fourth_moment().unwrap(), fourth, 1e-12));
    assert!(close(third, expect(&|x| x.powi(3), &[]), 1e-11));
    assert_eq!(y.lower_bound(), -100.0);
    // The distribution function and the quantile are inverses, on both
    // sides of zero.
    assert_eq!(y.cdf(-100.0), 0.0);
    assert!(y.cdf(0.0) > 0.2 && y.cdf(0.0) < 0.22);
    for p in [0.001, 0.05, 0.2, 0.5, 0.9, 0.999] {
        let q = y.quantile(p).unwrap();
        assert!(close(y.cdf(q), p, 1e-13), "{p}");
        assert!(close(y.survival(q), 1.0 - p, 1e-13), "{p}");
    }
    assert!(y.quantile(0.05).unwrap() < 0.0 && y.quantile(0.0).unwrap() == -100.0);
}

#[test]
fn limited_values_and_the_excess_are_of_the_loss_as_it_is() {
    let y = shifted();
    for l in LIMITS {
        let lev = expect(&|x| x.min(l), &[z_at(l)]);
        let stop = expect(&|x| (x - l).max(0.0), &[z_at(l)]);
        assert!(close(y.lev(l), lev, 1e-12), "lev {l}: {} {lev}", y.lev(l));
        assert!(
            (y.stop_loss(l) - stop).abs() < 1e-12 * stop.max(1.0) + 1e-13,
            "stop {l}: {} {stop}",
            y.stop_loss(l)
        );
        assert!(close(y.lev(l) + y.stop_loss(l), y.mean(), 1e-13), "{l}");
    }
    // Below the support the limit is paid in full, to the bit.
    assert_eq!(y.lev(-150.0), -150.0);
    assert_eq!(y.lev(-100.0), -100.0);
    assert_eq!(y.lev(f64::NEG_INFINITY), f64::NEG_INFINITY);
    assert_eq!(y.lev(f64::INFINITY), y.mean());
    assert_eq!(y.stop_loss(-150.0), y.mean() + 150.0);
    assert_eq!(y.stop_loss(f64::INFINITY), 0.0);
    assert!(y.lev(0.0) < 0.0 && y.lev(-50.0) < -50.0);
    // Far in the tail the excess comes from the inner tail and keeps its
    // digits, where the mean less the limited value would have none.
    let far = y.stop_loss(3000.0);
    let want = expect(&|x| (x - 3000.0).max(0.0), &[z_at(3000.0)]);
    assert!(far > 0.0 && far < 1e-6 && close(far / want, 1.0, 1e-9));
    assert!(y.stop_loss(1e5) > 0.0);
    assert!(y.lev(f64::NAN).is_nan() && y.stop_loss(f64::NAN).is_nan());
}

#[test]
fn a_layer_attaches_at_zero_or_above() {
    let y = shifted();
    for (limit, attachment) in [
        (50.0, 0.0),
        (400.0, 0.0),
        (f64::INFINITY, 0.0),
        (100.0, 25.0),
        (1000.0, 300.0),
        (f64::INFINITY, 300.0),
    ] {
        let top = attachment + limit;
        let pay = |x: f64| (x - attachment).clamp(0.0, limit);
        let kinks = [z_at(attachment), z_at(top)];
        // At an attachment that is not negative the layer is the
        // difference of the limited values (the one at zero is negative).
        let first = y.layer(limit, attachment);
        assert!(
            close(first, y.lev(top) - y.lev(attachment), 1e-12),
            "{limit} xs {attachment}"
        );
        assert!(close(first, expect(&pay, &kinks), 1e-12));
        let second = expect(&|x| pay(x).powi(2), &kinks);
        let third = expect(&|x| pay(x).powi(3), &kinks);
        assert!(close(y.layer_second_moment(limit, attachment), second, 1e-11));
        assert!(
            close(y.layer_third_moment(limit, attachment), third, 1e-9),
            "{limit} xs {attachment}: {} {third}",
            y.layer_third_moment(limit, attachment)
        );
        assert!(close(
            y.layer_variance(limit, attachment),
            second - first * first,
            1e-10
        ));
    }
    // The layer from zero pays the positive part: less than the loss by
    // what lies below zero, E[X] - lev(0).
    let positive = y.layer(f64::INFINITY, 0.0);
    assert!(close(positive, y.mean() - y.lev(0.0), 1e-13));
    assert!(positive > y.mean());
    // A negative attachment is read as zero, as at a shift that is not
    // negative.
    for attachment in [-1.0, -50.0, -100.0, -150.0, f64::NEG_INFINITY] {
        for limit in [40.0, f64::INFINITY] {
            assert_eq!(y.layer(limit, attachment), y.layer(limit, 0.0));
            assert_eq!(
                y.layer_second_moment(limit, attachment),
                y.layer_second_moment(limit, 0.0)
            );
            assert_eq!(
                y.layer_third_moment(limit, attachment).to_bits(),
                y.layer_third_moment(limit, 0.0).to_bits()
            );
        }
    }
}

#[test]
fn the_tail_value_at_risk_holds_where_the_quantile_is_negative() {
    let y = shifted();
    for p in [0.0, 0.02, 0.1, 0.2, 0.6, 0.99] {
        let q = y.quantile(p).unwrap();
        // The mean of the loss above its quantile, over 1 - p.
        let above = expect(&|x| if x > q { x } else { 0.0 }, &[z_at(q)]);
        let want = above / (1.0 - p);
        let got = y.tvar(p).unwrap();
        assert!(close(got, want, 1e-11), "{p}: {got} {want}");
    }
    assert!(y.quantile(0.1).unwrap() < 0.0);
    assert_eq!(y.tvar(0.0).unwrap(), y.mean());
    // Through the erased type too.
    let erased = sev(y.clone());
    assert_eq!(erased.tvar(0.1).unwrap(), y.tvar(0.1).unwrap());
    assert_eq!(erased.lower_bound(), -100.0);
    assert_eq!(erased.lev(-30.0), y.lev(-30.0));
}

#[test]
fn draws_agree_with_the_limited_values() {
    let y = shifted();
    let n = 2_000_000;
    let draws = y.sample(&mut StreamRng::new(20_261_209, 0), n);
    assert!(draws.iter().any(|&x| x < 0.0) && draws.iter().all(|&x| x > -100.0));
    for l in [-40.0, 80.0] {
        let (mut sum, mut squares) = (0.0, 0.0);
        for &x in &draws {
            let v = x.min(l);
            sum += v;
            squares += v * v;
        }
        let mean = sum / n as f64;
        let error = ((squares / n as f64 - mean * mean) / n as f64).sqrt();
        assert!(
            (mean - y.lev(l)).abs() < 4.0 * error,
            "{l}: {mean} {} {error}",
            y.lev(l)
        );
    }
}

#[test]
fn a_three_parameter_gamma_and_a_scale_follow_the_same_rules() {
    // Y = 2 G - 300 for a gamma G with shape 2.5 and scale 80: mean 100,
    // variance 4 * 2.5 * 80², skewness 2 / sqrt(2.5), and
    // E[min(Y, l)] = -300 + 2 E[min(G, (l + 300) / 2)].
    let gamma = Gamma::new(2.5, 80.0).unwrap();
    let y = Affine::new(sev(gamma), 2.0, -300.0).unwrap();
    assert!(close(y.mean(), 100.0, 1e-14));
    assert!(close(y.variance(), 64_000.0, 1e-14));
    assert!(close(
        Dist::from(y.clone()).skewness(),
        2.0 / 2.5f64.sqrt(),
        1e-14
    ));
    assert_eq!(y.lower_bound(), -300.0);
    for l in [-400.0, -300.0, -120.0, 0.0, 250.0, 3000.0] {
        let t = (l + 300.0) / 2.0;
        let want = if t <= 0.0 {
            l
        } else {
            -300.0 + 2.0 * gamma.lev(t)
        };
        assert!(close(y.lev(l), want, 1e-14), "{l}");
        assert!(close(y.lev(l) + y.stop_loss(l), 100.0, 1e-12), "{l}");
    }
    // A layer above zero is twice the gamma's own.
    assert!(close(
        y.layer(200.0, 50.0),
        2.0 * gamma.layer(100.0, 175.0),
        1e-13
    ));
    // A negative shift that leaves the support above zero is an ordinary
    // loss: a Pareto from 150 less 100 starts at 50, and every wrapper
    // takes it.
    let above = Affine::new(sev(Pareto::new(150.0, 2.5).unwrap()), 1.0, -100.0).unwrap();
    assert_eq!(above.lower_bound(), 50.0);
    assert_eq!(above.lev(30.0), 30.0);
    assert!(above.require_non_negative("severity").is_ok());
    assert!(Truncated::new(sev(above.clone()), 60.0, 500.0).is_ok());
    assert!(PolicyLimits::new(sev(above.clone()), vec![400.0], vec![1.0]).is_ok());
    assert!(Grid::rounding(&above, 1.0, 4096).is_ok());
    let again = Affine::new(sev(above), 2.0, -80.0).unwrap();
    assert_eq!(again.lower_bound(), 20.0);
}

#[test]
fn a_generalised_pareto_from_a_negative_location_agrees() {
    // X = E - 1 for a unit exponential E: mean 0, and for l at or above -1
    // E[min(X, l)] = -1 + (1 - exp(-(l + 1))), E[(X - l)+] = exp(-(l + 1)).
    let x = Gpd::new(0.0, 1.0).unwrap().shifted(-1.0).unwrap();
    assert_eq!(x.lower_bound(), -1.0);
    for l in [-1.0_f64, -0.5, 0.0, 0.5, 3.0, 40.0] {
        let tail = (-(l + 1.0)).exp();
        assert!((x.lev(l) - (-tail)).abs() < 1e-15, "{l}: {}", x.lev(l));
        assert!((x.stop_loss(l) - tail).abs() < 1e-15, "{l}");
        assert!((x.lev(l) + x.stop_loss(l) - x.mean()).abs() < 1e-15, "{l}");
    }
    assert_eq!(x.lev(-2.0), -2.0);
    assert_eq!(x.stop_loss(-2.0), 2.0);
    // The layers are as they were: from zero, the positive part.
    let positive = (-1.0_f64).exp();
    assert!((x.layer(f64::INFINITY, 0.0) - positive).abs() < 1e-15);
    assert_eq!(x.layer(f64::INFINITY, -1.0), x.layer(f64::INFINITY, 0.0));
    assert!((x.layer(2.0, 0.5) - (x.lev(2.5) - x.lev(0.5))).abs() < 1e-15);
    // TVaR at a level whose quantile is negative: the exponential is
    // memoryless, so the mean above any quantile is the quantile plus 1.
    let q = x.quantile(0.3).unwrap();
    assert!(q < 0.0 && (x.tvar(0.3).unwrap() - (q + 1.0)).abs() < 1e-14);
    // The shape statistics are those of the exponential, 2 and 6.
    let dist = Dist::from(x);
    assert!((dist.skewness() - 2.0).abs() < 1e-9);
    assert!((dist.excess_kurtosis() - 6.0).abs() < 1e-9);
    // With a bounded tail as well: xi = -0.25 from -3 has the statistics
    // of the same law from zero.
    let bounded = Gpd::new(-0.25, 2.0).unwrap();
    let moved = Dist::from(bounded.shifted(-3.0).unwrap());
    let (a, b) = (moved.skewness(), Dist::from(bounded).skewness());
    assert!(a.is_finite() && a.to_bits() == b.to_bits());
}

#[test]
fn a_mixture_with_a_negative_component_keeps_the_identities() {
    let y = shifted();
    let gamma = Gamma::new(2.0, 60.0).unwrap();
    let mixed = Mixture::from_dists(vec![(0.4, sev(y.clone())), (0.6, sev(gamma))]).unwrap();
    assert_eq!(mixed.lower_bound(), -100.0);
    for l in LIMITS {
        // Below zero the gamma pays the limit itself.
        let want = 0.4 * y.lev(l) + 0.6 * gamma.lev(l);
        assert!(close(mixed.lev(l), want, 1e-14), "{l}");
        assert!(close(mixed.lev(l) + mixed.stop_loss(l), mixed.mean(), 1e-13));
    }
    assert!(close(
        mixed.layer(300.0, 20.0),
        mixed.lev(320.0) - mixed.lev(20.0),
        1e-12
    ));
    // Its shape statistics would need layer moments from below zero.
    let dist = Dist::from(mixed);
    assert!(dist.skewness().is_nan() && dist.excess_kurtosis().is_nan());
    refused(dist.require_non_negative("severity"), "severity", -100.0);
}

/// The values at a positive shift are those of the commit before the
/// change (1db580cb), printed there with 17 digits: `10 L + 20` for a
/// standard lognormal `L`, and `0.5 G + 800` for a gamma `G` with shape 2
/// and scale 500. They agree to the bit where this was run; the tolerance
/// is for another platform's `exp` and `ln`. The limited value and the
/// excess are also the same expressions as before, to the bit anywhere.
#[test]
fn a_positive_shift_is_unchanged() {
    let pinned = |y: &Affine, values: &[(f64, f64, f64)], layers: &[(f64, f64, [f64; 3])]| {
        for &(l, lev, stop) in values {
            assert!(close(y.lev(l), lev, 1e-13), "lev {l}: {:?}", y.lev(l));
            assert!(close(y.stop_loss(l), stop, 1e-13), "stop {l}");
            // The same route as before: the layer from zero, and the
            // unlimited layer above the retention.
            if l > 0.0 {
                assert_eq!(y.lev(l).to_bits(), y.layer(l, 0.0).to_bits());
                assert_eq!(
                    y.stop_loss(l).to_bits(),
                    y.layer(f64::INFINITY, l).to_bits()
                );
            } else {
                assert_eq!(y.lev(l), l);
                assert_eq!(y.stop_loss(l), y.mean() - l);
            }
        }
        for &(limit, attachment, m) in layers {
            assert!(close(y.layer(limit, attachment), m[0], 1e-13));
            assert!(close(y.layer_second_moment(limit, attachment), m[1], 1e-13));
            assert!(close(y.layer_third_moment(limit, attachment), m[2], 1e-12));
        }
    };
    let inf = f64::INFINITY;
    let ln = Affine::new(sev(Lognormal::new(0.0, 1.0).unwrap()), 10.0, 20.0).unwrap();
    assert!(close(ln.mean(), 36.487212707001284, 1e-15));
    assert!(close(ln.variance(), 467.0774270471604, 1e-14));
    assert!(close(
        Dist::from(ln.clone()).skewness(),
        6.184877138632554,
        1e-14
    ));
    assert!(close(ln.third_moment().unwrap(), 162136.12314250725, 1e-14));
    assert!(close(ln.tvar(0.99).unwrap(), 172.27960300878115, 1e-13));
    pinned(
        &ln,
        &[
            (-5.0, -5.0, 41.487212707001284),
            (0.0, 0.0, 36.487212707001284),
            (15.0, 15.0, 21.487212707001284),
            (25.0, 24.524905368425966, 11.962307338575314),
            (900.0, 36.486363488049186, 0.0008492189520936883),
            (5000.0, 36.48721246958851, 2.3741276476438876e-7),
        ],
        &[
            (
                30.0,
                10.0,
                [21.13870149164235, 491.0800100148822, 12291.675230505232],
            ),
            (
                500.0,
                850.0,
                [
                    0.0009103504253213663,
                    0.2917383518728537,
                    115.60025632758922,
                ],
            ),
            (
                inf,
                0.0,
                [36.487212707001284, 1798.3941181731163, 162136.12314250725],
            ),
            (
                40.0,
                -3.0,
                [31.13870149164235, 1013.8540398477293, 34365.68597844441],
            ),
        ],
    );
    let ga = Affine::new(sev(Gamma::new(2.0, 500.0).unwrap()), 0.5, 800.0).unwrap();
    assert_eq!(ga.mean(), 1300.0);
    assert_eq!(ga.variance(), 125_000.0);
    assert!(close(
        Dist::from(ga.clone()).skewness(),
        std::f64::consts::SQRT_2,
        1e-14
    ));
    assert!(close(ga.tvar(0.99).unwrap(), 2742.3175897877923, 1e-13));
    assert!(close(ga.quantile(0.5).unwrap(), 1219.586747504165, 1e-13));
    pinned(
        &ga,
        &[
            (-5.0, -5.0, 1305.0),
            (0.0, 0.0, 1300.0),
            (25.0, 25.0, 1275.0),
            (900.0, 897.8079723786165, 402.19202762138355),
            (5000.0, 1299.9997623430268, 0.00023765697337176398),
        ],
        &[
            (30.0, 10.0, [30.0, 900.0, 27000.0]),
            (
                500.0,
                850.0,
                [333.95859791243936, 139126.93201522517, 62680331.61273533],
            ),
            (inf, 0.0, [1300.0, 1815000.0, 2747000000.0]),
            (40.0, -3.0, [40.0, 1600.0, 64000.0]),
        ],
    );
    assert_eq!(ln.lower_bound(), 20.0);
}

#[test]
fn a_document_with_a_negative_shift_reads_back() {
    let y = Dist::from(shifted());
    let text = y.to_json().unwrap();
    assert!(text.contains("-100"), "{text}");
    let back = Dist::from_json(&text).unwrap();
    assert_eq!(back.to_json().unwrap(), text);
    assert_eq!(back.lower_bound(), -100.0);
    let (a, b) = (back.as_severity().unwrap(), y.as_severity().unwrap());
    for l in [-50.0, 0.0, 120.0] {
        assert_eq!(a.lev(l).to_bits(), b.lev(l).to_bits());
        assert_eq!(a.stop_loss(l).to_bits(), b.stop_loss(l).to_bits());
    }
}

#[test]
fn a_fit_under_a_fixed_negative_shift_recovers_the_family() {
    // The statistics of exp(5 + 0.5 Z) - 100: the fit under the fixed
    // shift finds the lognormal behind them.
    let y = Dist::from(shifted());
    let targets = [
        Target::new(Statistic::Mean, y.mean()),
        Target::new(Statistic::StdDev, y.std_dev()),
    ];
    let wrappers = [Wrapper::Affine {
        scale: 1.0,
        shift: SHIFT,
    }];
    let fit = fit_targets_wrapped(Family::Lognormal, &wrappers, &targets, None).unwrap();
    assert!(
        fit.converged() && fit.objective() < 1e-12,
        "{}",
        fit.objective()
    );
    assert!(
        close(fit.parameters()[0], MEANLOG, 1e-5),
        "{:?}",
        fit.parameters()
    );
    assert!(close(fit.parameters()[1], SDLOG, 1e-5));
    assert!(close(
        fit.statistic(Statistic::Skewness),
        y.skewness(),
        1e-4
    ));
    assert_eq!(fit.dist().lower_bound(), -100.0);
    // A family whose moments carry a rounding bound, under the same shift.
    let weibull = fit_targets_wrapped(Family::Weibull, &wrappers, &targets, None).unwrap();
    assert!(weibull.objective() < 1e-10, "{}", weibull.objective());
    assert!(close(weibull.dist().mean(), y.mean(), 1e-5));
    // No other wrapper stands over the loss that can then be negative.
    let window = Wrapper::Truncated {
        lower: 0.0,
        upper: 500.0,
    };
    let over = [wrappers[0].clone(), window];
    refused(
        fit_targets_wrapped(Family::Lognormal, &over, &targets, None).map(|_| ()),
        "inner",
        -100.0,
    );
}

/// The error of a function that needs a loss from zero up: it names the
/// argument and gives the lower end of the support.
fn refused<T>(result: Result<T, Error>, name: &str, lower: f64) {
    let Err(error) = result else {
        panic!("{name}: a severity that can be negative was taken");
    };
    match &error {
        Error::InvalidParameter {
            name: named,
            value,
            reason,
        } => {
            assert_eq!(*named, name);
            assert_eq!(*value, lower);
            assert!(reason.contains("not negative"), "{reason}");
        }
        other => panic!("{name}: {other}"),
    }
    assert!(error.to_string().contains(&format!("{name} = {lower}")));
}

#[test]
fn a_truncation_refuses_a_base_that_can_be_negative() {
    refused(Truncated::new(sev(shifted()), 0.0, 500.0), "inner", -100.0);
}

#[test]
fn policy_limits_refuse_a_base_that_can_be_negative() {
    let capped = PolicyLimits::new(sev(shifted()), vec![250.0], vec![1.0]);
    refused(capped, "base", -100.0);
}

#[test]
fn a_scale_and_a_shift_refuse_an_inner_severity_that_can_be_negative() {
    refused(Affine::new(sev(shifted()), 2.0, 500.0), "inner", -100.0);
    let pareto = Gpd::new(0.1, 10.0).unwrap().shifted(-4.0).unwrap();
    refused(Affine::new(sev(pareto), 1.0, 0.0), "inner", -4.0);
}

#[test]
fn local_moment_matching_refuses_a_severity_that_can_be_negative() {
    refused(Grid::local_moment(&shifted(), 1.0, 1024), "source", -100.0);
}

#[test]
fn rounding_onto_a_grid_refuses_a_severity_that_can_be_negative() {
    refused(Grid::rounding(&shifted(), 1.0, 1024), "source", -100.0);
    let pareto = Gpd::new(0.1, 10.0).unwrap().shifted(-4.0).unwrap();
    refused(Grid::rounding(&pareto, 1.0, 1024), "source", -4.0);
}

#[test]
fn the_lower_grid_refuses_a_severity_that_can_be_negative() {
    refused(Grid::lower(&shifted(), 1.0, 1024), "source", -100.0);
}

#[test]
fn tail_moments_refuse_a_negative_threshold_under_a_negative_severity() {
    let y = Dist::from(shifted());
    refused(tail_moments(&y, -20.0), "dist", -100.0);
    // At a threshold that is not negative they are exact: the mean above
    // 50 is 50 plus the mean excess.
    let tail = tail_moments(&y, 50.0).unwrap();
    let s = y.survival(50.0);
    let above = expect(&|x| if x > 50.0 { x } else { 0.0 }, &[z_at(50.0)]) / s;
    assert!(close(tail.mean, above, 1e-11));
    let second = expect(&|x| if x > 50.0 { x * x } else { 0.0 }, &[z_at(50.0)]) / s;
    assert!(close(tail.cv, (second - above * above).sqrt() / above, 1e-9));
}

fn claims() -> Poisson {
    Poisson::new(8.0).unwrap()
}

#[test]
fn recommend_grid_refuses_a_severity_that_can_be_negative() {
    let size = recommend_grid(&claims(), &shifted(), &Sizing::default());
    refused(size, "severity", -100.0);
}

#[test]
fn fft_auto_refuses_a_severity_that_can_be_negative() {
    let aggregate = fft_auto(&claims(), &shifted(), &Sizing::default());
    refused(aggregate, "severity", -100.0);
}

#[test]
fn recommend_portfolio_grid_refuses_a_severity_that_can_be_negative() {
    let (n, x, g) = (claims(), shifted(), Gamma::new(2.0, 50.0).unwrap());
    let units: [(&dyn Counting, &dyn Severity); 2] = [(&n, &g), (&n, &x)];
    let size = recommend_portfolio_grid(&units, &Sizing::default());
    refused(size, "severity", -100.0);
}

#[test]
fn audit_grid_refuses_a_severity_that_can_be_negative() {
    let audit = audit_grid(&claims(), &shifted(), 1.0, 12, &AuditSettings::default());
    refused(audit, "severity", -100.0);
}

#[test]
fn validate_grid_refuses_a_severity_that_can_be_negative() {
    let validation = validate_grid(&claims(), &shifted(), 1.0, 1 << 12, VALIDATION_EPS);
    refused(validation, "severity", -100.0);
}

#[test]
fn audit_portfolio_grid_refuses_a_severity_that_can_be_negative() {
    let (n, x) = (claims(), shifted());
    let units: [(&dyn Counting, &dyn Severity); 1] = [(&n, &x)];
    let audit = audit_portfolio_grid(&units, 1.0, 12, &AuditSettings::default());
    refused(audit, "severity", -100.0);
}

#[test]
fn an_attritional_class_refuses_a_loss_ratio_that_can_be_negative() {
    let ratio = Affine::new(sev(Lognormal::new(-0.5, 0.2).unwrap()), 1.0, -0.25).unwrap();
    let class = AttritionalClass::new("motor", 1000.0, sev(ratio));
    refused(class, "loss_ratio", -0.25);
}

#[test]
fn a_program_exceedance_refuses_a_severity_that_can_be_negative() {
    let tower = Tower::new(vec![Layer::xol("L", 400.0, 100.0).unwrap()]).unwrap();
    let view = OccurrenceView::Ceded;
    let oep = program_occurrence_exceedance(&claims(), &shifted(), &tower, view, 50.0);
    refused(oep, "severity", -100.0);
}

#[test]
fn a_program_pml_refuses_a_severity_that_can_be_negative() {
    let tower = Tower::new(vec![Layer::xol("L", 400.0, 100.0).unwrap()]).unwrap();
    let (n, y) = (claims(), shifted());
    for view in [OccurrenceView::Net, OccurrenceView::Ceded] {
        let pml = program_occurrence_pml(&n, &y, &tower, view, 0.05);
        refused(pml, "severity", -100.0);
    }
    // The gross view reads the quantile alone and is given: the size
    // that the year's largest loss exceeds with probability 5%, where
    // exp(-8 S(x)) = 0.95.
    let gross = program_occurrence_pml(&n, &y, &tower, OccurrenceView::Gross, 0.05);
    let size = y.quantile(1.0 + 0.95_f64.ln() / 8.0).unwrap();
    assert!(close(gross.unwrap().loss, size, 1e-9));
}

#[test]
fn an_exposure_curve_refuses_a_severity_that_can_be_negative() {
    let y = shifted();
    refused(SeverityCurve::new(&y, 1000.0), "severity", -100.0);
}

#[test]
fn a_tabulated_exposure_curve_refuses_a_severity_that_can_be_negative() {
    let y = shifted();
    refused(
        TabulatedCurve::from_severity(&y, 1000.0, 50),
        "severity",
        -100.0,
    );
}

#[test]
fn an_increased_limit_factor_refuses_a_severity_that_can_be_negative() {
    refused(ilf(&shifted(), 500.0, 100.0), "severity", -100.0);
}

#[test]
fn a_loss_elimination_ratio_refuses_a_severity_that_can_be_negative() {
    refused(
        loss_elimination_ratio(&shifted(), 50.0),
        "severity",
        -100.0,
    );
}

#[test]
fn what_reads_the_loss_as_it_is_takes_a_negative_severity() {
    let (n, y) = (claims(), shifted());
    // The collective model's mean and variance are of the losses as they
    // are, where the unlimited layer from zero is of their positive part.
    let model = CollectiveModel::new(n, y.clone());
    assert!(close(model.mean(), 8.0 * y.mean(), 1e-14));
    let variance = 8.0 * y.variance() + 8.0 * y.mean() * y.mean();
    assert!(close(model.variance(), variance, 1e-14));
    assert!(model.layer_mean(f64::INFINITY, 0.0) > model.mean());
    assert!(close(
        model.layer_mean(100.0, 25.0),
        8.0 * y.layer(100.0, 25.0),
        1e-14
    ));
    // A count whose mean and variance differ, 2 and 3, tells the two
    // terms of the variance apart: E[N] Var[X] + Var[N] E[X]^2, with the
    // moments of the loss integrated here.
    let count = NegativeBinomial::new(4.0, 0.5).unwrap();
    assert_eq!((count.mean(), count.variance()), (2.0, 3.0));
    let (m1, m2) = (expect(&|x| x, &[]), expect(&|x| x * x, &[]));
    let uneven = CollectiveModel::new(count, y.clone());
    assert!(close(uneven.mean(), 2.0 * m1, 1e-12));
    let want = 2.0 * (m2 - m1 * m1) + 3.0 * m1 * m1;
    assert!(close(uneven.variance(), want, 1e-12), "{}", uneven.variance());
    // Its layer methods, at a layer that attaches above zero: the loss to
    // 100 xs 25 has the moments integrated here too.
    let pay = |x: f64| (x - 25.0).clamp(0.0, 100.0);
    let kinks = [z_at(25.0), z_at(125.0)];
    let (l1, l2) = (expect(&pay, &kinks), expect(&|x| pay(x).powi(2), &kinks));
    assert!(close(uneven.layer_mean(100.0, 25.0), 2.0 * l1, 1e-12));
    let want = 2.0 * (l2 - l1 * l1) + 3.0 * l1 * l1;
    assert!(close(uneven.layer_variance(100.0, 25.0), want, 1e-11));
    assert!(close(
        uneven.layer_std_dev(100.0, 25.0),
        want.sqrt(),
        1e-11
    ));
    let reach = expect(&|x| if x > 25.0 { 1.0 } else { 0.0 }, &[z_at(25.0)]);
    assert!(close(uneven.excess_frequency(25.0), 2.0 * reach, 1e-12));
    // The compound moments come from the raw moments, which are signed:
    // for a Poisson count the third cumulant is E[N] E[X^3].
    let moments = compound_moments(&n, &y).unwrap();
    assert!(close(moments.mean, model.mean(), 1e-14));
    assert!(close(moments.variance, variance, 1e-13));
    let m3 = expect(&|x| x.powi(3), &[]);
    assert!(
        close(moments.third_cumulant, 8.0 * m3, 1e-11),
        "{} {}",
        moments.third_cumulant,
        8.0 * m3
    );
    // A layer's coefficient of variation, given a loss above its
    // attachment, is of a layer that attaches at zero or above.
    let (first, second) = (y.layer(100.0, 25.0), y.layer_second_moment(100.0, 25.0));
    let reach = y.survival(25.0);
    let cv = (second / reach - (first / reach).powi(2)).sqrt() / (first / reach);
    assert!(close(layer_cv(&y, 100.0, 25.0).unwrap(), cv, 1e-12));
    // The chance that the year's largest loss exceeds a size, and the
    // size at an annual probability, read the distribution function and
    // the quantile.
    let s = y.survival(120.0);
    let oep = prospicio_aggregate::occurrence_exceedance(&n, &y, 120.0);
    assert!(close(oep, 1.0 - (-8.0 * s).exp(), 1e-13));
}

/// Policy limits start at their lowest limit when it lies below the base
/// severity's lower end: a Pareto from 100 under limits of 50 and 1000 in
/// equal weights pays 50 with probability one half. Shifted by -80 the
/// loss starts at -30, and what reads a loss from zero up refuses it.
#[test]
fn policy_limits_start_at_a_limit_below_the_base() {
    let pareto = sev(Pareto::new(100.0, 2.0).unwrap());
    let capped = PolicyLimits::new(pareto.clone(), vec![50.0, 1000.0], vec![1.0, 1.0]).unwrap();
    assert_eq!(capped.lower_bound(), 50.0);
    // `quantile(0)` keeps the base severity's lower end, as before.
    assert_eq!(capped.quantile(0.0).unwrap(), 100.0);
    assert_eq!(capped.cdf(50.0), 0.5);
    assert_eq!(capped.cdf(50.0_f64.next_down()), 0.0);
    // E[min(X, 50)] = 50 and E[min(X, 1000)] = 100 (2 - 100 / 1000).
    assert!(close(capped.mean(), 0.5 * 50.0 + 0.5 * 190.0, 1e-14));
    // A limit without a weight holds no loss.
    let unweighted = PolicyLimits::new(pareto, vec![50.0, 1000.0], vec![0.0, 1.0]).unwrap();
    assert_eq!(unweighted.lower_bound(), 100.0);

    let y = Affine::new(sev(capped), 1.0, -80.0).unwrap();
    assert_eq!(y.lower_bound(), -30.0);
    assert_eq!(y.cdf(-30.0), 0.5);
    assert!(close(y.mean(), 40.0, 1e-14));
    refused(Grid::rounding(&y, 1.0, 4096), "source", -30.0);
    refused(recommend_grid(&claims(), &y, &Sizing::default()), "severity", -30.0);
    refused(ilf(&y, 500.0, 100.0), "severity", -30.0);
    refused(Truncated::new(sev(y.clone()), 0.0, 500.0), "inner", -30.0);
    refused(Affine::new(sev(y.clone()), 1.0, 0.0), "inner", -30.0);
    // The collective model reads the losses as they are.
    let model = CollectiveModel::new(claims(), y.clone());
    assert!(close(model.mean(), 8.0 * 40.0, 1e-14));
    // The third moment of the layer from zero is of the positive part,
    // though `quantile(0)` is 20 here. One half of the losses is
    // min(X, 1000) - 80 for the Pareto X, with density 2 * 100^2 / x^3 up
    // to 1000 and one hundredth of its probability there:
    // (x - 80)^3 / x^3 = 1 - 240 / x + 19200 / x^2 - 512000 / x^3
    // integrates to x - 240 ln x - 19200 / x + 256000 / x^2. The other
    // half is -30, which the raw third moment counts and the layer does
    // not.
    let integral = 900.0 - 240.0 * 10.0_f64.ln() + 19200.0 * 0.009 - 256000.0 * 9.9e-5;
    let positive = 0.5 * (2e4 * integral + 0.01 * 920.0_f64.powi(3));
    assert_eq!(y.quantile(0.0).unwrap(), 20.0);
    let third = y.layer_third_moment(f64::INFINITY, 0.0);
    assert!(close(third, positive, 1e-9), "{third} {positive}");
    let raw = y.third_moment().unwrap();
    assert!(close(raw, positive - 0.5 * 27000.0, 1e-12), "{raw}");
    // In a mixture too, whose `quantile(0)` is zero and whose lower bound
    // is -30: its shape statistics are NaN, as for any mixture with a
    // component that can be negative.
    let gamma = Gamma::new(2.0, 60.0).unwrap();
    let mixed = Mixture::from_dists(vec![(0.5, sev(y)), (0.5, sev(gamma))]).unwrap();
    assert_eq!(mixed.lower_bound(), -30.0);
    assert_eq!(mixed.quantile(0.0).unwrap(), 0.0);
    let want = 0.5 * positive + 0.5 * gamma.third_moment().unwrap();
    let third = mixed.layer_third_moment(f64::INFINITY, 0.0);
    assert!(close(third, want, 1e-9), "{third} {want}");
    let dist = Dist::from(mixed);
    assert!(dist.skewness().is_nan() && dist.excess_kurtosis().is_nan());
}

/// The check of everything that needs a loss from zero up reads
/// `lower_bound()`, so no loss may lie below it: the distribution function
/// is exactly zero just under the lower bound of each severity here, the
/// wrappers over one another included. "Just under" is a part in `1e9`
/// and not the next float down, which a shift may round back onto an atom
/// at the lower end.
#[test]
fn no_loss_lies_below_the_lower_bound() {
    let lognormal = || sev(Lognormal::new(MEANLOG, SDLOG).unwrap());
    let pareto = || sev(Pareto::new(100.0, 2.0).unwrap());
    let limits = |base: SeverityDist, limits: &[f64]| {
        let weights = vec![1.0; limits.len()];
        sev(PolicyLimits::new(base, limits.to_vec(), weights).unwrap())
    };
    let affine = |base: SeverityDist, scale: f64, shift: f64| {
        sev(Affine::new(base, scale, shift).unwrap())
    };
    let window = |base: SeverityDist, lower: f64, upper: f64| {
        sev(Truncated::new(base, lower, upper).unwrap())
    };
    let mixture = |parts: Vec<(f64, SeverityDist)>| sev(Mixture::from_dists(parts).unwrap());
    let gpd = |location: f64| sev(Gpd::new(0.1, 10.0).unwrap().shifted(location).unwrap());
    let low = || limits(pareto(), &[50.0, 1000.0]);
    // Each with the lower bound it must report, where one value is right;
    // a truncation reports its window's lower end, which may lie below
    // the first loss.
    let cases: Vec<(&str, SeverityDist, Option<f64>)> = vec![
        ("lognormal", lognormal(), Some(0.0)),
        ("pareto", pareto(), Some(100.0)),
        ("gamma", sev(Gamma::new(2.0, 60.0).unwrap()), Some(0.0)),
        ("gpd from -4", gpd(-4.0), Some(-4.0)),
        ("gpd from 30", gpd(30.0), Some(30.0)),
        ("shifted lognormal", sev(shifted()), Some(-100.0)),
        ("pareto less 100", affine(pareto(), 1.0, -100.0), Some(0.0)),
        ("pareto doubled less 50", affine(pareto(), 2.0, -50.0), Some(150.0)),
        ("limits above the base", limits(pareto(), &[500.0, f64::INFINITY]), Some(100.0)),
        ("limits below the base", low(), Some(50.0)),
        ("limits below, shifted", affine(low(), 1.0, -80.0), Some(-30.0)),
        ("limits below, scaled", affine(low(), 3.0, 10.0), Some(160.0)),
        ("limits over limits", limits(low(), &[20.0, 70.0]), Some(20.0)),
        ("limits over a shift", limits(affine(pareto(), 1.0, -40.0), &[30.0, 900.0]), Some(30.0)),
        ("a window", window(lognormal(), 100.0, 500.0), None),
        ("a window over low limits", window(low(), 0.0, 500.0), None),
        ("a window over a shift", window(affine(pareto(), 1.0, -100.0), 10.0, 500.0), None),
        (
            "a mixture with low limits",
            mixture(vec![(0.5, low()), (0.5, pareto())]),
            Some(50.0),
        ),
        (
            "a mixture with a negative origin",
            mixture(vec![(0.3, sev(shifted())), (0.3, gpd(-4.0)), (0.4, low())]),
            Some(-100.0),
        ),
        (
            "a shifted mixture",
            affine(mixture(vec![(0.5, low()), (0.5, lognormal())]), 1.0, -20.0),
            Some(-20.0),
        ),
    ];
    for (name, severity, lower) in cases {
        let bound = severity.lower_bound();
        assert!(bound.is_finite(), "{name}: {bound}");
        if let Some(lower) = lower {
            assert_eq!(bound, lower, "{name}");
        }
        let below = bound - 1e-9 * bound.abs().max(1.0);
        assert_eq!(severity.cdf(below), 0.0, "{name}: from {bound}");
        assert_eq!(severity.survival(below), 1.0, "{name}");
        assert_eq!(severity.require_non_negative("severity").is_ok(), bound >= 0.0);
    }
}

/// A saved document that holds a severity which can be negative under a
/// truncation, policy limits or a scale and a shift is refused when read,
/// by the constructors' own check: the three documents below are those of
/// a generalised Pareto from zero under each wrapper, with the location
/// set to -4.
#[test]
fn a_document_of_a_wrapper_over_a_negative_severity_is_refused() {
    let base = || sev(Gpd::new(0.1, 10.0).unwrap());
    let wrapped: [Dist; 3] = [
        Truncated::new(base(), 0.0, 50.0).unwrap().into(),
        PolicyLimits::new(base(), vec![50.0], vec![1.0])
            .unwrap()
            .into(),
        Affine::new(base(), 2.0, 5.0).unwrap().into(),
    ];
    for (dist, name) in wrapped.iter().zip(["inner", "base", "inner"]) {
        let text = dist.to_json().unwrap();
        assert!(Dist::from_json(&text).is_ok(), "{text}");
        assert!(text.contains(r#""location":0.0"#), "{text}");
        let moved = text.replace(r#""location":0.0"#, r#""location":-4.0"#);
        refused(Dist::from_json(&moved), name, -4.0);
    }
    // The generalised Pareto from -4 itself reads back.
    let alone = Dist::from(Gpd::new(0.1, 10.0).unwrap().shifted(-4.0).unwrap());
    let back = Dist::from_json(&alone.to_json().unwrap()).unwrap();
    assert_eq!(back.lower_bound(), -4.0);
}

/// Under a fixed negative shift the wrapped loss may have a mean or a
/// quantile at or below zero, and a target of either stays positive: the
/// error is relative and the starts take logarithms of the targets.
#[test]
fn a_fit_under_a_negative_shift_keeps_its_targets_positive() {
    let shift = |shift: f64| [Wrapper::Affine { scale: 1.0, shift }];
    // exp(5 + 0.5 Z) - 200 has a mean of about -31.8.
    let low = Affine::new(sev(Lognormal::new(MEANLOG, SDLOG).unwrap()), 1.0, -200.0).unwrap();
    assert!(low.mean() < 0.0);
    let targets = [
        Target::new(Statistic::Mean, low.mean()),
        Target::new(Statistic::StdDev, low.std_dev()),
    ];
    let fit = fit_targets_wrapped(Family::Lognormal, &shift(-200.0), &targets, None);
    let error = fit.map(|_| ()).unwrap_err().to_string();
    assert!(error.contains("the mean target must be positive"), "{error}");
    // The 5th percentile of exp(5 + 0.5 Z) - 100 is about -34.8.
    let y = shifted();
    let fifth = y.quantile(0.05).unwrap();
    assert!(fifth < 0.0);
    let targets = [
        Target::new(Statistic::Quantile(0.05), fifth),
        Target::new(Statistic::Quantile(0.9), y.quantile(0.9).unwrap()),
    ];
    let fit = fit_targets_wrapped(Family::Lognormal, &shift(SHIFT), &targets, None);
    let error = fit.map(|_| ()).unwrap_err().to_string();
    assert!(error.contains("the quantile target must be positive"), "{error}");
}

#[test]
fn an_insurance_charge_refuses_an_aggregate_that_can_be_negative() {
    // Its charge is 1 and its savings 0 at an entry ratio of zero, which
    // holds for a loss from zero up.
    let table = InsuranceCharge::from_severity(shifted());
    refused(table, "aggregate", -100.0);
}
