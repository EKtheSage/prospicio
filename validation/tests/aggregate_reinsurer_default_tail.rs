//! Tail dependence in reinsurer default (`[reinsurer-default-tail]`,
//! `docs/design/reinsurer-default.md` decision (g) and "Tail dependence"):
//! `Panel::factor` with a Student t or Clayton `DefaultFactor`, against
//! closed forms that condition on each year's rank, exact joint defaults,
//! and its bits on 1, 2, 3 and 8 threads.
//!
//! The gross losses are fixed (lognormal quantiles, so no two years tie and
//! year `i` has rank `i`, `U_i` uniform on `(i/n, (i+1)/n)`), and only the
//! default draws are random. Given the rank `u`, reinsurer `r` defaults
//! with probability
//!
//! - Gaussian: `Phi((Phi^{-1}(p) + sqrt(rho) Phi^{-1}(u)) / sqrt(1 - rho))`;
//! - Student t with `nu` degrees of freedom: the conditional t,
//!   `t_{nu+1}((q - sqrt(rho) y) sqrt((nu + 1) / ((1 - rho)(nu + y^2))))`
//!   with `q = t_nu^{-1}(p)` and `y = t_nu^{-1}(1 - u)`, which the panel
//!   reaches by drawing the chi-square mixing variable given `y`;
//! - Clayton with `theta`: `dC(s, p) / ds` at `s = 1 - u`, whose average
//!   over the year's interval is `(C(1 - lo, p) - C(1 - hi, p)) / (hi -
//!   lo)`, `C(a, b) = (a^{-theta} + b^{-theta} - 1)^{-1/theta}`.
//!
//! The Gaussian and t forms are averaged over the year's interval by
//! Gauss-Legendre quadrature with the library's quantile functions, not the
//! panel's code. Each reinsurer's frequency of default, its frequency in the
//! worst 1% of years and its mean credit loss must agree within four
//! standard errors, and so must the frequency with which two reinsurers
//! default together, against the bivariate normal (Gaussian), a
//! one-dimensional integral over the mixing variable of the bivariate
//! normal (t), and `C(p_r, p_s)` (Clayton). The tail factors must put more
//! defaults in the worst years than the Gaussian at the same correlation,
//! by many standard errors, and over a long payout keep each reinsurer's
//! probability in every period, even at `theta = 200` and `nu = 0.5`,
//! where the later periods' mixing variable is mostly below `f64`'s range.

use prospicio_aggregate::{
    DefaultFactor, EventSet, Layer, Panel, Payout, Reinsurer, Setoff, Tower, simulate_events,
};
use prospicio_math::special::{
    bivariate_norm_cdf, ln_gamma, norm_cdf, norm_quantile, student_t_cdf, student_t_quantile,
};
use prospicio_prob::{Empirical, KeyValue, Lognormal, Poisson, PredictiveDistribution};

/// Simulated years for the moment checks.
const N_YEARS: usize = 200_000;

/// How many standard errors a simulated moment may be from its closed form.
const MAX_Z: f64 = 4.0;

const LAYER: &str = "2m xs 1m";

/// The worst years: the top 1%.
const TOP: usize = N_YEARS / 100;

fn tower() -> Tower {
    Tower::new(vec![Layer::xol(LAYER, 2e6, 1e6).unwrap()]).unwrap()
}

/// `N_YEARS` gross losses at the lognormal's quantiles `(i + 1/2) / n`, in
/// increasing order, so year `i` has rank `i`.
fn gross() -> Vec<f64> {
    (0..N_YEARS)
        .map(|i| (13.5 + 1.2 * norm_quantile((i as f64 + 0.5) / N_YEARS as f64)).exp())
        .collect()
}

fn column(pd: &PredictiveDistribution, kind: &str, name: &str) -> Vec<f64> {
    let key = vec![KeyValue::from(kind), KeyValue::from(name)];
    Empirical::draws(&pd.marginal(&key).unwrap()).to_vec()
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

/// Asserts `got` within `MAX_Z` standard errors `se` of `want`.
fn close(what: &str, got: f64, want: f64, se: f64) {
    let z = (got - want) / se;
    assert!(
        z.abs() < MAX_Z,
        "{what}: simulated {got}, closed form {want}, {z:.2} standard errors"
    );
}

/// One reinsurer: its terms and its line on the layer.
struct Re {
    name: &'static str,
    p: f64,
    recovery: f64,
    rho: f64,
    line: f64,
}

/// Three reinsurers: two with wrong-way risk, one (`rho = 0`) without.
const PANEL: [Re; 3] = [
    Re {
        name: "Re A",
        p: 0.05,
        recovery: 0.4,
        rho: 0.3,
        line: 0.5,
    },
    Re {
        name: "Re B",
        p: 0.02,
        recovery: 0.3,
        rho: 0.6,
        line: 0.3,
    },
    Re {
        name: "Re C",
        p: 0.1,
        recovery: 0.5,
        rho: 0.0,
        line: 0.2,
    },
];

fn panel(res: &[Re], factor: DefaultFactor) -> Panel {
    let mut panel = Panel::new(
        res.iter()
            .map(|r| {
                Reinsurer::new(r.name, r.p, r.recovery)
                    .unwrap()
                    .correlation(r.rho)
                    .unwrap()
            })
            .collect(),
    )
    .unwrap()
    .factor(factor)
    .unwrap();
    for r in res {
        panel = panel.line(r.name, LAYER, r.line).unwrap();
    }
    panel
}

/// Five-point Gauss-Legendre nodes and weights on (-1, 1).
const NODES: [(f64, f64); 5] = [
    (-0.906_179_845_938_664, 0.236_926_885_056_189_1),
    (-0.538_469_310_105_683_1, 0.478_628_670_499_366_5),
    (0.0, 0.568_888_888_888_888_9),
    (0.538_469_310_105_683_1, 0.478_628_670_499_366_5),
    (0.906_179_845_938_664, 0.236_926_885_056_189_1),
];

/// The Clayton copula `C(a, b)`.
fn clayton_copula(a: f64, b: f64, theta: f64) -> f64 {
    if a <= 0.0 || b <= 0.0 {
        return 0.0;
    }
    (a.powf(-theta) + b.powf(-theta) - 1.0).powf(-1.0 / theta)
}

/// Reinsurer `r`'s probability of default averaged over year `i`'s rank
/// interval.
fn in_year(factor: DefaultFactor, r: &Re, i: usize) -> f64 {
    let n = N_YEARS as f64;
    let (lo, hi) = (i as f64 / n, (i + 1) as f64 / n);
    match factor {
        DefaultFactor::Clayton { theta, .. } => {
            (clayton_copula(1.0 - lo, r.p, theta) - clayton_copula(1.0 - hi, r.p, theta))
                / (hi - lo)
        }
        _ if r.rho == 0.0 => r.p,
        _ => NODES
            .iter()
            .map(|&(t, w)| 0.5 * w * given(factor, r, (i as f64 + 0.5 + 0.5 * t) / n))
            .sum(),
    }
}

/// The Gaussian or t probability of default given the rank `u`.
fn given(factor: DefaultFactor, r: &Re, u: f64) -> f64 {
    match factor {
        DefaultFactor::StudentT { df: nu, .. } => {
            let q = student_t_quantile(r.p, nu);
            let y = student_t_quantile(1.0 - u, nu);
            student_t_cdf(
                (q - r.rho.sqrt() * y) * ((nu + 1.0) / ((1.0 - r.rho) * (nu + y * y))).sqrt(),
                nu + 1.0,
            )
        }
        _ => norm_cdf(
            (norm_quantile(r.p) + r.rho.sqrt() * norm_quantile(u)) / (1.0 - r.rho).sqrt(),
        ),
    }
}

/// The probability that reinsurers `a` and `b` default in the same year.
fn joint(factor: DefaultFactor, a: &Re, b: &Re) -> f64 {
    match factor {
        DefaultFactor::Clayton { theta, .. } => clayton_copula(a.p, b.p, theta),
        _ if a.rho == 0.0 || b.rho == 0.0 => a.p * b.p,
        DefaultFactor::StudentT { df: nu, .. } => {
            // `E[Phi_2(sqrt(W) q_a, sqrt(W) q_b; sqrt(rho_a rho_b))]` over
            // `W = 2 Lambda / nu`, `Lambda` Gamma(nu / 2, 1), by the
            // trapezoid rule in `x = ln Lambda`.
            let (qa, qb) = (student_t_quantile(a.p, nu), student_t_quantile(b.p, nu));
            let r = (a.rho * b.rho).sqrt();
            let shape = 0.5 * nu;
            let (lo, hi, h) = (-60.0 / shape.min(1.0), 6.0, 1e-3);
            let steps = ((hi - lo) / h) as usize;
            (0..=steps)
                .map(|k| {
                    let x = lo + k as f64 * h;
                    let density = (shape * x - x.exp() - ln_gamma(shape)).exp();
                    let w = 2.0 * x.exp() / nu;
                    let weight = if k == 0 || k == steps { 0.5 } else { 1.0 };
                    weight * h * density * bivariate_norm_cdf(w.sqrt() * qa, w.sqrt() * qb, r)
                })
                .sum()
        }
        _ => bivariate_norm_cdf(norm_quantile(a.p), norm_quantile(b.p), (a.rho * b.rho).sqrt()),
    }
}

/// Checks a panel under `factor` against the closed forms; returns Re A's
/// simulated frequency of default in the worst 1% of years, its closed form
/// and its standard error.
fn check(factor: DefaultFactor, seed: u64) -> (f64, f64, f64) {
    let years = tower().apply_annual(&gross()).unwrap();
    let x = column(&years, "ceded", LAYER);
    let by = panel(&PANEL, factor).by_reinsurer(&years, seed).unwrap();
    let n = N_YEARS as f64;
    let mut top = (0.0, 0.0, 0.0);
    let mut defaults = Vec::new();
    for (k, r) in PANEL.iter().enumerate() {
        let what = format!("{} under {factor:?}", r.name);
        let p: Vec<f64> = (0..N_YEARS).map(|i| in_year(factor, r, i)).collect();
        // The quadrature keeps the reinsurer's probability of default.
        assert!(
            (mean(&p) / r.p - 1.0).abs() < 1e-4,
            "{what}: {} for {}",
            mean(&p),
            r.p
        );
        let d = column(&by, "default", r.name);
        let var: f64 = p.iter().map(|&p| p * (1.0 - p)).sum();
        close(
            &format!("{what}'s frequency of default"),
            mean(&d),
            mean(&p),
            var.sqrt() / n,
        );
        // In the worst 1% of years.
        let worst = N_YEARS - TOP..N_YEARS;
        let want = mean(&p[worst.clone()]);
        let var: f64 = p[worst.clone()].iter().map(|&p| p * (1.0 - p)).sum();
        let se = var.sqrt() / TOP as f64;
        let got = mean(&d[worst]);
        close(&format!("{what}'s frequency in the worst years"), got, want, se);
        if k == 0 {
            top = (got, want, se);
        }
        // The credit loss: `(1 - R) s X` when it defaults.
        let loss: Vec<f64> = x.iter().map(|&x| (1.0 - r.recovery) * r.line * x).collect();
        let m: f64 = p.iter().zip(&loss).map(|(p, l)| p * l).sum();
        let v: f64 = p.iter().zip(&loss).map(|(p, l)| p * (1.0 - p) * l * l).sum();
        let credit = column(&by, "credit_loss", r.name);
        close(
            &format!("{what}'s mean credit loss"),
            mean(&credit),
            m / n,
            v.sqrt() / n,
        );
        defaults.push(d);
    }
    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
        let want = joint(factor, &PANEL[a], &PANEL[b]);
        let both = defaults[a]
            .iter()
            .zip(&defaults[b])
            .filter(|&(&x, &y)| x == 1.0 && y == 1.0)
            .count() as f64
            / n;
        close(
            &format!("{} and {} defaulting together under {factor:?}", PANEL[a].name, PANEL[b].name),
            both,
            want,
            (want * (1.0 - want) / n).sqrt(),
        );
    }
    top
}

#[test]
fn a_gaussian_factor_matches_vasicek() {
    check(DefaultFactor::Gaussian, 2026);
}

#[test]
fn a_t_factor_matches_the_conditional_t_and_the_bivariate_t() {
    check(DefaultFactor::student_t(3.0).unwrap(), 2027);
}

#[test]
fn a_clayton_factor_matches_the_clayton_copula() {
    check(DefaultFactor::clayton(2.0).unwrap(), 2028);
}

#[test]
fn tail_factors_put_more_defaults_in_the_worst_years() {
    // At the same correlations, a t factor with 3 degrees of freedom puts
    // more of Re A's defaults in the worst 1% of years than the Gaussian,
    // and so does a Clayton factor with Kendall's tau 1/2.
    let (g, g_want, g_se) = check(DefaultFactor::Gaussian, 11);
    for factor in [
        DefaultFactor::student_t(3.0).unwrap(),
        DefaultFactor::clayton(2.0).unwrap(),
    ] {
        let (t, t_want, t_se) = check(factor, 11);
        let se = (g_se * g_se + t_se * t_se).sqrt();
        assert!(t_want - g_want > 8.0 * se, "{factor:?}: {t_want} against {g_want}");
        assert!(t - g > 4.0 * se, "{factor:?}: simulated {t} against {g}");
    }
}

#[test]
fn a_payout_keeps_each_periods_probability_under_a_tail_factor() {
    // Period 1 is the year's, and each later period draws its own factor,
    // so a reinsurer defaults by period 4 with probability `1 - (1 -
    // p)^4` under any factor. At `theta = 200` and `nu = 0.5` the later
    // periods' mixing variable, Gamma(1/200) and Gamma(1/4), mostly lies
    // below `f64::MIN_POSITIVE`: drawn out of logs it would underflow to 0
    // and default every reinsurer.
    let years = tower().apply_annual(&gross()).unwrap();
    let payout = Payout::new(vec![0.1, 0.2, 0.3, 0.4]).unwrap();
    let n = N_YEARS as f64;
    for (factor, seed) in [
        (DefaultFactor::student_t(0.5).unwrap(), 3),
        (DefaultFactor::student_t(3.0).unwrap(), 4),
        (DefaultFactor::clayton(200.0).unwrap(), 5),
        (DefaultFactor::clayton(0.5).unwrap(), 6),
    ] {
        let p = panel(&PANEL, factor);
        let by = p.by_reinsurer_payout(&years, &payout, seed).unwrap();
        let first = p.by_reinsurer(&years, seed).unwrap();
        for r in &PANEL {
            let what = format!("{} under {factor:?}", r.name);
            let want = 1.0 - (1.0 - r.p).powi(4);
            let got = mean(&column(&by, "default", r.name));
            close(
                &format!("{what}'s default by period 4"),
                got,
                want,
                (want * (1.0 - want) / n).sqrt(),
            );
            // Period 1 draws as the one-year result does.
            let d1 = column(&first, "default", r.name);
            let d = column(&by, "default", r.name);
            assert!(d1.iter().zip(&d).all(|(a, b)| a <= b), "{what}");
        }
    }
}

#[test]
fn a_t_factor_keeps_each_periods_probability_down_to_its_smallest_df() {
    // 20,000 years of the same gross loss, all tied, so that each year's
    // rank is drawn at random; one reinsurer with p = 0.01 and rho = 0.3,
    // over payouts of 1, 2 and 3 periods. It defaults by period k with
    // probability 1 - (1 - p)^k under any factor. At 1e-12 degrees of
    // freedom (now refused) the t quantiles left f64's range and the later
    // periods' mixing variable underflowed: 25.6% defaulted in period 1
    // and 84% by period 3. At the smallest df accepted, 0.25, every
    // quantile and the mixing variable stay finite.
    const N: usize = 20_000;
    let tower = Tower::new(vec![Layer::xol(LAYER, 10.0, 10.0).unwrap()]).unwrap();
    let years = tower.apply_annual(&vec![15.0; N]).unwrap();
    let re = [Re {
        name: "Re A",
        p: 0.01,
        recovery: 0.4,
        rho: 0.3,
        line: 1.0,
    }];
    for df in [0.25, 0.5, 3.0] {
        let p = panel(&re, DefaultFactor::student_t(df).unwrap());
        for k in 1..=3 {
            let payout = Payout::new(vec![1.0 / k as f64; k]).unwrap();
            let by = p.by_reinsurer_payout(&years, &payout, 7).unwrap();
            let got = mean(&column(&by, "default", "Re A"));
            let want = 1.0 - (1.0 - 0.01_f64).powi(k as i32);
            let z = (got - want) / (want * (1.0 - want) / N as f64).sqrt();
            assert!(
                z.abs() < 3.0,
                "{df} degrees of freedom, by period {k}: {got} against {want}, {z:.2} standard errors"
            );
        }
    }
}

#[test]
fn a_tail_factor_is_saved_at_its_own_format_versions() {
    // Panel and tower format versions: 1 and 11 for a Gaussian panel, 2
    // and 12 with a set-off, and 3 and 13 with a factor other than the
    // Gaussian, set-off or not, so that a reader of version 2 (which
    // refuses any factor) or of version 1 (which would read the panel as
    // Gaussian) refuses the document by its version.
    let version = |text: &str| -> u64 {
        let doc: serde_json::Value = serde_json::from_str(text).unwrap();
        doc["format_version"].as_u64().unwrap()
    };
    let setoff = || Setoff::counterparty().reinstatement_premiums();
    let tower = tower();
    let plain = panel(&PANEL, DefaultFactor::Gaussian);
    let cases = [
        (plain.clone(), 1, 11),
        (plain.clone().setoff(setoff()), 2, 12),
        (
            panel(&PANEL, DefaultFactor::student_t(0.25).unwrap()),
            3,
            13,
        ),
        (panel(&PANEL, DefaultFactor::clayton(2.0).unwrap()), 3, 13),
        (
            panel(&PANEL, DefaultFactor::student_t(4.0).unwrap()).setoff(setoff()),
            3,
            13,
        ),
    ];
    for (p, own, with) in cases {
        let text = p.to_json();
        assert_eq!(version(&text), own, "{text}");
        assert_eq!(Panel::from_json(&text).unwrap(), p);
        let doc = tower.to_json_with_panel(&p);
        assert_eq!(version(&doc), with, "{doc}");
        let (t, back) = Tower::from_json_with_panel(&doc).unwrap();
        assert_eq!((t, back), (tower.clone(), Some(p.clone())));
        // One version on is refused.
        let newer = text.replacen(
            &format!("\"format_version\":{own}"),
            &format!("\"format_version\":{}", own + 1),
            1,
        );
        assert_ne!(newer, text);
        assert_eq!(Panel::from_json(&newer).is_err(), own == 3);
    }
    // Fewer than 0.25 degrees of freedom are refused, built or read.
    for df in [1e-12, 0.1, 0.24] {
        assert!(DefaultFactor::student_t(df).is_err(), "{df}");
        let text = panel(&PANEL, DefaultFactor::student_t(4.0).unwrap())
            .to_json()
            .replacen("\"df\":4.0", &format!("\"df\":{df}"), 1);
        assert!(Panel::from_json(&text).is_err(), "{df}");
    }
}

/// Enough years that every thread count below splits them into many tasks.
const N_SIMS: usize = 6_000;

fn in_pool<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(f)
}

fn bits(pd: &PredictiveDistribution) -> Vec<u64> {
    pd.draw_matrix().iter().map(|x| x.to_bits()).collect()
}

#[test]
fn tail_factors_give_the_same_bits_on_any_number_of_threads() {
    let events = simulate_events(
        &Poisson::new(4.0).unwrap(),
        &Lognormal::new(12.0, 1.5).unwrap(),
        N_SIMS,
        11,
    )
    .unwrap();
    let tower = tower();
    let flat = tower.apply(&events).unwrap();
    let years: Vec<EventSet> = (0..3)
        .map(|t| {
            let block = (t * N_SIMS / 3..(t + 1) * N_SIMS / 3)
                .map(|i| events.events(i).to_vec())
                .collect();
            EventSet::from_years(block, 11).unwrap()
        })
        .collect();
    let term = tower.apply_term(&years).unwrap();
    let payout = Payout::new(vec![0.4, 0.3, 0.2, 0.1]).unwrap();
    for factor in [
        DefaultFactor::student_t(3.0).unwrap(),
        DefaultFactor::student_t(0.5).unwrap(),
        DefaultFactor::clayton(2.0).unwrap(),
        DefaultFactor::clayton(200.0).unwrap(),
    ] {
        let p = panel(&PANEL, factor);
        let run = || {
            [
                p.apply(&flat, 7).unwrap(),
                p.by_reinsurer(&flat, 7).unwrap(),
                p.apply_term(&term, 3, 7).unwrap(),
                p.by_reinsurer_term(&term, 3, 7).unwrap(),
                p.apply_payout(&flat, &payout, 7).unwrap(),
                p.by_reinsurer_payout(&flat, &payout, 7).unwrap(),
            ]
            .map(|pd| bits(&pd))
        };
        let one = in_pool(1, run);
        for threads in [2, 3, 8] {
            assert!(in_pool(threads, run) == one, "{factor:?} on {threads} threads");
        }
    }
}
