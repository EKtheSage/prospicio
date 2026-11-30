//! Reinsurer default part way through a long payout
//! (`[reinsurer-default-payout]`, `docs/design/reinsurer-default.md`
//! decision (e)): `Panel::apply_payout` and `Panel::by_reinsurer_payout`
//! against closed forms that condition on each year's ceded losses.
//!
//! The gross losses are fixed (lognormal quantiles, so no two years tie and
//! year `i` has rank `i`), and only the default draws are random. Given the
//! year, a reinsurer that defaults in period `k` loses
//! `L_k = (1 - R) (E_k - C)^+`, with `E_k` what it has not yet paid, so its
//! credit loss has mean `sum_k P(k) L_k` and second moment
//! `sum_k P(k) L_k^2`, where `P(k)` is the probability that it first
//! defaults in period `k`. With independent default (`rho = 0`) `P(k) =
//! (1 - p)^{k-1} p`; with wrong-way risk period 1's probability is
//! `p_r(Z)` averaged over the year's rank interval (by quadrature), and the
//! later periods draw their own standard normal factor, so `P(k) = (1 -
//! pbar_i) (1 - p)^{k-2} p` for `k >= 2`. The simulated means and variances
//! must agree within four standard errors, the standard errors coming from
//! the same conditional moments (law of total variance). Joint default in
//! the later periods is checked against `bivariate_norm_cdf`, and the bits
//! against 1, 2, 3 and 8 threads.

use prospicio_aggregate::{
    EventSet, Layer, Panel, Payout, Reinsurer, Tower, simulate_events,
};
use prospicio_math::special::{bivariate_norm_cdf, norm_cdf, norm_quantile};
use prospicio_prob::{Empirical, KeyValue, Lognormal, Poisson, PredictiveDistribution};

/// Simulated years for the moment checks.
const N_YEARS: usize = 200_000;

/// How many standard errors a simulated moment may be from its closed form.
const MAX_Z: f64 = 4.0;

const LAYERS: [&str; 2] = ["1m xs 1m", "3m xs 2m"];

/// Property-like in two periods on the lower layer, casualty-like over
/// four on the upper one.
const PATTERNS: [&[f64]; 2] = [&[0.6, 0.4], &[0.1, 0.2, 0.3, 0.4]];

fn tower() -> Tower {
    Tower::new(vec![
        Layer::xol(LAYERS[0], 1e6, 1e6).unwrap(),
        Layer::xol(LAYERS[1], 3e6, 2e6).unwrap(),
    ])
    .unwrap()
}

fn payout() -> Payout {
    Payout::new(PATTERNS[0].to_vec())
        .unwrap()
        .layer(LAYERS[1], PATTERNS[1].to_vec())
        .unwrap()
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

/// The sample variance and its standard error, from the fourth central
/// moment.
fn variance_and_se(x: &[f64]) -> (f64, f64) {
    let (m, n) = (mean(x), x.len() as f64);
    let m2 = x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / n;
    let m4 = x.iter().map(|v| (v - m).powi(4)).sum::<f64>() / n;
    (m2 * n / (n - 1.0), ((m4 - m2 * m2) / n).sqrt())
}

/// One reinsurer: its terms and its lines on the two layers.
struct Re {
    name: &'static str,
    p: f64,
    recovery: f64,
    collateral: f64,
    rho: f64,
    lines: [f64; 2],
}

fn panel(res: &[Re]) -> Panel {
    let mut panel = Panel::new(
        res.iter()
            .map(|r| {
                Reinsurer::new(r.name, r.p, r.recovery)
                    .unwrap()
                    .collateral(r.collateral)
                    .unwrap()
                    .correlation(r.rho)
                    .unwrap()
            })
            .collect(),
    )
    .unwrap();
    for r in res {
        for (l, &s) in r.lines.iter().enumerate() {
            if s > 0.0 {
                panel = panel.line(r.name, LAYERS[l], s).unwrap();
            }
        }
    }
    panel
}

/// The number of settlement periods, and each layer's share unpaid at the
/// start of each period.
fn unpaid() -> (usize, [Vec<f64>; 2]) {
    let periods = PATTERNS.iter().map(|p| p.len()).max().unwrap();
    let tail = |pattern: &[f64]| -> Vec<f64> {
        (0..periods)
            .map(|k| pattern.iter().skip(k).sum::<f64>())
            .collect()
    };
    (periods, [tail(PATTERNS[0]), tail(PATTERNS[1])])
}

/// Year `i`'s credit loss if `r` defaults in period `k` (from 0), by layer.
fn loss_by_layer(r: &Re, x: [f64; 2], tails: &[Vec<f64>; 2], k: usize) -> [f64; 2] {
    let owed = [
        r.lines[0] * tails[0][k] * x[0],
        r.lines[1] * tails[1][k] * x[1],
    ];
    let e = owed[0] + owed[1];
    if e <= 0.0 {
        return [0.0, 0.0];
    }
    let loss = (1.0 - r.recovery) * (e - r.collateral).max(0.0);
    [loss * owed[0] / e, loss * owed[1] / e]
}

/// The probability that `r` first defaults in each period, given period
/// 1's probability of default `first`.
fn first_default(r: &Re, first: f64, periods: usize) -> Vec<f64> {
    let mut probs = vec![first];
    let mut survived = 1.0 - first;
    for _ in 1..periods {
        probs.push(survived * r.p);
        survived *= 1.0 - r.p;
    }
    probs
}

/// Conditional mean and second moment, by layer and in all, of `r`'s
/// credit loss in year `i`.
struct Moments {
    mean: [f64; 2],
    second: [f64; 2],
    total_mean: f64,
    total_second: f64,
}

fn moments(r: &Re, x: [f64; 2], tails: &[Vec<f64>; 2], probs: &[f64]) -> Moments {
    let mut m = Moments {
        mean: [0.0; 2],
        second: [0.0; 2],
        total_mean: 0.0,
        total_second: 0.0,
    };
    for (k, &pk) in probs.iter().enumerate() {
        let by = loss_by_layer(r, x, tails, k);
        let total = by[0] + by[1];
        for (l, &c) in by.iter().enumerate() {
            m.mean[l] += pk * c;
            m.second[l] += pk * c * c;
        }
        m.total_mean += pk * total;
        m.total_second += pk * total * total;
    }
    m
}

/// Asserts `got` within `MAX_Z` standard errors `se` of `want`.
fn close(what: &str, got: f64, want: f64, se: f64) {
    let z = (got - want) / se;
    assert!(
        z.abs() < MAX_Z,
        "{what}: simulated {got}, closed form {want}, {z:.2} standard errors"
    );
}

#[test]
fn independent_default_over_a_payout_matches_the_closed_forms() {
    let years = tower().apply_annual(&gross()).unwrap();
    let x: Vec<[f64; 2]> = {
        let (a, b) = (
            column(&years, "ceded", LAYERS[0]),
            column(&years, "ceded", LAYERS[1]),
        );
        a.into_iter().zip(b).map(|(a, b)| [a, b]).collect()
    };
    let res = [
        Re {
            name: "Re A",
            p: 0.08,
            recovery: 0.4,
            collateral: 4e5,
            rho: 0.0,
            lines: [0.5, 0.3],
        },
        Re {
            name: "Re B",
            p: 0.15,
            recovery: 0.3,
            collateral: 0.0,
            rho: 0.0,
            lines: [0.5, 0.7],
        },
    ];
    let panel = panel(&res);
    let (periods, tails) = unpaid();
    let after = panel.apply_payout(&years, &payout(), 2026).unwrap();
    let by = panel.by_reinsurer_payout(&years, &payout(), 2026).unwrap();
    let n = N_YEARS as f64;
    // Conditional means and variances, summed over the years; given the
    // year the reinsurers default independently.
    let mut layer_mean = [0.0; 2];
    let mut layer_var = [0.0; 2];
    let (mut total_mean, mut total_var, mut total_second) = (0.0, 0.0, 0.0);
    for re in &res {
        let probs = first_default(re, re.p, periods);
        let (mut m, mut v, mut s2) = (0.0, 0.0, 0.0);
        for xi in &x {
            let mo = moments(re, *xi, &tails, &probs);
            m += mo.total_mean;
            v += mo.total_second - mo.total_mean * mo.total_mean;
            s2 += mo.total_second;
            for l in 0..2 {
                layer_mean[l] += mo.mean[l];
                layer_var[l] += mo.second[l] - mo.mean[l] * mo.mean[l];
            }
        }
        let credit = column(&by, "credit_loss", re.name);
        close(
            &format!("{}'s mean credit loss", re.name),
            mean(&credit),
            m / n,
            (v / n / n).sqrt(),
        );
        // The variance: law of total variance over the fixed years.
        let want = s2 / n - (m / n).powi(2);
        let (got, se) = variance_and_se(&credit);
        close(&format!("{}'s credit loss variance", re.name), got, want, se);
        // Default by the last period.
        let want = 1.0 - (1.0 - re.p).powi(periods as i32);
        let got = mean(&column(&by, "default", re.name));
        close(
            &format!("{}'s default by period {periods}", re.name),
            got,
            want,
            (want * (1.0 - want) / n).sqrt(),
        );
        total_mean += m;
        total_var += v;
        total_second += s2;
    }
    for (l, layer) in LAYERS.iter().enumerate() {
        close(
            &format!("mean credit loss on {layer}"),
            mean(&column(&after, "credit_loss", layer)),
            layer_mean[l] / n,
            (layer_var[l] / n / n).sqrt(),
        );
    }
    // The panel's credit loss: the sum over the layers.
    let total: Vec<f64> = column(&after, "credit_loss", LAYERS[0])
        .iter()
        .zip(column(&after, "credit_loss", LAYERS[1]))
        .map(|(a, b)| a + b)
        .collect();
    close(
        "the panel's mean credit loss",
        mean(&total),
        total_mean / n,
        (total_var / n / n).sqrt(),
    );
    // Across reinsurers the conditional means covary through the year.
    let cross: f64 = x
        .iter()
        .map(|xi| {
            let m: Vec<f64> = res
                .iter()
                .map(|re| moments(re, *xi, &tails, &first_default(re, re.p, periods)).total_mean)
                .collect();
            2.0 * m[0] * m[1]
        })
        .sum();
    let want = (total_second + cross) / n - (total_mean / n).powi(2);
    let (got, se) = variance_and_se(&total);
    close("the panel's credit loss variance", got, want, se);
}

/// Period 1's probability of default for year `i` of `n`, ranked `i`:
/// `p_r(Z)` averaged over `U` in `(i/n, (i+1)/n)`, by five-point
/// Gauss-Legendre quadrature.
fn first_given_rank(p: f64, rho: f64, i: usize, n: usize) -> f64 {
    const NODES: [(f64, f64); 5] = [
        (-0.906_179_845_938_664, 0.236_926_885_056_189_1),
        (-0.538_469_310_105_683_1, 0.478_628_670_499_366_5),
        (0.0, 0.568_888_888_888_888_9),
        (0.538_469_310_105_683_1, 0.478_628_670_499_366_5),
        (0.906_179_845_938_664, 0.236_926_885_056_189_1),
    ];
    let q = norm_quantile(p);
    NODES
        .iter()
        .map(|&(t, w)| {
            let u = (i as f64 + 0.5 + 0.5 * t) / n as f64;
            let z = -norm_quantile(u);
            0.5 * w * norm_cdf((q - rho.sqrt() * z) / (1.0 - rho).sqrt())
        })
        .sum()
}

#[test]
fn wrong_way_default_over_a_payout_matches_the_quadrature() {
    let years = tower().apply_annual(&gross()).unwrap();
    let x: Vec<[f64; 2]> = {
        let (a, b) = (
            column(&years, "ceded", LAYERS[0]),
            column(&years, "ceded", LAYERS[1]),
        );
        a.into_iter().zip(b).map(|(a, b)| [a, b]).collect()
    };
    let res = [
        Re {
            name: "Re A",
            p: 0.1,
            recovery: 0.4,
            collateral: 3e5,
            rho: 0.3,
            lines: [0.4, 0.6],
        },
        Re {
            name: "Re B",
            p: 0.15,
            recovery: 0.2,
            collateral: 0.0,
            rho: 0.5,
            lines: [0.6, 0.4],
        },
    ];
    let panel = panel(&res);
    let (periods, tails) = unpaid();
    let seed = 7;
    let once = panel.by_reinsurer(&years, seed).unwrap();
    let by = panel.by_reinsurer_payout(&years, &payout(), seed).unwrap();
    let n = N_YEARS as f64;
    for re in &res {
        let (mut m, mut v, mut first) = (0.0, 0.0, 0.0);
        for (i, xi) in x.iter().enumerate() {
            let p1 = first_given_rank(re.p, re.rho, i, N_YEARS);
            first += p1;
            let mo = moments(re, *xi, &tails, &first_default(re, p1, periods));
            m += mo.total_mean;
            v += mo.total_second - mo.total_mean * mo.total_mean;
        }
        let credit = column(&by, "credit_loss", re.name);
        close(
            &format!("{}'s mean credit loss with wrong-way risk", re.name),
            mean(&credit),
            m / n,
            (v / n / n).sqrt(),
        );
        // Period 1 keeps the one-year probability, and the quadrature
        // averages to it.
        assert!((first / n - re.p).abs() < 1e-6, "{} against {}", first / n, re.p);
        let want = 1.0 - (1.0 - re.p).powi(periods as i32);
        close(
            &format!("{}'s default by period {periods}", re.name),
            mean(&column(&by, "default", re.name)),
            want,
            (want * (1.0 - want) / n).sqrt(),
        );
    }
    // Joint default in the later periods: both survive period 1 (the year's
    // factor, standard normal over the years), then both default in periods
    // 2..=K, whose factors are fresh standard normals.
    let (a, b) = (&res[0], &res[1]);
    let both_survive = |a: &Re, b: &Re| -> f64 {
        let r = (a.rho * b.rho).sqrt();
        1.0 - a.p - b.p + bivariate_norm_cdf(norm_quantile(a.p), norm_quantile(b.p), r)
    };
    let s = both_survive(a, b);
    let k = periods as i32 - 1;
    let want = s * (1.0 - (1.0 - a.p).powi(k) - (1.0 - b.p).powi(k) + s.powi(k));
    let later = |name: &str| -> Vec<bool> {
        column(&by, "default", name)
            .iter()
            .zip(column(&once, "default", name))
            .map(|(&all, first)| all == 1.0 && first == 0.0)
            .collect()
    };
    let (la, lb) = (later(a.name), later(b.name));
    let got = la.iter().zip(&lb).filter(|(a, b)| **a && **b).count() as f64 / n;
    close(
        "joint default in the later periods",
        got,
        want,
        (want * (1.0 - want) / n).sqrt(),
    );
    // And with no correlation in the later periods it would be lower.
    let independent = |p: f64| 1.0 - (1.0 - p).powi(k);
    assert!(want > (1.0 - a.p) * (1.0 - b.p) * independent(a.p) * independent(b.p));
}

#[test]
fn the_payout_draws_give_the_same_bits_on_any_number_of_threads() {
    const N_SIMS: usize = 6_000;
    let events = simulate_events(
        &Poisson::new(4.0).unwrap(),
        &Lognormal::new(12.0, 1.5).unwrap(),
        N_SIMS,
        11,
    )
    .unwrap();
    let n: usize = (0..N_SIMS).map(|i| events.events(i).len()).sum();
    let perils = ["flood", "quake", "wind"];
    let labels = (0..n).map(|k| perils[k % 3].to_string()).collect();
    let labelled: EventSet = events
        .clone()
        .with_labels(vec![("peril".into(), labels)])
        .unwrap();
    let tower = tower();
    let flat = tower.apply(&events).unwrap();
    let by_label = tower.apply(&labelled).unwrap();
    let panel = panel(&[
        Re {
            name: "Re A",
            p: 0.05,
            recovery: 0.4,
            collateral: 5e5,
            rho: 0.4,
            lines: [0.5, 0.3],
        },
        Re {
            name: "Re B",
            p: 0.2,
            recovery: 0.3,
            collateral: 0.0,
            rho: 0.0,
            lines: [0.5, 0.0],
        },
        Re {
            name: "Re C",
            p: 0.1,
            recovery: 0.5,
            collateral: 0.0,
            rho: 0.7,
            lines: [0.0, 0.7],
        },
    ]);
    let payout = payout();
    let run = || {
        (
            bits(&panel.apply_payout(&flat, &payout, 5).unwrap()),
            bits(&panel.apply_payout(&by_label, &payout, 5).unwrap()),
            bits(&panel.by_reinsurer_payout(&flat, &payout, 5).unwrap()),
        )
    };
    let one = in_pool(1, run);
    for threads in [2, 3, 8] {
        assert!(in_pool(threads, run) == one, "{threads} threads differ from one");
    }
}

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
