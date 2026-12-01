//! Set-off on reinsurer default (`[reinsurer-default-setoff]`,
//! `docs/design/reinsurer-default.md` decision (c)): `Panel::setoff` with a
//! `Setoff`, per layer and across a reinsurer's layers, against closed
//! forms that condition on each year's ceded losses, and its bits on 1, 2,
//! 3 and 8 threads.
//!
//! The tower has a reinstatement at 100% and a flat ceding commission on
//! its lower layer and a profit commission on its upper one, whose premium
//! is partly unpaid. Given the year, what the cedant owes on each layer is
//! known in closed form from the ceded losses: `P_1 = (0.25 X_1 - 25,000)^+`
//! (the reinstatement premium less the commission) and `P_2 = (150,000 -
//! 0.2 (210,000 - X_2)^+)^+` (the unpaid premium less the profit
//! commission). A reinsurer's exposure is then `sum s_l (X_l - P_l)^+` per
//! layer, or `(sum s_l X_l - sum s_l P_l)^+` across its layers, and its
//! credit loss when it defaults `L = (1 - R) (E - C)^+`, split by layer as
//! `Setoff` documents. The gross losses are fixed (lognormal quantiles, so
//! year `i` has rank `i`), and only the default draws are random: given the
//! year, reinsurer `r` defaults with probability `p_r` (independent
//! default) or `p_r(Z)` averaged over the year's rank interval by
//! quadrature (wrong-way risk), and two reinsurers default together with
//! the product averaged the same way. The simulated means and variances
//! must agree within four standard errors.

use prospicio_aggregate::{
    EventSet, Layer, Panel, Payout, Reinsurer, Setoff, Tower, simulate_events,
};
use prospicio_math::special::{norm_cdf, norm_quantile};
use prospicio_prob::{Empirical, KeyValue, Lognormal, Poisson, PredictiveDistribution};

/// Simulated years for the moment checks.
const N_YEARS: usize = 200_000;

/// How many standard errors a simulated moment may be from its closed form.
const MAX_Z: f64 = 4.0;

const LAYERS: [&str; 2] = ["1m xs 1m", "3m xs 2m"];

/// The upper layer's premium still unpaid at default.
const UNPAID: f64 = 1.5e5;

fn tower() -> Tower {
    Tower::new(vec![
        Layer::xol(LAYERS[0], 1e6, 1e6)
            .unwrap()
            .paid_reinstatements(2.5e5, vec![1.0])
            .unwrap()
            .ceding_commission(0.1)
            .unwrap(),
        Layer::xol(LAYERS[1], 3e6, 2e6)
            .unwrap()
            .deposit_premium(3e5)
            .unwrap()
            .profit_commission(0.2, 0.3)
            .unwrap(),
    ])
    .unwrap()
}

/// The set-off of the module's doc, `per_layer` or `counterparty`.
fn setoff(scope: Setoff) -> Setoff {
    scope
        .reinstatement_premiums()
        .ceding_commissions()
        .profit_commissions()
        .unpaid_premium(LAYERS[1], UNPAID)
        .unwrap()
}

/// What the cedant owes on each layer in a year ceding `x`.
fn owed(x: [f64; 2]) -> [f64; 2] {
    [
        (0.25 * x[0] - 2.5e4).max(0.0),
        (UNPAID - 0.2 * (2.1e5 - x[1]).max(0.0)).max(0.0),
    ]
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

/// Asserts `got` within `MAX_Z` standard errors `se` of `want`.
fn close(what: &str, got: f64, want: f64, se: f64) {
    let z = (got - want) / se;
    assert!(
        z.abs() < MAX_Z,
        "{what}: simulated {got}, closed form {want}, {z:.2} standard errors"
    );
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
            panel = panel.line(r.name, LAYERS[l], s).unwrap();
        }
    }
    panel
}

/// `r`'s credit loss by layer if it defaults in a year ceding `x`.
fn loss_by_layer(r: &Re, x: [f64; 2], counterparty: bool) -> [f64; 2] {
    let pay = owed(x);
    let s = r.lines;
    let (e, base, weights) = if counterparty {
        let gross = s[0] * x[0] + s[1] * x[1];
        let debt = s[0] * pay[0] + s[1] * pay[1];
        ((gross - debt).max(0.0), gross, [s[0] * x[0], s[1] * x[1]])
    } else {
        let w = [
            s[0] * (x[0] - pay[0]).max(0.0),
            s[1] * (x[1] - pay[1]).max(0.0),
        ];
        (w[0] + w[1], w[0] + w[1], w)
    };
    if base <= 0.0 {
        return [0.0, 0.0];
    }
    let loss = (1.0 - r.recovery) * (e - r.collateral).max(0.0);
    [loss * weights[0] / base, loss * weights[1] / base]
}

/// `f(U)` averaged over year `i`'s rank interval `(i/n, (i+1)/n)`, by
/// five-point Gauss-Legendre quadrature.
fn over_rank(i: usize, n: usize, f: impl Fn(f64) -> f64) -> f64 {
    const NODES: [(f64, f64); 5] = [
        (-0.906_179_845_938_664, 0.236_926_885_056_189_1),
        (-0.538_469_310_105_683_1, 0.478_628_670_499_366_5),
        (0.0, 0.568_888_888_888_888_9),
        (0.538_469_310_105_683_1, 0.478_628_670_499_366_5),
        (0.906_179_845_938_664, 0.236_926_885_056_189_1),
    ];
    NODES
        .iter()
        .map(|&(t, w)| 0.5 * w * f((i as f64 + 0.5 + 0.5 * t) / n as f64))
        .sum()
}

/// `r`'s probability of default given the year's rank `u`.
fn given(r: &Re, u: f64) -> f64 {
    if r.rho == 0.0 {
        return r.p;
    }
    let z = -norm_quantile(u);
    norm_cdf((norm_quantile(r.p) - r.rho.sqrt() * z) / (1.0 - r.rho).sqrt())
}

/// Checks a panel of `res` with each set-off against the closed forms.
fn check(res: &[Re], seed: u64) {
    let years = tower().apply_annual(&gross()).unwrap();
    let x: Vec<[f64; 2]> = {
        let (a, b) = (
            column(&years, "ceded", LAYERS[0]),
            column(&years, "ceded", LAYERS[1]),
        );
        a.into_iter().zip(b).map(|(a, b)| [a, b]).collect()
    };
    // The tower's premiums and commissions are those `owed` assumes.
    let rp = column(&years, "reinstatement_premium", LAYERS[0]);
    let cc = column(&years, "ceding_commission", LAYERS[0]);
    let pc = column(&years, "profit_commission", LAYERS[1]);
    for i in 0..N_YEARS {
        assert!((rp[i] - 0.25 * x[i][0]).abs() <= 1e-9 * x[i][0], "year {i}");
        assert!((cc[i] - 2.5e4).abs() < 1e-6);
        assert!((pc[i] - 0.2 * (2.1e5 - x[i][1]).max(0.0)).abs() < 1e-6);
    }
    let n = N_YEARS as f64;
    // Each year's probability of default, and of joint default, by
    // reinsurer.
    let p: Vec<Vec<f64>> = res
        .iter()
        .map(|r| (0..N_YEARS).map(|i| over_rank(i, N_YEARS, |u| given(r, u))).collect())
        .collect();
    let joint: Vec<f64> = (0..N_YEARS)
        .map(|i| over_rank(i, N_YEARS, |u| given(&res[0], u) * given(&res[1], u)))
        .collect();
    for counterparty in [false, true] {
        let scope = if counterparty {
            Setoff::counterparty()
        } else {
            Setoff::per_layer()
        };
        let netted = panel(res).setoff(setoff(scope));
        let after = netted.apply(&years, seed).unwrap();
        let by = netted.by_reinsurer(&years, seed).unwrap();
        let mut layer_mean = [0.0; 2];
        let mut layer_var = [0.0; 2];
        let (mut total_mean, mut total_second, mut total_var) = (0.0, 0.0, 0.0);
        let mut losses: Vec<Vec<[f64; 2]>> = Vec::new();
        for (k, r) in res.iter().enumerate() {
            let by_year: Vec<[f64; 2]> =
                x.iter().map(|&xi| loss_by_layer(r, xi, counterparty)).collect();
            let (mut m, mut s2, mut v) = (0.0, 0.0, 0.0);
            for (i, by) in by_year.iter().enumerate() {
                let (pi, loss) = (p[k][i], by[0] + by[1]);
                m += pi * loss;
                s2 += pi * loss * loss;
                v += pi * (1.0 - pi) * loss * loss;
                for l in 0..2 {
                    layer_mean[l] += pi * by[l];
                    layer_var[l] += pi * (1.0 - pi) * by[l] * by[l];
                }
            }
            let what = format!("{} ({})", r.name, if counterparty { "counterparty" } else { "per layer" });
            let credit = column(&by, "credit_loss", r.name);
            close(&format!("{what}'s mean credit loss"), mean(&credit), m / n, (v / n / n).sqrt());
            let (got, se) = variance_and_se(&credit);
            close(&format!("{what}'s credit loss variance"), got, s2 / n - (m / n).powi(2), se);
            total_mean += m;
            total_second += s2;
            total_var += v;
            losses.push(by_year);
        }
        for (l, layer) in LAYERS.iter().enumerate() {
            close(
                &format!("mean credit loss on {layer}"),
                mean(&column(&after, "credit_loss", layer)),
                layer_mean[l] / n,
                (layer_var[l] / n / n).sqrt(),
            );
        }
        // The panel's credit loss, the sum over the layers: the two
        // reinsurers default together with the joint probability.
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
        let cross: f64 = (0..N_YEARS)
            .map(|i| {
                let (a, b) = (&losses[0][i], &losses[1][i]);
                2.0 * joint[i] * (a[0] + a[1]) * (b[0] + b[1])
            })
            .sum();
        let (got, se) = variance_and_se(&total);
        close(
            "the panel's credit loss variance",
            got,
            (total_second + cross) / n - (total_mean / n).powi(2),
            se,
        );
        // The set-off lowers the credit loss, and no layer loses more than
        // it ceded.
        let plain = panel(res).apply(&years, seed).unwrap();
        for (l, layer) in LAYERS.iter().enumerate() {
            let (c, c0) = (
                column(&after, "credit_loss", layer),
                column(&plain, "credit_loss", layer),
            );
            for i in 0..N_YEARS {
                assert!(c[i] >= 0.0 && c[i] <= x[i][l], "{layer}, year {i}");
                assert!(c[i] <= c0[i] + 1e-9 * c0[i], "{layer}, year {i}");
            }
        }
        assert!(mean(&total) < mean(&column(&plain, "credit_loss", LAYERS[1])) + mean(&column(&plain, "credit_loss", LAYERS[0])));
    }
}

#[test]
fn independent_default_with_a_set_off_matches_the_closed_forms() {
    check(
        &[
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
        ],
        2026,
    );
}

#[test]
fn wrong_way_default_with_a_set_off_matches_the_quadrature() {
    check(
        &[
            Re {
                name: "Re A",
                p: 0.1,
                recovery: 0.4,
                collateral: 3e5,
                rho: 0.3,
                lines: [0.5, 0.3],
            },
            Re {
                name: "Re B",
                p: 0.05,
                recovery: 0.3,
                collateral: 0.0,
                rho: 0.6,
                lines: [0.5, 0.7],
            },
        ],
        1130,
    );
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
fn a_set_off_gives_the_same_bits_on_any_number_of_threads() {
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
    let labelled = events
        .clone()
        .with_labels(vec![("peril".into(), labels)])
        .unwrap();
    let tower = tower();
    let flat = tower.apply(&events).unwrap();
    let by_label = tower.apply(&labelled).unwrap();
    let years: Vec<EventSet> = (0..3)
        .map(|t| {
            let block = (t * N_SIMS / 3..(t + 1) * N_SIMS / 3)
                .map(|i| events.events(i).to_vec())
                .collect();
            EventSet::from_years(block, 11).unwrap()
        })
        .collect();
    let term = tower.apply_term(&years).unwrap();
    let payout = Payout::new(vec![0.6, 0.4])
        .unwrap()
        .layer(LAYERS[1], vec![0.1, 0.2, 0.3, 0.4])
        .unwrap();
    let res = [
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
            lines: [0.5, 0.7],
        },
    ];
    for scope in [Setoff::per_layer(), Setoff::counterparty()] {
        let panel = panel(&res).setoff(setoff(scope));
        let run = || {
            (
                bits(&panel.apply(&flat, 5).unwrap()),
                bits(&panel.apply(&by_label, 5).unwrap()),
                bits(&panel.by_reinsurer(&flat, 5).unwrap()),
                bits(&panel.apply_term(&term, 3, 5).unwrap()),
                bits(&panel.by_reinsurer_term(&term, 3, 5).unwrap()),
                bits(&panel.apply_payout(&flat, &payout, 5).unwrap()),
                bits(&panel.by_reinsurer_payout(&flat, &payout, 5).unwrap()),
            )
        };
        let one = in_pool(1, run);
        for threads in [2, 3, 8] {
            assert!(in_pool(threads, run) == one, "{threads} threads differ from one");
        }
    }
}
