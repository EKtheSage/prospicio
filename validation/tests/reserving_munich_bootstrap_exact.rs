//! The Munich chain ladder bootstrap (`MunichBootstrap`, `reserving-v02.md`
//! decision 39) against exact answers on small triangles, through the
//! public simulation:
//!
//! - the predictive moments of its normal process enumerated over all 3125
//!   resamples (`reference/reserving_munich_bootstrap_enumeration.csv`,
//!   `scripts/reserving_munich_bootstrap_enumeration.py`, written
//!   independently of prospicio's code): one future cell, and an origin two
//!   steps from the oldest age, within four Monte Carlo standard errors
//!   estimated from the draws;
//! - the residual process, whose standardised innovations leave each
//!   step's conditional mean the Munich mean, so the reserves' mean is the
//!   no-process one simulation by simulation, up to the innovations' noise;
//! - links whose sigma or rho is 0 (every observation at its centre):
//!   quadruples drawn whole from the donors finite where some link varies,
//!   the zero deviations kept, and the fully deterministic case.

use prospicio_prob::Distribution;
use prospicio_reserving::{
    Development, DevelopmentColumn, Error, Grain, Long, MackProcess, Month, MunichBootstrap,
    MunichBootstrapFit, MunichChainLadder, SigmaInterpolation, Triangle,
};
use prospicio_validation::{reference, triangle_columns};

const REFERENCE: &str = "reserving_munich_bootstrap_enumeration.csv";

/// A yearly cumulative triangle from rows of paid and incurred, origins
/// from 2001.
fn rows(paid: &[&[f64]], incurred: &[&[f64]]) -> Triangle {
    let (mut origin, mut age, mut p, mut i) = (vec![], vec![], vec![], vec![]);
    for (o, (pr, ir)) in paid.iter().zip(incurred).enumerate() {
        for (k, (&a, &b)) in pr.iter().zip(ir.iter()).enumerate() {
            origin.push(Month::january(2001 + o as i32));
            age.push(12 * (k as u32 + 1));
            p.push(a);
            i.push(b);
        }
    }
    Triangle::from_long(&Long {
        keys: &[],
        origin: &origin,
        development: DevelopmentColumn::Age(&age),
        values: &[("paid", &p), ("incurred", &i)],
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative: true,
    })
    .unwrap()
}

const PAID: [&[f64]; 3] = [&[80.0, 100.0, 120.0], &[75.0, 100.0, 180.0], &[90.0, 100.0]];
const INCURRED: [&[f64]; 3] = [&[100.0, 100.0, 130.0], &[170.0, 200.0, 240.0], &[165.0, 180.0]];

fn one_cell() -> Triangle {
    rows(&PAID, &INCURRED)
}

fn two_step() -> Triangle {
    let paid = [PAID[0], PAID[1], PAID[2], &[95.0]];
    let incurred = [INCURRED[0], INCURRED[1], INCURRED[2], &[250.0]];
    rows(&paid, &incurred)
}

fn boot(n_sims: usize, seed: u64, process: MackProcess) -> MunichBootstrap {
    MunichBootstrap {
        n_sims,
        seed,
        process,
        cell_levels: vec![],
        ..Default::default()
    }
}

/// As [`boot`] with Mack's rule for the sigma of the last link, which fills
/// a column of zero sigmas with 0 where the log-linear line has no point.
fn boot_mack(n_sims: usize, seed: u64, process: MackProcess) -> MunichBootstrap {
    let development = Development {
        sigma_interpolation: SigmaInterpolation::Mack,
        ..Default::default()
    };
    MunichBootstrap {
        munich: MunichChainLadder {
            paid: development.clone(),
            incurred: development,
            ..Default::default()
        },
        ..boot(n_sims, seed, process)
    }
}

/// Simulation `s`'s paid and incurred reserve: of origin `o`, or the total.
fn draws(fit: &MunichBootstrapFit, origin: Option<usize>) -> (Vec<f64>, Vec<f64>) {
    let n = fit.reserves_paid.n_components();
    let pick = |m: &[f64]| -> Vec<f64> {
        m.chunks(n)
            .map(|r| origin.map_or_else(|| r.iter().sum(), |o| r[o]))
            .collect()
    };
    (
        pick(fit.reserves_paid.draw_matrix()),
        pick(fit.reserves_incurred.draw_matrix()),
    )
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

/// A sample statistic and its Monte Carlo standard error.
struct Estimate {
    value: f64,
    se: f64,
}

fn mean_of(x: &[f64]) -> Estimate {
    let m = mean(x);
    let v = x.iter().map(|a| (a - m).powi(2)).sum::<f64>() / (x.len() - 1) as f64;
    Estimate {
        value: m,
        se: (v / x.len() as f64).sqrt(),
    }
}

fn std_dev_of(x: &[f64]) -> Estimate {
    let n = x.len() as f64;
    let m = mean(x);
    let m2 = x.iter().map(|a| (a - m).powi(2)).sum::<f64>() / n;
    let m4 = x.iter().map(|a| (a - m).powi(4)).sum::<f64>() / n;
    // The delta method: var(s) = (m4 - m2^2) / (4 n m2).
    Estimate {
        value: m2.sqrt(),
        se: ((m4 - m2 * m2) / (4.0 * n * m2)).sqrt(),
    }
}

fn covariance_of(x: &[f64], y: &[f64]) -> Estimate {
    let (mx, my) = (mean(x), mean(y));
    let products: Vec<f64> = x.iter().zip(y).map(|(a, b)| (a - mx) * (b - my)).collect();
    mean_of(&products)
}

fn probability_of(x: &[f64], at: f64) -> Estimate {
    let p = x.iter().filter(|&&a| a <= at).count() as f64 / x.len() as f64;
    Estimate {
        value: p,
        se: (p * (1.0 - p) / x.len() as f64).sqrt(),
    }
}

/// Each reference row of `dataset` against the simulation, within four
/// standard errors.
fn check_against_enumeration(dataset: &str, paid: &[f64], incurred: &[f64]) {
    let cases: Vec<_> = reference(REFERENCE)
        .into_iter()
        .filter(|c| c.get("dataset") == dataset)
        .collect();
    assert!(cases.len() >= 5, "no rows for {dataset}");
    for case in &cases {
        let expected = case.number("expected").unwrap();
        let got = match case.get("quantity") {
            "mean_paid" => mean_of(paid),
            "std_dev_paid" => std_dev_of(paid),
            "mean_incurred" => mean_of(incurred),
            "std_dev_incurred" => std_dev_of(incurred),
            "covariance" => covariance_of(paid, incurred),
            "cdf_paid_65" => probability_of(paid, 65.0),
            "cdf_incurred_110" => probability_of(incurred, 110.0),
            other => panic!("unknown quantity {other}"),
        };
        assert!(
            (got.value - expected).abs() <= 4.0 * got.se,
            "{dataset} {}: {} against the exact {expected} (standard error {})",
            case.get("quantity"),
            got.value,
            got.se
        );
    }
}

#[test]
fn one_future_cell_matches_the_exact_enumeration() {
    let fit = boot(100_000, 11, MackProcess::Normal)
        .fit(&one_cell(), "paid", "incurred")
        .unwrap();
    let (paid, incurred) = draws(&fit, Some(2));
    check_against_enumeration("one_cell", &paid, &incurred);
}

#[test]
fn two_steps_match_the_exact_enumeration() {
    let fit = boot(100_000, 12, MackProcess::Normal)
        .fit(&two_step(), "paid", "incurred")
        .unwrap();
    let (paid, incurred) = draws(&fit, None);
    check_against_enumeration("two_step", &paid, &incurred);
}

/// The difference of two runs of the same parameter draws (the same seed:
/// the picks come first in each simulation's stream) and its standard error.
fn paired(a: &[f64], b: &[f64]) -> Estimate {
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    mean_of(&d)
}

/// The residual process's innovations are the link-ratio residuals
/// standardised to mean 0 and variance 1, so each step's conditional mean is
/// the Munich mean: as the next step's mean is linear in the current pair,
/// each simulation's expected reserve is its no-process one. Unstandardised,
/// the pools' means (-0.29 and -0.49 of a standard deviation on the
/// unequal-exposure triangle) pulled the mean down.
#[test]
fn the_residual_process_keeps_the_munich_mean() {
    let unequal = rows(
        &[
            &[1000.0, 1900.0, 2350.0, 2550.0, 2620.0],
            &[100.0, 175.0, 210.0, 230.0],
            &[110.0, 190.0, 230.0],
            &[95.0, 165.0],
            &[105.0],
        ],
        &[
            &[1400.0, 2050.0, 2450.0, 2600.0, 2640.0],
            &[150.0, 205.0, 235.0, 245.0],
            &[165.0, 215.0, 245.0],
            &[140.0, 190.0],
            &[155.0],
        ],
    );
    for (tri, seed) in [(unequal, 21), (two_step(), 22)] {
        let fit = |process| {
            boot(20_000, seed, process)
                .fit(&tri, "paid", "incurred")
                .unwrap()
        };
        let (residual, none) = (fit(MackProcess::Residuals), fit(MackProcess::None));
        let n = residual.reserves_paid.n_components();
        for o in (0..n).map(Some).chain([None]) {
            let ((rp, ri), (np, ni)) = (draws(&residual, o), draws(&none, o));
            for (a, b, what) in [(&rp, &np, "paid"), (&ri, &ni, "incurred")] {
                let d = paired(a, b);
                assert!(
                    d.value.abs() <= 4.0 * d.se + 1e-9,
                    "origin {o:?} {what}: the residual process moves the mean by {} (standard \
                     error {})",
                    d.value,
                    d.se
                );
            }
        }
    }
    // The two-step triangle's paid mean against the exact one: 178.97 before
    // the residuals were standardised.
    let fit = boot(100_000, 23, MackProcess::Residuals)
        .fit(&two_step(), "paid", "incurred")
        .unwrap();
    let (paid, _) = draws(&fit, None);
    let m = mean_of(&paid);
    assert!((m.value - 177.370_906_447_670_9).abs() <= 4.0 * m.se, "{}", m.value);
}

/// A paid link (age 2 to 3) whose link ratios are all 1.5: its sigma is 0,
/// so its quadruples' paid residuals are NaN, while the other links' paid
/// residuals and every ratio residual vary.
fn mixed() -> Triangle {
    rows(
        &[
            &[100.0, 150.0, 225.0, 240.0, 250.0],
            &[80.0, 130.0, 195.0, 205.0],
            &[90.0, 140.0, 210.0],
            &[70.0, 120.0],
            &[85.0],
        ],
        &[
            &[200.0, 230.0, 260.0, 255.0, 252.0],
            &[170.0, 200.0, 215.0, 212.0],
            &[160.0, 190.0, 230.0],
            &[150.0, 175.0],
            &[180.0],
        ],
    )
}

/// The reviewer's case: both columns flat from age 2 to 3 (150 to 150, 175
/// to 175, ...), the ratios varying there. Before the donors were separated
/// from the destinations, its three quadruples `[NaN, r, NaN, r]` were
/// drawn, and their missing link residuals filled with the destination's
/// own observed link ratio.
fn flat_age() -> Triangle {
    rows(
        &[
            &[100.0, 150.0, 150.0, 158.0, 164.0],
            &[110.0, 165.0, 165.0, 185.0],
            &[120.0, 172.0, 172.0],
            &[130.0, 190.0],
            &[140.0],
        ],
        &[
            &[160.0, 175.0, 175.0, 171.0, 180.0],
            &[205.0, 183.0, 183.0, 200.0],
            &[220.0, 195.0, 195.0],
            &[240.0, 212.0],
            &[270.0],
        ],
    )
}

/// Every slot of a fit (link `k` from origin `o`), in the order of the
/// picks: link by link, then origin.
fn slots(fit: &MunichBootstrapFit) -> Vec<(usize, usize)> {
    let (n_o, n_dev) = (fit.munich.origins.len(), fit.munich.development.len());
    (0..n_dev)
        .flat_map(|k| (0..n_o).map(move |o| (o, k)))
        .filter(|&(o, k)| !fit.residuals_q_inverse[o * n_dev + k].is_nan())
        .collect()
}

/// The quadruple of slot `(o, k)`.
fn quadruple(fit: &MunichBootstrapFit, (o, k): (usize, usize)) -> [f64; 4] {
    let c = o * fit.munich.development.len() + k;
    [
        fit.residuals_paid[c],
        fit.residuals_q_inverse[c],
        fit.residuals_incurred[c],
        fit.residuals_q[c],
    ]
}

/// Paired reconstruction at every destination: moving one slot from donor
/// `a` to donor `b` moves the age's pseudo factors and ratios by exactly that
/// slot's weight times the change in each of the donor's four residuals
/// (`F* = f + r sigma / sqrt(C)` averaged with weights `C`), and leaves a
/// zero-deviation link at its observed ratio. `flat` is the number of slots
/// that are no donor.
fn check_flat_links(tri: &Triangle, flat: usize) {
    let fit = boot(5_000, 31, MackProcess::Normal)
        .fit(tri, "paid", "incurred")
        .unwrap();
    let slots = slots(&fit);
    let donors: Vec<usize> = (0..slots.len())
        .filter(|&s| quadruple(&fit, slots[s]).iter().all(|r| r.is_finite()))
        .collect();
    assert_eq!(slots.len() - donors.len(), flat);
    // A quadruple missing a residual another link needs cannot be drawn.
    for s in (0..slots.len()).filter(|s| !donors.contains(s)) {
        let mut picks = vec![donors[0]; slots.len()];
        picks[0] = s;
        assert!(matches!(fit.resampled(&picks), Err(Error::Bootstrap(_))));
    }
    let m = &fit.munich;
    let (dp, di) = (
        &m.paid.chain_ladder.development,
        &m.incurred.chain_ladder.development,
    );
    let value = |col: usize, o: usize, k: usize| tri.get(0, col, o, k);
    let (a, b) = (donors[0], donors[donors.len() - 1]);
    let (ra, rb) = (quadruple(&fit, slots[a]), quadruple(&fit, slots[b]));
    let base = fit.resampled(&vec![a; slots.len()]).unwrap();
    for (s, &(o, k)) in slots.iter().enumerate() {
        let mut picks = vec![a; slots.len()];
        picks[s] = b;
        let moved = fit.resampled(&picks).unwrap();
        let (p, i) = (value(0, o, k).unwrap(), value(1, o, k).unwrap());
        // The weights: the links at the factor, the cells at the age.
        let sum = |col: usize, linked: bool| -> f64 {
            (0..m.origins.len())
                .filter(|&x| !linked || value(col, x, k + 1).is_some())
                .filter_map(|x| value(col, x, k))
                .sum()
        };
        let shift = |dev: f64, w: f64, total: f64, j: usize| {
            if dev > 0.0 {
                w.sqrt() * dev * (rb[j] - ra[j]) / total
            } else {
                0.0
            }
        };
        let expected = [
            shift(dp.sigma[k], p, sum(0, true), 0),
            shift(m.rho_paid[k], p, sum(0, false), 1),
            shift(di.sigma[k], i, sum(1, true), 2),
            shift(m.rho_incurred[k], i, sum(1, false), 3),
        ];
        let got = [
            moved.ldf_paid[k] - base.ldf_paid[k],
            moved.q_inverse[k] - base.q_inverse[k],
            moved.ldf_incurred[k] - base.ldf_incurred[k],
            moved.q[k] - base.q[k],
        ];
        for j in 0..4 {
            assert!(
                (got[j] - expected[j]).abs() < 1e-12,
                "slot {s} ({o}, {k}) residual {j}: {} against {}",
                got[j],
                expected[j]
            );
        }
        // A zero deviation stays zero.
        if dp.sigma[k] == 0.0 {
            assert_eq!(moved.sigma_paid[k], 0.0);
        }
        if di.sigma[k] == 0.0 {
            assert_eq!(moved.sigma_incurred[k], 0.0);
        }
        assert!(moved.ultimate_paid.iter().all(|u| u.is_finite()));
        assert!(moved.ultimate_incurred.iter().all(|u| u.is_finite()));
    }
    // The simulation is finite and varies on both columns.
    assert!(fit.reserves_paid.std_dev() > 0.0);
    assert!(fit.reserves_incurred.std_dev() > 0.0);
}

#[test]
fn a_flat_link_keeps_its_zero_deviation_and_gives_no_donor() {
    let fit = boot(10, 31, MackProcess::Normal)
        .fit(&mixed(), "paid", "incurred")
        .unwrap();
    assert_eq!(fit.munich.paid.chain_ladder.development.sigma[1], 0.0);
    assert!(fit.munich.incurred.chain_ladder.development.sigma[1] > 0.0);
    check_flat_links(&mixed(), 3);
}

#[test]
fn a_flat_age_in_both_columns_gives_no_donor() {
    let fit = boot(10, 31, MackProcess::Normal)
        .fit(&flat_age(), "paid", "incurred")
        .unwrap();
    assert_eq!(fit.munich.paid.chain_ladder.development.sigma[1], 0.0);
    assert_eq!(fit.munich.incurred.chain_ladder.development.sigma[1], 0.0);
    check_flat_links(&flat_age(), 3);
}

/// Paid identical to incurred (here twice Quarg and Mack's paid history):
/// the ratios `I/P` and `P/I` are 1 everywhere, their deviations 0, and the
/// Munich correction vanishes, while the link ratios' shocks remain and are
/// drawn whole into both columns.
#[test]
fn a_constant_ratio_leaves_the_chain_ladder_bootstrap() {
    let mcl = triangle_columns("mcl", &["paid"]);
    let [_, _, n_origins, n_dev] = mcl.shape();
    let p_rows: Vec<Vec<f64>> = (0..n_origins)
        .map(|o| (0..n_dev).map_while(|d| mcl.get(0, 0, o, d)).collect())
        .collect();
    let refs: Vec<&[f64]> = p_rows.iter().map(|r| r.as_slice()).collect();
    let tri = rows(&refs, &refs);
    let fit = boot(2_000, 41, MackProcess::Normal)
        .fit(&tri, "paid", "incurred")
        .unwrap();
    assert!(fit.residuals_q_inverse.iter().all(|r| r.is_nan()));
    assert!(fit.residuals_paid.iter().any(|r| r.is_finite()));
    let n = fit.residuals_paid.iter().filter(|r| r.is_finite()).count();
    let r = fit.resampled(&(0..n).rev().collect::<Vec<_>>()).unwrap();
    assert_eq!((r.lambda_paid, r.lambda_incurred), (0.0, 0.0));
    assert_eq!(r.ldf_paid, r.ldf_incurred);
    assert!(r.q.iter().all(|q| (q - 1.0).abs() < 1e-12));
    // The two columns see the same parameters, so their spread is alike.
    let (sp, si) = (
        fit.reserves_paid.std_dev(),
        fit.reserves_incurred.std_dev(),
    );
    assert!(sp > 0.0 && (sp / si - 1.0).abs() < 0.1, "{sp} {si}");
}

/// Paid link ratios equal at every link (1.5, 1.2 and 1.1), incurred ones
/// not.
fn flat_paid() -> Triangle {
    rows(
        &[
            &[100.0, 150.0, 180.0, 198.0],
            &[80.0, 120.0, 144.0],
            &[90.0, 135.0],
            &[70.0],
        ],
        &[
            &[200.0, 230.0, 240.0, 236.0],
            &[170.0, 210.0, 205.0],
            &[160.0, 190.0],
            &[150.0],
        ],
    )
}

/// A paid column whose link ratios are equal at every link: paid is known
/// (no residual varies), and the incurred residuals are still drawn. The
/// Munich fit itself refuses it with the default log-linear sigma, which
/// has no positive sigma to extrapolate the last link's from.
#[test]
fn a_flat_column_is_deterministic_and_the_other_varies() {
    let tri = flat_paid();
    assert!(matches!(
        boot(10, 51, MackProcess::Normal).fit(&tri, "paid", "incurred"),
        Err(Error::Factor { .. })
    ));
    let fit = boot_mack(2_000, 51, MackProcess::Normal)
        .fit(&tri, "paid", "incurred")
        .unwrap();
    assert!(fit.residuals_paid.iter().all(|r| r.is_nan()));
    assert!(fit.residuals_incurred.iter().any(|r| r.is_finite()));
    assert!(fit.reserves_incurred.std_dev() > 0.0);
}

/// The total paid and incurred reserves of the point fit, each ultimate
/// less the latest paid as the bootstrap's.
fn point_totals(fit: &MunichBootstrapFit) -> (f64, f64) {
    let m = &fit.munich;
    let total = |ultimate: &[f64]| -> f64 {
        ultimate.iter().zip(&m.latest_paid).map(|(u, l)| u - l).sum()
    };
    (total(&m.ultimate_paid), total(&m.ultimate_incurred))
}

/// Whether every draw is `value` (a deterministic column), up to the
/// round-off of ratios such as 1.2.
fn all_at(draws: &[f64], value: f64) -> bool {
    draws.iter().all(|d| (d - value).abs() <= 1e-9 * value.abs().max(1.0))
}

/// The residual process against no process on the same parameter draws:
/// each origin's and the total's reserves keep their mean. Returns the
/// residual process's fit.
fn residual_against_none(
    make: impl Fn(MackProcess) -> MunichBootstrap,
    tri: &Triangle,
    paid: &str,
    incurred: &str,
) -> MunichBootstrapFit {
    let fit = |process| make(process).fit(tri, paid, incurred).unwrap();
    let (residual, none) = (fit(MackProcess::Residuals), fit(MackProcess::None));
    let n = residual.reserves_paid.n_components();
    for o in (0..n).map(Some).chain([None]) {
        let ((rp, ri), (np, ni)) = (draws(&residual, o), draws(&none, o));
        for (a, b, what) in [(&rp, &np, "paid"), (&ri, &ni, "incurred")] {
            assert!(a.iter().all(|x| x.is_finite()), "origin {o:?} {what}");
            let d = paired(a, b);
            assert!(
                d.value.abs() <= 4.0 * d.se + 1e-9,
                "origin {o:?} {what}: the residual process moves the mean by {} (standard error {})",
                d.value,
                d.se
            );
        }
    }
    residual
}

/// The residual process needs a pool only where a step's variance is
/// positive. A column flat at every link has sigma 0 at every step (Mack's
/// rule fills the last link's from zeros with 0) and no residual to
/// standardise: it stays at its forecast in every simulation, as under the
/// normal process, while the other column draws its standardised residuals
/// with the Munich mean. Either column can be the flat one.
#[test]
fn the_residual_process_leaves_a_flat_column_at_its_forecast() {
    let tri = flat_paid();
    for (paid, incurred, paid_flat) in [("paid", "incurred", true), ("incurred", "paid", false)] {
        let residual = residual_against_none(|p| boot_mack(4_000, 52, p), &tri, paid, incurred);
        let point = point_totals(&residual);
        let normal = boot_mack(4_000, 52, MackProcess::Normal)
            .fit(&tri, paid, incurred)
            .unwrap();
        for fit in [&residual, &normal] {
            let (dp, di) = draws(fit, None);
            let (flat, varying, at) = if paid_flat {
                (dp, di, point.0)
            } else {
                (di, dp, point.1)
            };
            assert!(all_at(&flat, at), "{paid}: the flat column moves");
            let sd = std_dev_of(&varying).value;
            assert!(sd > 1.0, "{paid}: the other column's sd is {sd}");
        }
    }
}

/// The residual process where only some links are flat (one paid link, or
/// one age in both columns): those steps' variance is 0, the others draw
/// from their column's pool, and the mean is kept.
#[test]
fn the_residual_process_with_flat_links_keeps_the_munich_mean() {
    for (tri, seed) in [(mixed(), 53), (flat_age(), 54)] {
        let residual = residual_against_none(|p| boot(10_000, seed, p), &tri, "paid", "incurred");
        assert!(residual.reserves_paid.std_dev() > 0.0);
        assert!(residual.reserves_incurred.std_dev() > 0.0);
    }
}

/// Paid flat from age 1 to 2 and incurred flat from age 2 to 3: every
/// quadruple is NaN in a residual another link needs, so none can be drawn
/// whole, and the fit says so rather than fill one from the destination.
#[test]
fn no_whole_quadruple_is_an_error() {
    let tri = rows(
        &[
            &[100.0, 150.0, 165.0, 170.0],
            &[80.0, 120.0, 140.0],
            &[90.0, 135.0],
            &[70.0],
        ],
        &[
            &[200.0, 240.0, 300.0, 290.0],
            &[170.0, 200.0, 250.0],
            &[160.0, 190.0],
            &[150.0],
        ],
    );
    let munich = boot_mack(10, 71, MackProcess::Normal).munich;
    let point = munich.fit(&tri, "paid", "incurred").unwrap();
    assert_eq!(point.paid.chain_ladder.development.sigma[0], 0.0);
    assert_eq!(point.incurred.chain_ladder.development.sigma[1], 0.0);
    let fit = boot_mack(10, 71, MackProcess::Normal).fit(&tri, "paid", "incurred");
    assert!(matches!(fit, Err(Error::Bootstrap(_))), "{fit:?}");
}

/// Every link ratio and every ratio equal at each age: nothing varies, and
/// each simulation is the Munich point estimate.
#[test]
fn a_fully_flat_triangle_is_deterministic() {
    let paid: [&[f64]; 4] = [
        &[100.0, 150.0, 180.0, 198.0],
        &[80.0, 120.0, 144.0],
        &[90.0, 135.0],
        &[70.0],
    ];
    let incurred: Vec<Vec<f64>> = paid.iter().map(|r| r.iter().map(|x| 2.0 * x).collect()).collect();
    let incurred: Vec<&[f64]> = incurred.iter().map(|r| r.as_slice()).collect();
    let tri = rows(&paid, &incurred);
    for process in [MackProcess::Normal, MackProcess::Residuals] {
        for (paid, incurred) in [("paid", "incurred"), ("incurred", "paid")] {
            let fit = boot_mack(500, 61, process)
                .fit(&tri, paid, incurred)
                .unwrap();
            let (point_paid, point_incurred) = point_totals(&fit);
            let (dp, di) = draws(&fit, None);
            assert!(all_at(&dp, point_paid), "{process:?} {paid}");
            assert!(all_at(&di, point_incurred), "{process:?} {paid}");
        }
    }
}

/// Every origin fully developed: no cell is projected, so no process draws
/// and the residual process needs no pool. Paid reserves are 0 and incurred
/// ones the latest incurred less the latest paid, in every simulation.
#[test]
fn with_no_cell_to_project_every_process_gives_the_latest() {
    let tri = rows(
        &[&[100.0, 150.0, 165.0], &[80.0, 125.0, 140.0], &[90.0, 130.0, 150.0]],
        &[&[200.0, 230.0, 240.0], &[170.0, 215.0, 205.0], &[160.0, 190.0, 200.0]],
    );
    for process in [MackProcess::Normal, MackProcess::Residuals] {
        let fit = boot(100, 1, process).fit(&tri, "paid", "incurred").unwrap();
        let (paid, incurred) = draws(&fit, None);
        assert!(all_at(&paid, 0.0), "{process:?}");
        assert!(all_at(&incurred, 75.0 + 65.0 + 50.0), "{process:?}");
    }
}
