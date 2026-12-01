//! Large deductible and participating dividend plans from the insurance
//! charge and savings of `prospicio_pricing::retro`
//! (`[retro-deductible-dividend]`): closed forms for exponential and gamma
//! aggregates, direct expectations over a grid and over a sample with and
//! without a per-occurrence deductible, the limiting plans, and the
//! equivalence with `RetroPlan` at matching parameters.

use prospicio_aggregate::{LossSensitivePremium, fft};
use prospicio_pricing::retro::{DeductiblePlan, DividendPlan, InsuranceCharge, RetroPlan};
use prospicio_prob::{Distribution, Gamma, Grid, Poisson};

/// Ten years of aggregate losses, as in the retro unit tests.
const YEARS: [f64; 10] = [0.0, 10.0, 30.0, 50.0, 70.0, 90.0, 120.0, 150.0, 200.0, 280.0];

fn near(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * b.abs().max(1.0)
}

/// The aggregate of four claims expected, exponential severity of mean
/// 20 on a step of 1, unlimited and with each claim held to `d`.
fn grid_aggregates(d: f64) -> (Grid, Grid) {
    let claim = Gamma::new(1.0, 20.0).unwrap();
    let (severity, _) = Grid::local_moment(&claim, 1.0, 400).unwrap();
    let (limited_severity, exact) = severity.map(|x| x.min(d)).unwrap();
    assert!(exact);
    let count = Poisson::new(4.0).unwrap();
    let (unlimited, _) = fft(&count, &severity, 4_096).unwrap();
    let (limited, report) = fft(&count, &limited_severity, 4_096).unwrap();
    assert!(report.aliasing_error < 1e-12 && report.tail_mass < 1e-12);
    (unlimited, limited)
}

fn grid_expectation(grid: &Grid, f: impl Fn(f64) -> f64) -> f64 {
    grid.probs().iter().enumerate().map(|(j, p)| p * f(grid.x(j))).sum()
}

fn sample_expectation(sample: &[f64], f: impl Fn(f64) -> f64) -> f64 {
    sample.iter().map(|&x| f(x)).sum::<f64>() / sample.len() as f64
}

#[test]
fn an_exponential_aggregate_limit_keeps_e_exp_of_minus_m_over_e() {
    let big_e = 250.0;
    let table = InsuranceCharge::from_severity(Gamma::new(1.0, big_e).unwrap()).unwrap();
    for m in [0.0, 50.0, 250.0, 400.0, 1_000.0] {
        let plan = DeductiblePlan::new(big_e, m, 40.0, 1.08, 1.05).unwrap();
        let q = plan.quote(&table).unwrap();
        let insurer = big_e * (-m / big_e).exp();
        assert!(near(q.insurer_loss, insurer, 1e-13), "M = {m}");
        assert!(near(q.aggregate_excess, insurer, 1e-13));
        assert_eq!(q.per_occurrence_excess, 0.0);
        let reimbursement = big_e * (1.0 - (-m / big_e).exp());
        assert!(near(q.reimbursement, reimbursement, 1e-13), "M = {m}");
        assert!(near(q.billed, 1.08 * reimbursement, 1e-13));
        let premium = 1.05 * (40.0 + big_e - 1.08 * reimbursement);
        assert!(near(q.premium, premium, 1e-13), "M = {m}");
        assert!(near(q.insured_cost, premium + 1.08 * reimbursement, 1e-13));
        assert!(near(q.entry_ratio, m / big_e, 1e-15));
    }
}

#[test]
fn a_gamma_aggregate_has_the_charge_one_plus_r_exp_of_minus_two_r() {
    // Shape 2: phi(r) = (1 + r) exp(-2 r), psi(r) = phi(r) + r - 1.
    let theta = 30.0;
    let big_e = 2.0 * theta;
    let table = InsuranceCharge::from_severity(Gamma::new(2.0, theta).unwrap()).unwrap();
    let phi = |r: f64| (1.0 + r) * (-2.0 * r).exp();
    let psi = |r: f64| phi(r) + r - 1.0;
    for m in [10.0, 60.0, 150.0] {
        let q = DeductiblePlan::new(big_e, m, 0.0, 1.0, 1.0)
            .unwrap()
            .quote(&table)
            .unwrap();
        assert!(near(q.insurer_loss, big_e * phi(m / big_e), 1e-13), "M = {m}");
    }
    let s = 0.6;
    for (threshold, maximum) in [(30.0, f64::INFINITY), (60.0, 12.0), (90.0, 30.0)] {
        let plan = DividendPlan::new(200.0, s, 0.02, maximum).unwrap();
        let r = plan.evaluate(&table, threshold).unwrap();
        let low = (threshold - maximum / s).max(0.0);
        let expected = 0.02 * 200.0 + s * big_e * (psi(threshold / big_e) - psi(low / big_e));
        assert!(near(r.expected_dividend, expected, 1e-13), "L0 = {threshold}");
        assert!(near(r.entry_ratio_cap, low / big_e, 1e-15));
    }
}

#[test]
fn an_exponential_dividend_is_the_closed_savings() {
    let big_e = 80.0;
    let table = InsuranceCharge::from_severity(Gamma::new(1.0, big_e).unwrap()).unwrap();
    let psi = |r: f64| (-r).exp() + r - 1.0;
    for (s, flat, maximum, threshold) in [
        (1.0, 0.0, f64::INFINITY, 80.0),
        (0.5, 0.0, f64::INFINITY, 120.0),
        (0.5, 0.05, 20.0, 120.0),
        (0.25, 0.0, 5.0, 40.0),
    ] {
        let plan = DividendPlan::new(150.0, s, flat, maximum).unwrap();
        let r = plan.evaluate(&table, threshold).unwrap();
        let low = (threshold - maximum / s).max(0.0);
        let sliding = s * big_e * (psi(threshold / big_e) - psi(low / big_e));
        let expected = flat * 150.0 + sliding;
        assert!(near(r.expected_dividend, expected, 1e-13));
        assert!(near(r.net_premium, 150.0 - expected, 1e-13));
        assert!(near(r.dividend_ratio, expected / 150.0, 1e-13));
        assert!(near(r.entry_ratio, threshold / big_e, 1e-15));
    }
}

#[test]
fn a_large_deductible_on_a_grid_matches_its_direct_expectation() {
    let d = 50.0;
    let (unlimited, limited) = grid_aggregates(d);
    let big_e = unlimited.mean();
    let e_d = limited.mean();
    let limited_m = InsuranceCharge::from_severity(limited.clone()).unwrap();
    let table_l = limited_m.clone().table_l(big_e).unwrap();
    for m in [0.0, 20.0, 45.0, 80.0, 150.0, f64::INFINITY] {
        let plan = DeductiblePlan::new(big_e, m, 15.0, 1.1, 1.03).unwrap();
        let q = plan.quote(&table_l).unwrap();
        let reimbursement = grid_expectation(&limited, |x| x.min(m));
        let aggregate_excess = grid_expectation(&limited, |x| (x - m).max(0.0));
        assert!(near(q.reimbursement, reimbursement, 1e-12), "M = {m}");
        assert!(near(q.aggregate_excess, aggregate_excess, 1e-12), "M = {m}");
        assert!(near(q.per_occurrence_excess, big_e - e_d, 1e-12));
        assert!(near(q.insurer_loss, big_e - e_d + aggregate_excess, 1e-12));
        // Table L against the limited Table M read on its own mean.
        if m.is_finite() {
            let via_limited = (big_e - e_d) + e_d * limited_m.charge(m / e_d);
            assert!(near(big_e * table_l.charge(m / big_e), via_limited, 1e-14), "M = {m}");
        }
    }
    // Uncapped: the insured reimburses all of the losses held to d.
    let open = DeductiblePlan::new(big_e, f64::INFINITY, 15.0, 1.0, 1.0).unwrap();
    let q = open.quote(&table_l).unwrap();
    assert!(near(q.reimbursement, e_d, 1e-12) && q.aggregate_excess == 0.0);
    assert!(near(q.premium, 15.0 + big_e - e_d, 1e-12));
}

#[test]
fn a_limited_table_m_is_refused_for_a_deductible() {
    let (unlimited, limited) = grid_aggregates(50.0);
    let plan = DeductiblePlan::new(unlimited.mean(), 60.0, 15.0, 1.0, 1.0).unwrap();
    let limited_m = InsuranceCharge::from_severity(limited).unwrap();
    let message = plan.quote(&limited_m).unwrap_err().to_string();
    assert!(message.contains("Table L"), "{message}");
}

#[test]
fn a_sample_with_a_per_occurrence_deductible_matches_its_averages() {
    // Each year's claims, held to 40 per occurrence.
    let years: [&[f64]; 8] = [
        &[],
        &[5.0],
        &[12.0, 60.0],
        &[30.0, 30.0, 95.0],
        &[150.0],
        &[8.0, 9.0, 10.0, 41.0],
        &[200.0, 3.0],
        &[25.0, 39.0],
    ];
    let d = 40.0;
    let ground_up: Vec<f64> = years.iter().map(|y| y.iter().sum()).collect();
    let limited: Vec<f64> = years.iter().map(|y| y.iter().map(|x| x.min(d)).sum()).collect();
    let big_e = sample_expectation(&ground_up, |x| x);
    let table_l = InsuranceCharge::from_sample(&limited).unwrap().table_l(big_e).unwrap();
    let (e, c, t, u) = (20.0, 1.06, 1.04, 0.03);
    for m in [0.0, 25.0, 60.0, 100.0, f64::INFINITY] {
        let plan = DeductiblePlan::new(big_e, m, e, c, t).unwrap().with_uncollectible(u).unwrap();
        let q = plan.quote(&table_l).unwrap();
        let reimbursement = sample_expectation(&limited, |x| x.min(m));
        assert!(near(q.reimbursement, reimbursement, 1e-12), "M = {m}");
        let insurer = sample_expectation(&ground_up, |x| x)
            - sample_expectation(&limited, |x| x.min(m));
        assert!(near(q.insurer_loss, insurer, 1e-12), "M = {m}");
        assert!(near(q.uncollectible, u * c * reimbursement, 1e-12));
        let premium = t * (e + big_e - (1.0 - u) * c * reimbursement);
        assert!(near(q.premium, premium, 1e-12), "M = {m}");
        // The cost to the insured: the guaranteed cost, less the tax the
        // reimbursements do not bear, plus the credit loading.
        let cost = plan.guaranteed_cost() - (t - 1.0) * c * reimbursement + t * u * c * reimbursement;
        assert!(near(q.insured_cost, cost, 1e-12), "M = {m}");
    }
}

#[test]
fn the_limiting_deductible_plans() {
    let table = InsuranceCharge::from_sample(&YEARS).unwrap();
    let big_e = table.expected();
    // An aggregate limit of 0: the guaranteed-cost premium.
    let plan = DeductiblePlan::new(big_e, 0.0, 30.0, 1.1, 1.03).unwrap();
    let q = plan.quote(&table).unwrap();
    assert!(near(q.premium, plan.guaranteed_cost(), 1e-14));
    assert_eq!((q.reimbursement, q.billed), (0.0, 0.0));
    assert!(near(q.insurer_loss, big_e, 1e-15));
    // No aggregate limit and no per-occurrence deductible: the plan that
    // never binds, basic premium e - (c - 1) E.
    let open = DeductiblePlan::new(big_e, f64::INFINITY, 30.0, 1.1, 1.0).unwrap();
    let q = open.quote(&table).unwrap();
    assert!(near(q.premium, 30.0 - 0.1 * big_e, 1e-13));
    assert_eq!(q.insurer_loss, 0.0);
    // A per-occurrence deductible of 0 holds every loss to 0, which leaves
    // no table to build (a zero mean); a tiny one approaches the
    // guaranteed cost, each occurrence giving up at most d.
    let d = 1e-6;
    let years: [&[f64]; 4] = [&[10.0, 20.0], &[5.0], &[], &[40.0, 1.0, 2.0]];
    let ground_up: Vec<f64> = years.iter().map(|y| y.iter().sum()).collect();
    let limited: Vec<f64> = years.iter().map(|y| y.iter().map(|x| x.min(d)).sum()).collect();
    let big_e = sample_expectation(&ground_up, |x| x);
    let table_l = InsuranceCharge::from_sample(&limited).unwrap().table_l(big_e).unwrap();
    let plan = DeductiblePlan::new(big_e, f64::INFINITY, 5.0, 1.0, 1.0).unwrap();
    let q = plan.quote(&table_l).unwrap();
    assert!((q.premium - plan.guaranteed_cost()).abs() <= 6.0 * d / 4.0 + 1e-12);
    assert!(q.premium < plan.guaranteed_cost());
}

#[test]
fn a_deductible_plan_is_the_retro_plan_with_minimum_p_and_maximum_p_plus_c_m() {
    // With a per-occurrence deductible, against a Table L; T = 1.
    let (unlimited, limited) = grid_aggregates(50.0);
    let big_e = unlimited.mean();
    let table_l = InsuranceCharge::from_severity(limited.clone()).unwrap().table_l(big_e).unwrap();
    let (e, c) = (15.0, 1.1);
    for m in [20.0, 60.0, 120.0] {
        let q = DeductiblePlan::new(big_e, m, e, c, 1.0).unwrap().quote(&table_l).unwrap();
        let retro = RetroPlan::new(big_e, e, c, 1.0, q.premium, q.premium + c * m).unwrap();
        let balanced = retro.balance(&table_l).unwrap();
        assert!(near(balanced.basic, q.premium, 1e-9), "M = {m}");
        assert!(balanced.entry_ratio_minimum.abs() < 1e-9);
        assert!(near(balanced.entry_ratio_maximum, m / big_e, 1e-9));
        // Its premium in each outcome is P + c min(A_D, M).
        let terms = retro.loss_sensitive_premium(q.premium).unwrap();
        let direct = grid_expectation(&limited, |x| terms.premium(x));
        assert!(near(direct, q.insured_cost, 1e-12), "M = {m}");
    }
}

#[test]
fn a_dividend_on_a_grid_and_a_sample_matches_its_direct_expectation() {
    let (unlimited, _) = grid_aggregates(50.0);
    let grid_table = InsuranceCharge::from_severity(unlimited.clone()).unwrap();
    let sample_table = InsuranceCharge::from_sample(&YEARS).unwrap();
    for (s, flat, maximum) in [(0.7, 0.0, f64::INFINITY), (0.5, 0.03, 15.0), (1.0, 0.1, 40.0)] {
        let plan = DividendPlan::new(120.0, s, flat, maximum).unwrap();
        for threshold in [0.0, 30.0, 75.0, 110.0, 400.0] {
            let r = plan.evaluate(&grid_table, threshold).unwrap();
            let direct = grid_expectation(&unlimited, |x| plan.dividend(threshold, x));
            assert!(near(r.expected_dividend, direct, 1e-12), "grid L0 = {threshold}");
            let r = plan.evaluate(&sample_table, threshold).unwrap();
            let direct = sample_expectation(&YEARS, |x| plan.dividend(threshold, x));
            assert!(near(r.expected_dividend, direct, 1e-12), "sample L0 = {threshold}");
        }
    }
    // On losses held to a per-occurrence limit, a Table L gives the same.
    let (unlimited, limited) = grid_aggregates(50.0);
    let table_l = InsuranceCharge::from_severity(limited.clone())
        .unwrap()
        .table_l(unlimited.mean())
        .unwrap();
    let plan = DividendPlan::new(120.0, 0.6, 0.0, 25.0).unwrap();
    for threshold in [20.0, 60.0, 100.0] {
        let r = plan.evaluate(&table_l, threshold).unwrap();
        let direct = grid_expectation(&limited, |x| plan.dividend(threshold, x));
        assert!(near(r.expected_dividend, direct, 1e-12), "Table L L0 = {threshold}");
    }
}

#[test]
fn balancing_a_dividend_plan_recovers_the_net_premium() {
    let tables = [
        InsuranceCharge::from_sample(&YEARS).unwrap(),
        InsuranceCharge::from_severity(Gamma::new(2.0, 50.0).unwrap()).unwrap(),
        InsuranceCharge::from_severity(grid_aggregates(50.0).0).unwrap(),
    ];
    for table in &tables {
        for (s, flat, maximum, target) in [
            (0.5, 0.0, f64::INFINITY, 130.0),
            (0.8, 0.02, 30.0, 135.0),
            (1.0, 0.05, 60.0, 100.0),
        ] {
            let plan = DividendPlan::new(150.0, s, flat, maximum).unwrap();
            let r = plan.balance(table, target).unwrap();
            assert!(near(r.net_premium, target, 1e-12), "{r:?}");
            // And again from the threshold it found.
            let again = plan.evaluate(table, r.threshold).unwrap();
            assert!(near(again.net_premium, target, 1e-12));
        }
    }
    // A target of the premium less the flat dividend: threshold 0.
    let plan = DividendPlan::new(150.0, 0.5, 0.04, 30.0).unwrap();
    let r = plan.balance(&tables[0], 144.0).unwrap();
    assert_eq!(r.threshold, 0.0);
    assert!(near(r.net_premium, 144.0, 1e-14));
}

#[test]
fn a_dividend_plan_is_the_one_sided_retro_plan() {
    // f = 0: P - D(L) = clamp(P - s L0 + s L, P - D_max, P), the retro
    // premium T (b + (s / T) L) with T b = P - s L0.
    let table = InsuranceCharge::from_sample(&YEARS).unwrap();
    let big_e = table.expected();
    let (e, t, p, s) = (30.0, 1.03, 150.0, 0.6);
    for maximum in [30.0, 60.0, p] {
        let plan = DividendPlan::new(p, s, 0.0, maximum).unwrap();
        let retro = RetroPlan::new(big_e, e, s / t, t, p - maximum, p).unwrap();
        let balanced = retro.balance(&table).unwrap();
        let r = plan.balance(&table, retro.guaranteed_cost()).unwrap();
        let threshold = (p - t * balanced.basic) / s;
        assert!(near(r.threshold, threshold, 1e-9), "{r:?} {balanced:?}");
        // Pointwise, the net premium is the loss-sensitive premium.
        let terms = LossSensitivePremium::new(p - s * r.threshold, s, Some(p - maximum), Some(p))
            .unwrap();
        for loss in [0.0, 10.0, 45.0, 100.0, 180.0, 300.0] {
            let net = p - plan.dividend(r.threshold, loss);
            assert!(near(net, terms.premium(loss), 1e-13), "loss {loss}");
        }
    }
}

#[test]
fn bad_inputs_are_refused() {
    let table = InsuranceCharge::from_sample(&YEARS).unwrap();
    let plan = DividendPlan::new(150.0, 0.5, 0.04, 30.0).unwrap();
    // Above the premium less the flat dividend, below the floor (the floor itself is reached).
    assert!(plan.balance(&table, 145.0).is_err());
    assert!(plan.balance(&table, 113.9).is_err());
    assert!(plan.balance(&table, f64::NAN).is_err());
    assert!(plan.balance(&table, f64::INFINITY).is_err());
    assert!(plan.evaluate(&table, -1.0).is_err());
    assert!(plan.evaluate(&table, f64::NAN).is_err());
    assert!(plan.evaluate(&table, f64::INFINITY).is_err());
    // A loss conversion factor so high the premium would be negative.
    let big_e = table.expected();
    let rich = DeductiblePlan::new(big_e, f64::INFINITY, 10.0, 5.0, 1.0).unwrap();
    assert!(rich.quote(&table).is_err());
    // A table on another expected loss.
    let other = InsuranceCharge::from_sample(&[1.0, 3.0]).unwrap();
    let plan = DeductiblePlan::new(big_e, 50.0, 10.0, 1.0, 1.0).unwrap();
    assert!(plan.quote(&other).is_err());
}

#[test]
fn a_capped_dividend_that_is_attained_balances() {
    // Every outcome of [10] pays the whole cap of 5 once the threshold is 15.
    let table = InsuranceCharge::from_sample(&[10.0]).unwrap();
    let plan = DividendPlan::new(100.0, 1.0, 0.0, 5.0).unwrap();
    let at = plan.evaluate(&table, 15.0).unwrap();
    assert_eq!(at.net_premium, 95.0);
    let balanced = plan.balance(&table, 95.0).unwrap();
    assert!(near(balanced.threshold, 15.0, 1e-9), "{}", balanced.threshold);
    assert!(near(balanced.net_premium, 95.0, 1e-12));
    let evaluated = plan.evaluate(&table, balanced.threshold).unwrap();
    assert!(near(evaluated.net_premium, 95.0, 1e-12));
    // Below the most the plan pays is still refused.
    assert!(plan.balance(&table, 94.9).is_err());
}

#[test]
fn a_tiny_share_balances_at_a_huge_threshold() {
    // Attained at 1 + 1e13: no fixed multiple of the mean brackets it.
    let table = InsuranceCharge::from_sample(&[1.0]).unwrap();
    let plan = DividendPlan::new(10.0, 1e-13, 0.0, f64::INFINITY).unwrap();
    let balanced = plan.balance(&table, 9.0).unwrap();
    assert!(near(balanced.threshold, 1.0 + 1e13, 1e-9), "{}", balanced.threshold);
    assert!(near(balanced.net_premium, 9.0, 1e-9));
}

#[test]
fn a_quote_that_overflows_is_refused_not_nan() {
    let table = InsuranceCharge::from_sample(&[2.0]).unwrap();
    let plan = DeductiblePlan::new(2.0, f64::INFINITY, 0.0, f64::MAX, 1.0)
        .unwrap()
        .with_uncollectible(1.0)
        .unwrap();
    assert!(plan.quote(&table).is_err());
    let plan = DeductiblePlan::new(2.0, f64::INFINITY, 0.0, f64::MAX, 1.0).unwrap();
    assert!(plan.quote(&table).is_err());
}

#[test]
fn a_loss_far_above_the_limit_keeps_the_whole_limit() {
    let big = 2f64.powi(54);
    let table = InsuranceCharge::from_sample(&[big]).unwrap();
    let plan = DeductiblePlan::new(big, 1.0, 0.0, 1.0, 1.0).unwrap();
    let q = plan.quote(&table).unwrap();
    assert_eq!(q.reimbursement, 1.0);
    assert_eq!(q.billed, 1.0);
}

#[test]
fn a_threshold_far_above_the_cap_pays_the_whole_cap() {
    let big = 2f64.powi(54);
    let table = InsuranceCharge::from_sample(&[1.0]).unwrap();
    let plan = DividendPlan::new(10.0, 1.0, 0.0, 1.0).unwrap();
    let result = plan.evaluate(&table, big).unwrap();
    assert_eq!(result.expected_dividend, 1.0);
}

#[test]
fn a_target_written_at_a_bound_balances() {
    // 100 (1 - 0.07) is 93, an ulp above 100 - 0.07 * 100: the premium
    // less the flat dividend, which the threshold 0 pays.
    let table = InsuranceCharge::from_sample(&[1.0]).unwrap();
    let plan = DividendPlan::new(100.0, 0.5, 0.07, f64::INFINITY).unwrap();
    let balanced = plan.balance(&table, 93.0).unwrap();
    assert_eq!(balanced.threshold, 0.0);
    assert!(near(balanced.net_premium, 93.0, 1e-12));
    assert_eq!(plan.evaluate(&table, 0.0).unwrap(), balanced);
    assert!(plan.balance(&table, 93.000001).is_err());
    // 100 - 98.8 is a few ulps above 0.01 * 100 + 0.2: the most the plan
    // pays, reached at a threshold of 10.2 when every outcome is 10.
    let table = InsuranceCharge::from_sample(&[10.0]).unwrap();
    let plan = DividendPlan::new(100.0, 1.0, 0.01, 0.2).unwrap();
    let balanced = plan.balance(&table, 98.8).unwrap();
    assert!(near(balanced.threshold, 10.2, 1e-9), "{}", balanced.threshold);
    assert!(near(balanced.net_premium, 98.8, 1e-12));
    assert!(plan.balance(&table, 98.799999).is_err());
}

#[test]
fn a_missing_loss_or_threshold_pays_no_dividend_but_nan() {
    let plan = DividendPlan::new(100.0, 0.5, 0.1, f64::INFINITY).unwrap();
    assert_eq!(plan.dividend(60.0, 40.0), 20.0);
    assert!(plan.dividend(60.0, f64::NAN).is_nan());
    assert!(plan.dividend(f64::NAN, 40.0).is_nan());
}
