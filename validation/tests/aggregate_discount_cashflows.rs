//! Curves act on book months, paths on matched simulations (#1396).
use prospicio_esg::{Esg, Step, Vasicek};
use prospicio_pricing::book::{DealBook, DealRun};
use prospicio_pricing::cashflow::{
    Base, CashflowTerms, Cashflows, MonthlyPatterns, Requirement, Term,
};
use prospicio_pricing::returns::{IrrOptions, npv_rows_deflated, npv_rows_with};
use prospicio_prob::{PredictiveDistribution, Provenance};

fn cashflows() -> Cashflows {
    let third = vec![1. / 3., 2. / 3., 1.];
    let patterns = MonthlyPatterns::new(vec![1.; 3], third.clone(), third).unwrap();
    let mut terms = CashflowTerms::new(
        100.,
        3,
        patterns,
        Requirement::new(vec![Term::new(Base::Reserve, 1.)]),
    )
    .unwrap();
    terms.commutation_requirement = Requirement::new(vec![Term::new(Base::Outstanding, 1.)]);
    terms.run(&[0.6, 1.5], &[0., 0.]).unwrap()
}

fn book(n: usize) -> DealBook {
    let run = DealRun::new("late", vec![10.; n], vec![5.; n])
        .unwrap()
        .flows(2, [-10., 12.].repeat(n), vec![0.; n], vec![10.; n])
        .unwrap()
        .inception(1);
    DealBook::new(vec![run]).unwrap()
}

fn monthly(name: &str, keys: &[i64], values: Vec<f64>) -> PredictiveDistribution {
    PredictiveDistribution::from_draws(
        vec![name.into()],
        keys.iter().map(|&m| vec![m.into()]).collect(),
        values,
        Provenance::new("monthly"),
    )
    .unwrap()
}

#[test]
fn flat_curves_reproduce_the_rate_and_leave_other_returns_unchanged() {
    let c = cashflows();
    let b = book(2);
    let opts = IrrOptions {
        extend: true,
        ..IrrOptions::default()
    };
    for r in [-0.015_f64, 0., 0.035] {
        let discount = |t: f64| (1. + r).powf(-t);
        assert_eq!(c.npv_with(&discount).unwrap(), c.npv(r).unwrap());
        let flat = b.cashflows(r, &opts).unwrap();
        let curve = b.cashflows_with(&discount, &opts).unwrap();
        assert_eq!(flat.npv, curve.npv);
        assert_eq!(flat.moic, curve.moic);
        assert_eq!(flat.flows, curve.flows);
        assert!(flat.irr.iter().all(|r| r.found));
        assert_eq!(flat.irr, curve.irr);
    }
    let count = std::cell::Cell::new(0);
    let curve = book(257)
        .cashflows_with(
            &|t| {
                count.set(count.get() + 1);
                if t == 0. {
                    1.
                } else if t == 1. / 12. {
                    0.9
                } else {
                    0.75
                }
            },
            &opts,
        )
        .unwrap();
    assert_eq!(count.get(), 3);
    assert_eq!(curve.npv, vec![0.; 257]);
}

#[test]
fn paths_follow_simulation_order_and_month_keys_across_progress_blocks() {
    let n = 257;
    let paths = monthly(
        "month",
        &[2, 0, 1],
        (0..n)
            .flat_map(|j| [0.5 + j as f64 / 512., 1., 0.75])
            .collect(),
    );
    let projected = book(n)
        .cashflows_deflated(&paths, &IrrOptions::default())
        .unwrap();
    for (i, &v) in projected.npv.iter().enumerate() {
        assert_eq!(v, -7.5 + 12. * (0.5 + i as f64 / 512.));
    }
    let paths = monthly("step", &[1, 0, 2], vec![0.9, 1., 0.8, 0.5, 1., 0.25]);
    let actual = cashflows().npv_deflated(&paths).unwrap();
    assert!((actual[0] - 46.).abs() < 1e-10);
    assert!((actual[1] - 12.5).abs() < 1e-10);
}

#[test]
fn monthly_esg_factors_align_and_quarterly_paths_are_not_silently_treated_as_monthly() {
    let esg = Esg::new(Vasicek::new(0.3, 0.04, 0.01, 0.02).unwrap());
    let paths = esg.clone().simulate(1, 2, 7).unwrap();
    let flows = cashflows();
    let values = flows.npv_deflated(&paths.deflators().unwrap()).unwrap();
    for (j, row) in flows.flows().chunks(3).enumerate() {
        let expected = row
            .iter()
            .enumerate()
            .map(|(m, x)| x * paths.deflator(j, m).unwrap())
            .sum::<f64>();
        assert_eq!(values[j], expected);
    }
    let quarterly = esg.with_step(Step::Quarterly).simulate(1, 2, 7).unwrap();
    assert!(flows.npv_deflated(&quarterly.deflators().unwrap()).is_err());
}

#[test]
fn invalid_factors_and_incomplete_paths_fail_before_mispricing() {
    let c = cashflows();
    for bad in [0.0, -1., f64::INFINITY, f64::NAN] {
        assert!(c.npv_with(&|_| bad).is_err());
    }
    for paths in [
        monthly("step", &[0, 1, 2], vec![1.; 3]),
        monthly("step", &[0, 1, 3], vec![1.; 6]),
        monthly("year", &[0, 1, 2], vec![1.; 6]),
        monthly("step", &[0, 1, 2], vec![1., 1., 1., 1., 1., 0.]),
    ] {
        assert!(c.npv_deflated(&paths).is_err());
        assert!(
            book(2)
                .cashflows_deflated(&paths, &IrrOptions::default())
                .is_err()
        );
    }
    assert!(npv_rows_with(&[1., 2., 3.], &[1., 0.9]).is_err());
    assert!(npv_rows_with(&[1.], &[]).is_err());
    assert!(npv_rows_deflated(&[1.], 0, &monthly("step", &[0], vec![1.])).is_err());
}

#[test]
fn book_paths_discount_the_investors_net_premium_on_the_class_schedule() {
    use prospicio_aggregate::{Layer, Tower};

    let layer = Layer::xol("cat", 10., 10.)
        .unwrap()
        .paid_reinstatements(2., vec![1.])
        .unwrap();
    let tower = Tower::new(vec![layer]).unwrap();
    let result = tower.apply_annual(&[0., 15.]).unwrap();
    let deal =
        DealRun::from_columns("fund", tower.investor_columns(&result, 20.).unwrap()).unwrap();
    // Gross 20 less deposit 2, with a half reinstatement costing 1 in the second simulation.
    assert_eq!(deal.premium(), &[18., 17.]);
    let schedules: &[(&str, &[f64])] = &[("late", &[0., 1.]), ("early", &[1., 0.])];
    let patterns = MonthlyPatterns::from_classes(
        &[("early", 15.), ("late", 5.)],
        schedules,
        schedules,
        vec![0., 1.],
        true,
    )
    .unwrap();
    let mut terms = CashflowTerms::new(
        20.,
        2,
        patterns,
        Requirement::new(vec![Term::new(Base::Written, 1.5)]),
    )
    .unwrap();
    terms.commutation_requirement = Requirement::new(vec![]);
    let flows = terms.run_deal(&deal).unwrap();
    // Three quarters collected immediately. At 150% collateral the investor
    // adds 3/8 of net premium. At release, the second simulation also pays 10.
    assert_eq!(flows.flows(), &[-6.75, 24.75, -6.375, 13.375]);
    let run = deal.cashflows(&terms, &flows).unwrap().inception(1);
    let paths = monthly("month", &[2, 0, 1], vec![0.75, 1., 0.875, 0.5, 1., 0.75]);
    let book = DealBook::new(vec![run]).unwrap();
    let discounted = book
        .cashflows_deflated(&paths, &IrrOptions::default())
        .unwrap();
    assert_eq!(discounted.npv, [12.65625, 1.90625]);
}
