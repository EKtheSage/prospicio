use super::*;

fn curve() -> DiscountCurve {
    DiscountCurve::flat(0.05).unwrap()
}

fn example_1(claims: f64) -> Group {
    let cash = ExpectedCashFlows::new(3)
        .with_premiums(vec![900.0, 0.0, 0.0])
        .with_claims(vec![claims; 3]);
    Group::recognise(cash, 120.0, curve(), GroupOptions::default()).unwrap()
}

/// Every row list runs from its opening to its closing, and both
/// reconciliations close on the same liability.
fn assert_closes(p: &GroupPeriod) {
    let sum: f64 = p.by_component[..p.by_component.len() - 1]
        .iter()
        .map(ComponentRow::total)
        .sum();
    let closing = p.component(ComponentLine::Closing).unwrap().total();
    assert!((sum - closing).abs() < 1e-9, "{sum} vs {closing}");
    let sum: f64 = p.by_coverage[..p.by_coverage.len() - 1]
        .iter()
        .map(CoverageRow::total)
        .sum();
    let closing_cov = p.coverage(CoverageLine::Closing).unwrap();
    assert!(
        (sum - closing_cov.total()).abs() < 1e-9,
        "{sum} vs {}",
        closing_cov.total()
    );
    assert!((closing - closing_cov.total()).abs() < 1e-9);
    for (columns, closing) in [
        (
            p.by_coverage
                .iter()
                .map(|r| r.loss_component)
                .collect::<Vec<_>>(),
            closing_cov.loss_component,
        ),
        (
            p.by_coverage.iter().map(|r| r.incurred_claims).collect(),
            closing_cov.incurred_claims,
        ),
    ] {
        let sum: f64 = columns[..columns.len() - 1].iter().sum();
        assert!((sum - closing).abs() < 1e-9, "{sum} vs {closing}");
    }
}

#[test]
fn a_profitable_group_has_a_csm_and_an_onerous_one_a_loss_component() {
    let profitable = example_1(200.0).balances();
    assert!(profitable.csm > 0.0 && profitable.loss_component == 0.0);
    let onerous = example_1(400.0).balances();
    assert!(onerous.csm == 0.0 && onerous.loss_component > 0.0);
    assert!((onerous.loss_component - onerous.fulfilment_cash_flows()).abs() < 1e-12);
}

#[test]
fn both_reconciliations_close_with_surprises_every_period() {
    let mut g = Group::recognise(
        ExpectedCashFlows::new(3)
            .with_premiums(vec![500.0, 300.0, 200.0])
            .with_claims(vec![300.0, 300.0, 300.0])
            .with_expenses(vec![20.0; 3])
            .with_acquisition(vec![50.0, 0.0, 0.0])
            .with_investment_component(vec![30.0; 3])
            .with_timing(
                CashFlowTiming::StartOfPeriod,
                CashFlowTiming::MidPeriod,
                CashFlowTiming::StartOfPeriod,
            ),
        60.0,
        DiscountCurve::spot(&[1.0, 3.0], &[0.03, 0.05]).unwrap(),
        GroupOptions {
            coverage_units: Some(vec![3.0, 2.0, 1.0]),
            discount_coverage_units: true,
            period_years: 1.0,
            ..GroupOptions::default()
        },
    )
    .unwrap();
    let periods = [
        (
            520.0,
            5.0,
            340.0,
            55.0,
            vec![290.0, 260.0],
            vec![360.0, 380.0],
            45.0,
        ),
        (280.0, 0.0, 250.0, 0.0, vec![200.0], vec![500.0], 30.0),
        (200.0, 0.0, 600.0, 0.0, vec![], vec![], 0.0),
    ];
    for (premiums, future, claims, acquisition, p_next, c_next, ra) in periods {
        let n = p_next.len();
        let inputs = PeriodInputs::new(
            ActualCashFlows {
                premiums,
                premiums_for_future_service: future,
                claims,
                expenses: 25.0,
                acquisition,
                investment_component: 30.0,
            },
            ExpectedCashFlows::new(n)
                .with_premiums(p_next)
                .with_claims(c_next)
                .with_expenses(vec![20.0; n])
                .with_investment_component(vec![30.0; n])
                .with_timing(
                    CashFlowTiming::StartOfPeriod,
                    CashFlowTiming::MidPeriod,
                    CashFlowTiming::StartOfPeriod,
                ),
            ra,
        );
        let p = g.roll_forward(&inputs).unwrap();
        assert_closes(&p);
        assert!(p.closing.csm >= 0.0 && p.closing.loss_component >= 0.0);
        assert!(p.closing.csm == 0.0 || p.closing.loss_component == 0.0);
    }
    let last = g.balances();
    assert!(last.liability().abs() < 1e-9 && last.loss_component == 0.0);
    assert!(
        g.roll_forward(&PeriodInputs::new(
            ActualCashFlows::default(),
            ExpectedCashFlows::new(0),
            0.0
        ))
        .is_err()
    );
}

#[test]
fn a_group_without_surprises_releases_everything_by_the_end() {
    let mut g = example_1(200.0);
    let mut profit = 0.0;
    for left in [2, 1, 0] {
        let p = g
            .roll_forward(&PeriodInputs::new(
                g.as_expected(),
                ExpectedCashFlows::new(left).with_claims(vec![200.0; left]),
                40.0 * left as f64,
            ))
            .unwrap();
        assert_closes(&p);
        profit += p.profit();
    }
    // The total profit is the premium less the claims paid.
    assert!((profit - 300.0).abs() < 1e-9, "{profit}");
    assert!(g.balances().liability().abs() < 1e-9);
}

#[test]
fn the_inputs_are_checked() {
    let cash = ExpectedCashFlows::new(2).with_claims(vec![1.0]);
    assert!(matches!(
        Group::recognise(cash, 0.0, curve(), GroupOptions::default()),
        Err(Error::LengthMismatch { .. })
    ));
    let cash = ExpectedCashFlows::new(1).with_claims(vec![f64::NAN]);
    assert!(Group::recognise(cash, 0.0, curve(), GroupOptions::default()).is_err());
    let cash = ExpectedCashFlows::new(1);
    assert!(Group::recognise(cash.clone(), -1.0, curve(), GroupOptions::default()).is_err());
    let none = GroupOptions {
        coverage_units: Some(vec![0.0]),
        ..GroupOptions::default()
    };
    assert!(Group::recognise(cash.clone(), 0.0, curve(), none).is_err());
    let mut g = Group::recognise(cash, 0.0, curve(), GroupOptions::default()).unwrap();
    let bad = PeriodInputs::new(
        ActualCashFlows::default(),
        ExpectedCashFlows::new(0),
        f64::INFINITY,
    );
    assert!(g.roll_forward(&bad).is_err());
}

fn allocated(allocation: FinanceAllocation, crediting: Option<Vec<f64>>) -> GroupOptions {
    GroupOptions {
        oci: true,
        allocation,
        crediting_rates: crediting,
        ..GroupOptions::default()
    }
}

#[test]
fn the_allocations_are_checked() {
    let cash = || {
        ExpectedCashFlows::new(3)
            .with_premiums(vec![900.0, 0.0, 0.0])
            .with_claims(vec![200.0; 3])
    };
    let ey = |oci| GroupOptions {
        oci,
        allocation: FinanceAllocation::EffectiveYield,
        ..GroupOptions::default()
    };
    // An allocation needs the OCI option.
    assert!(Group::recognise(cash(), 120.0, curve(), ey(false)).is_err());
    assert!(Group::recognise(cash(), 120.0, curve(), ey(true)).is_ok());
    // Crediting rates go with projected crediting only, enough of them.
    let pc = |rates| allocated(FinanceAllocation::ProjectedCrediting, rates);
    assert!(Group::recognise(cash(), 120.0, curve(), pc(None)).is_err());
    assert!(Group::recognise(cash(), 120.0, curve(), pc(Some(vec![0.03; 2]))).is_err());
    assert!(Group::recognise(cash(), 120.0, curve(), pc(Some(vec![-1.0; 3]))).is_err());
    let with_rates = allocated(FinanceAllocation::EffectiveYield, Some(vec![0.03; 3]));
    assert!(Group::recognise(cash(), 120.0, curve(), with_rates).is_err());
    let mut g = Group::recognise(cash(), 120.0, curve(), ey(true)).unwrap();
    let inputs = PeriodInputs::new(
        g.as_expected(),
        ExpectedCashFlows::new(2).with_claims(vec![200.0; 2]),
        80.0,
    );
    assert!(
        g.clone()
            .roll_forward(&inputs.clone().with_crediting_rates(vec![0.0; 3]))
            .is_err()
    );
    let mut p = Group::recognise(cash(), 120.0, curve(), pc(Some(vec![0.03; 3]))).unwrap();
    assert!(
        p.roll_forward(&inputs.clone().with_crediting_rates(vec![0.03; 2]))
            .is_err()
    );
    assert!(g.roll_forward(&inputs).is_ok());
    for &(name, a) in FinanceAllocation::NAMES {
        assert_eq!(FinanceAllocation::from_name(name), Some(a));
        assert_eq!(a.name(), name);
    }
    assert_eq!(FinanceAllocation::from_name("constant"), None);
}

#[test]
fn an_effective_yield_on_a_flat_curve_is_the_locked_in_allocation() {
    // Nothing financial changes: the constant rate is the flat 5%, and
    // profit is as under the locked-in curve, period by period, though a
    // current curve and a change for future service move the present value.
    let run = |allocation| {
        let mut g = Group::recognise(
            ExpectedCashFlows::new(3)
                .with_premiums(vec![900.0, 0.0, 0.0])
                .with_claims(vec![200.0; 3]),
            120.0,
            curve(),
            allocated(allocation, None),
        )
        .unwrap();
        let rates = g.allocation_rates();
        let y1 = g
            .roll_forward(
                &PeriodInputs::new(
                    g.as_expected(),
                    ExpectedCashFlows::new(2).with_claims(vec![230.0; 2]),
                    80.0,
                )
                .with_current_curve(DiscountCurve::flat(0.03).unwrap()),
            )
            .unwrap();
        let y2 = g
            .roll_forward(&PeriodInputs::new(
                g.as_expected(),
                ExpectedCashFlows::new(1).with_claims(vec![230.0]),
                40.0,
            ))
            .unwrap();
        (rates, [y1, y2])
    };
    let (rates, ey) = run(FinanceAllocation::EffectiveYield);
    let (_, locked) = run(FinanceAllocation::LockedIn);
    for r in rates {
        assert!((r - 0.05).abs() < 1e-12, "{r}");
    }
    for (a, b) in ey.iter().zip(&locked) {
        assert_closes(a);
        assert!((a.finance_expenses_in_profit() - b.finance_expenses_in_profit()).abs() < 1e-9);
        assert!((a.closing.accumulated_oci() - b.closing.accumulated_oci()).abs() < 1e-9);
    }
}

#[test]
fn the_oci_recycles_to_nil_under_each_allocation() {
    // A sloped locked-in curve, flows in each period, a financial revision
    // and a change for future service, current curves that move.
    let slope = DiscountCurve::spot(&[1.0, 2.0, 3.0, 4.0], &[0.02, 0.03, 0.035, 0.04]).unwrap();
    let cash = ExpectedCashFlows::new(4)
        .with_premiums(vec![1_000.0, 200.0, 0.0, 0.0])
        .with_claims(vec![100.0, 300.0, 400.0, 500.0])
        .with_timing(
            CashFlowTiming::StartOfPeriod,
            CashFlowTiming::MidPeriod,
            CashFlowTiming::StartOfPeriod,
        );
    for (allocation, rates) in [
        (FinanceAllocation::LockedIn, None),
        (FinanceAllocation::EffectiveYield, None),
        (
            FinanceAllocation::ProjectedCrediting,
            Some(vec![0.03, 0.03, 0.04, 0.04]),
        ),
    ] {
        let crediting = rates.is_some();
        let mut g = Group::recognise(
            cash.clone(),
            50.0,
            slope.clone(),
            allocated(allocation, rates),
        )
        .unwrap();
        let later = |claims: &[f64], premiums: &[f64]| {
            ExpectedCashFlows::new(claims.len())
                .with_premiums(premiums.to_vec())
                .with_claims(claims.to_vec())
                .with_timing(
                    CashFlowTiming::StartOfPeriod,
                    CashFlowTiming::MidPeriod,
                    CashFlowTiming::StartOfPeriod,
                )
        };
        let mut years = Vec::new();
        let mut i1 = PeriodInputs::new(
            ActualCashFlows {
                premiums: 1_000.0,
                claims: 100.0,
                ..Default::default()
            },
            later(&[320.0, 420.0, 520.0], &[200.0, 0.0, 0.0]),
            40.0,
        )
        .with_financial_revision(later(
            &[100.0, 310.0, 410.0, 520.0],
            &[1_000.0, 200.0, 0.0, 0.0],
        ))
        .with_current_curve(DiscountCurve::flat(0.06).unwrap());
        if crediting {
            i1 = i1.with_crediting_rates(vec![0.03, 0.02, 0.05, 0.05]);
        }
        years.push(g.roll_forward(&i1).unwrap());
        years.push(
            g.roll_forward(
                &PeriodInputs::new(
                    ActualCashFlows {
                        premiums: 200.0,
                        claims: 330.0,
                        ..Default::default()
                    },
                    later(&[450.0, 520.0], &[0.0, 0.0]),
                    25.0,
                )
                .with_current_curve(DiscountCurve::flat(0.01).unwrap()),
            )
            .unwrap(),
        );
        years.push(
            g.roll_forward(
                &PeriodInputs::new(
                    ActualCashFlows {
                        claims: 450.0,
                        ..Default::default()
                    },
                    later(&[520.0], &[0.0]),
                    10.0,
                )
                .with_current_curve(DiscountCurve::flat(0.04).unwrap()),
            )
            .unwrap(),
        );
        years.push(
            g.roll_forward(&PeriodInputs::new(
                ActualCashFlows {
                    claims: 520.0,
                    ..Default::default()
                },
                later(&[], &[]),
                0.0,
            ))
            .unwrap(),
        );
        let oci: f64 = years
            .iter()
            .map(GroupPeriod::other_comprehensive_income)
            .sum();
        for y in &years {
            assert_closes(y);
        }
        assert!(oci.abs() < 1e-9, "{allocation:?}: {oci}");
        let last = years.last().unwrap().closing;
        assert!(last.present_value_allocated.abs() < 1e-9);
        assert!(g.allocation_rates().is_empty());
    }
}

#[test]
fn an_allocated_group_saved_rolls_forward_as_the_original() {
    let cash = ExpectedCashFlows::new(3)
        .with_premiums(vec![1_500.0, 0.0, 0.0])
        .with_claims(vec![0.0, 0.0, 1_890.0]);
    let options = allocated(FinanceAllocation::ProjectedCrediting, Some(vec![0.08; 3]));
    let mut g = Group::recognise(cash, 0.0, DiscountCurve::flat(0.10).unwrap(), options).unwrap();
    g.roll_forward(
        &PeriodInputs::new(
            g.as_expected(),
            ExpectedCashFlows::new(2).with_claims(vec![0.0, 1_802.0]),
            0.0,
        )
        .with_crediting_rates(vec![0.08, 0.08, 0.03]),
    )
    .unwrap();
    let mut h = Group::from_json(&g.to_json()).unwrap();
    assert_eq!(h, g);
    let next = PeriodInputs::new(
        ActualCashFlows::default(),
        ExpectedCashFlows::new(1).with_claims(vec![1_802.0]),
        0.0,
    );
    assert_eq!(
        h.roll_forward(&next).unwrap(),
        g.roll_forward(&next).unwrap()
    );
    assert_eq!(h.allocation_rates(), g.allocation_rates());
}
