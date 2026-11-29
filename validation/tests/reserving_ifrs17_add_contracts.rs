//! IFRS 17 contracts added to a group within its cohort's year
//! (`Group::add_contracts`, paragraph 28, B72(b) and B73; decision 6 of
//! `docs/design/reserving-ifrs17-measurement.md`), worked by hand: a group
//! that takes contracts at its own curve is the group recognised with them
//! at once; the period after an addition reconciles, its new-contracts row
//! is the contracts' own measurement, and the locked-in curve lies between
//! the two; an onerous addition is a loss of the next period; the state
//! round-trips through JSON.

use prospicio_reserving::DiscountCurve;
use prospicio_reserving::ifrs17::{
    ComponentLine, ComponentRow, ExpectedCashFlows, FinanceAllocation, Group, GroupOptions, GroupPeriod,
    PeriodInputs,
};

const QUARTER: f64 = 0.25;

fn options(units: usize) -> GroupOptions {
    GroupOptions {
        period_years: QUARTER,
        coverage_units: Some(vec![1.0; units]),
        ..GroupOptions::default()
    }
}

/// A year's cover sold by quarter: the premium at once, claims of 80 a
/// quarter, the cash flows scaled by `scale`.
fn cover(premium: f64, scale: f64) -> ExpectedCashFlows {
    ExpectedCashFlows::new(4)
        .with_premiums(vec![premium * scale, 0.0, 0.0, 0.0])
        .with_claims(vec![80.0 * scale; 4])
}

/// The view one period on.
fn tail(v: &ExpectedCashFlows) -> ExpectedCashFlows {
    let t = |s: &[f64]| s[1..].to_vec();
    ExpectedCashFlows {
        premiums: t(&v.premiums),
        claims: t(&v.claims),
        expenses: t(&v.expenses),
        acquisition: t(&v.acquisition),
        investment_component: t(&v.investment_component),
        ..v.clone()
    }
}

/// A period as expected, the RA released by the remaining units.
fn as_expected(group: &mut Group, units: &mut Vec<f64>) -> GroupPeriod {
    let total: f64 = units.iter().sum();
    let later: f64 = units[1..].iter().sum();
    let ra = group.balances().risk_adjustment * later / total;
    let inputs = PeriodInputs::new(group.as_expected(), tail(group.expected()), ra);
    units.remove(0);
    group.roll_forward(&inputs).unwrap()
}

fn close(name: &str, a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9, "{name}: {a} against {b}");
}

#[test]
fn contracts_added_at_recognition_at_the_same_curve_are_one_group() {
    let curve = DiscountCurve::flat(0.04).unwrap();
    let mut added = Group::recognise(cover(400.0, 1.0), 20.0, curve.clone(), options(4)).unwrap();
    added
        .add_contracts(cover(400.0, 0.5), 10.0, &curve, vec![0.5; 4])
        .unwrap();
    let mut once = Group::recognise(cover(400.0, 1.5), 30.0, curve, options(4)).unwrap();
    let (a, b) = (added.balances(), once.balances());
    close("csm", a.csm, b.csm);
    close("pv", a.present_value, b.present_value);
    close("locked-in pv", a.present_value_locked_in, b.present_value_locked_in);
    let (mut ua, mut ub) = (vec![1.5; 4], vec![1.0; 4]);
    for _ in 0..4 {
        let pa = as_expected(&mut added, &mut ua);
        let pb = as_expected(&mut once, &mut ub);
        close("closing csm", pa.closing.csm, pb.closing.csm);
        close("closing liability", pa.closing.liability(), pb.closing.liability());
        close("revenue", pa.insurance_revenue(), pb.insurance_revenue());
        close("finance", pa.finance_expenses, pb.finance_expenses);
    }
}

#[test]
fn a_later_addition_reconciles_and_averages_the_locked_in_curve() {
    let four = DiscountCurve::flat(0.04).unwrap();
    let six = DiscountCurve::flat(0.06).unwrap();
    let mut group = Group::recognise(cover(400.0, 1.0), 20.0, four.clone(), options(4)).unwrap();
    let mut units = vec![1.0; 4];
    as_expected(&mut group, &mut units);
    let before = group.balances();

    // Contracts sold at the end of the first quarter, for a year, at 6%.
    let new = cover(400.0, 1.0);
    let v = |t: f64| six.factor(t);
    let pv: f64 = -400.0 + (0..4).map(|k| 80.0 * v((k + 1) as f64 * QUARTER)).sum::<f64>();
    group.add_contracts(new, 20.0, &six, vec![1.0; 4]).unwrap();
    for (u, n) in units.iter_mut().zip([1.0; 3]) {
        *u += n;
    }
    units.push(1.0);
    close("csm added", group.balances().csm - before.csm, -(pv + 20.0));

    // Each step of the locked-in curve after the addition lies strictly
    // between the two curves', before it the group's own.
    let curve = group.locked_in_curve();
    close("first quarter", curve.factor(QUARTER), four.factor(QUARTER));
    for k in 1..5 {
        let (a, b) = (k as f64 * QUARTER, (k + 1) as f64 * QUARTER);
        let step = curve.factor(b) / curve.factor(a);
        let low = six.factor(b - QUARTER) / six.factor(a - QUARTER);
        let high = four.factor(b) / four.factor(a);
        assert!(low < step && step < high, "step {k}: {low} < {step} < {high}");
    }

    let period = as_expected(&mut group, &mut units);
    let row = period.component(ComponentLine::NewContracts).unwrap();
    close("new pv", row.present_value, pv);
    close("new ra", row.risk_adjustment, 20.0);
    close("new csm", row.csm, -(pv + 20.0));
    let opening = period.component(ComponentLine::Opening).unwrap();
    close("opening csm", opening.csm, before.csm);
    close("opening pv", opening.present_value, before.present_value);
    // The rows add up to the closing balances, column by column.
    let rows = &period.by_component;
    let (last, movements) = rows.split_last().unwrap();
    assert_eq!(last.line, ComponentLine::Closing);
    let sum = |f: fn(&ComponentRow) -> f64| movements.iter().map(f).sum::<f64>();
    close("pv rows", sum(|r| r.present_value), last.present_value);
    close("ra rows", sum(|r| r.risk_adjustment), last.risk_adjustment);
    close("csm rows", sum(|r| r.csm), last.csm);
    assert_eq!(period.onerous_losses, 0.0);

    // The group runs off to nil.
    while !units.is_empty() {
        as_expected(&mut group, &mut units);
    }
    let end = group.balances();
    assert!(end.csm.abs() < 1e-9 && end.liability().abs() < 1e-9, "{end:?}");
}

#[test]
fn an_onerous_addition_is_a_loss_of_the_next_period() {
    let curve = DiscountCurve::flat(0.04).unwrap();
    let mut group = Group::recognise(cover(400.0, 1.0), 20.0, curve.clone(), options(4)).unwrap();
    let mut units = vec![1.0; 4];
    as_expected(&mut group, &mut units);
    let csm = group.balances().csm;
    group
        .add_contracts(cover(250.0, 1.0), 20.0, &curve, vec![1.0; 4])
        .unwrap();
    let loss = group.balances().loss_component;
    assert!(loss > 0.0);
    close("csm unchanged", group.balances().csm, csm);
    units = vec![2.0, 2.0, 2.0, 1.0];
    let period = as_expected(&mut group, &mut units);
    close("onerous losses", period.onerous_losses, loss);
}

#[test]
fn the_state_after_an_addition_round_trips() {
    let curve = DiscountCurve::flat(0.04).unwrap();
    let mut group = Group::recognise(cover(400.0, 1.0), 20.0, curve, options(4)).unwrap();
    let mut units = vec![1.0; 4];
    as_expected(&mut group, &mut units);
    group
        .add_contracts(cover(400.0, 1.0), 20.0, &DiscountCurve::flat(0.06).unwrap(), vec![1.0; 4])
        .unwrap();
    let back = Group::from_json(&group.to_json()).unwrap();
    assert_eq!(back, group);
}

#[test]
fn additions_outside_the_cohorts_year_or_the_rules_fail() {
    let curve = DiscountCurve::flat(0.04).unwrap();
    let mut group = Group::recognise(cover(400.0, 1.0), 20.0, curve.clone(), options(4)).unwrap();
    assert!(group.add_contracts(cover(400.0, 1.0), 20.0, &curve, vec![1.0; 3]).is_err());
    assert!(group.add_contracts(cover(400.0, 1.0), -1.0, &curve, vec![1.0; 4]).is_err());
    let mut units = vec![1.0; 4];
    for _ in 0..4 {
        as_expected(&mut group, &mut units);
    }
    // A year after recognition the cohort is closed (paragraph 22).
    assert!(group.add_contracts(cover(400.0, 1.0), 20.0, &curve, vec![1.0; 4]).is_err());

    let yield_options = GroupOptions {
        oci: true,
        allocation: FinanceAllocation::EffectiveYield,
        ..options(4)
    };
    let mut group = Group::recognise(cover(400.0, 1.0), 20.0, curve.clone(), yield_options).unwrap();
    assert!(group.add_contracts(cover(400.0, 1.0), 20.0, &curve, vec![1.0; 4]).is_err());
}
