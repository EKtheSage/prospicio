//! Regressions for three Reserving fixes of v0.5.0: coarsening a triangle
//! with `grain` keeps a missing diagonal missing; IFRS 17 contracts added to
//! a group leave its accumulated OCI where it was, so the OCI of its periods
//! adds up to nil over its life (B130(b)); and `Group::recognise` and
//! `ReinsuranceHeld::recognise` refuse coverage units of the wrong length;
//! `Separation` and `ApcGlm` refuse a triangle whose ages skip a period.
//! A public triangle always has contiguous ages, so the checks of every
//! age and origin step are pinned by the crate's own tests on a segment with
//! ages `[12, 24, 48]` (`separation.rs` and `apc.rs`); here the same data
//! through the public API, where the skipped age is a column of its own.

use prospicio_reserving::ifrs17::reinsurance::{CededCashFlows, ReinsuranceHeld, ReinsuranceOptions};
use prospicio_reserving::ifrs17::{Balances, ComponentLine, ExpectedCashFlows, Group, GroupOptions, GroupPeriod, PeriodInputs};
use prospicio_reserving::{
    ApcGlm, ChainLadder, DevelopmentColumn, DiscountCurve, Error, FutureInflation, Grain, Lag, Long,
    Month, Separation, SeparationKind, Triangle,
};

/// A sub-origin: its segment, its start and its (age, cumulative value) cells.
type Row<'a> = (&'a str, Month, &'a [(Lag, f64)]);
/// A sub-origin with its cells owned.
type OwnedRow = (&'static str, Month, Vec<(Lag, f64)>);

fn close(name: &str, a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9, "{name}: {a} against {b}");
}

/// A quarterly triangle from `(segment, origin quarter start, cells)`, each
/// cell an age in months and a cumulative value.
fn quarterly(rows: &[Row]) -> Triangle {
    let (mut index, mut origin, mut ages, mut values) = (vec![], vec![], vec![], vec![]);
    for &(label, start, cells) in rows {
        for &(age, value) in cells {
            index.push(label);
            origin.push(start);
            ages.push(age);
            values.push(value);
        }
    }
    Triangle::from_long(&Long {
        keys: &[("segment", &index)],
        origin: &origin,
        development: DevelopmentColumn::Age(&ages),
        values: &[("paid", &values)],
        origin_grain: Grain::Quarter,
        development_grain: Grain::Quarter,
        cumulative: true,
    })
    .unwrap()
}

/// `value` at every quarterly age from `from` to `to` months.
fn flat(from: Lag, to: Lag, value: f64) -> Vec<(Lag, f64)> {
    (from..=to).step_by(3).map(|age| (age, value)).collect()
}

/// The annual triangle of `reserving_same_grain.rs`: 2020 at 100, 150 and
/// 180, 2021 at 200 with its 24-month cell missing, 2022 at 100.
fn annual(label: &str) -> Triangle {
    let origin = [2020, 2020, 2020, 2021, 2022].map(Month::january);
    let index = [label; 5];
    Triangle::from_long(&Long {
        keys: &[("segment", &index)],
        origin: &origin,
        development: DevelopmentColumn::Age(&[12, 24, 36, 12, 12]),
        values: &[("paid", &[100.0, 150.0, 180.0, 200.0, 100.0])],
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative: true,
    })
    .unwrap()
}

/// The same data by quarter, all of each year's paid in its first quarter:
/// 2021Q1 is observed through 2021Q4 and has no cell in 2022.
fn missing_trailing_diagonal() -> Vec<OwnedRow> {
    let q1 = Month::january;
    let mut y2020 = flat(3, 12, 100.0);
    y2020.extend(flat(15, 24, 150.0));
    y2020.extend(flat(27, 36, 180.0));
    vec![
        ("A", q1(2020), y2020),
        ("A", q1(2021), flat(3, 12, 200.0)),
        ("A", q1(2022), flat(3, 12, 100.0)),
    ]
}

fn rows(data: &[OwnedRow]) -> Vec<Row<'_>> {
    data.iter().map(|(l, m, c)| (*l, *m, c.as_slice())).collect()
}

#[test]
fn coarsening_keeps_a_missing_trailing_diagonal_missing() {
    let data = missing_trailing_diagonal();
    let q = quarterly(&rows(&data));
    assert_eq!(q.valuation(), Month::new(2022, 12).unwrap());
    let y = q.grain(Grain::Year, Grain::Year).unwrap();
    assert_eq!(y.development(), [12, 24, 36]);
    // 2021 has no source cell in 2022: its 24-month cell is not observed.
    assert_eq!(y.get(0, 0, 1, 1), None);
    assert_eq!(y, annual("A"));
    let reserve = ChainLadder::default().fit(&y, "paid").unwrap().total_reserve();
    close("reserve", reserve, 240.0);
    // The same from the incremental triangle.
    let from_incremental = q.to_incremental().grain(Grain::Year, Grain::Year).unwrap();
    assert_eq!(from_incremental, annual("A").to_incremental());

    // Annual origins by quarter: 2021 stops at 12 months.
    let yq = q.grain(Grain::Year, Grain::Quarter).unwrap();
    let ages = yq.development().to_vec();
    for (d, &age) in ages.iter().enumerate() {
        let cell = yq.get(0, 0, 1, d);
        if age <= 12 {
            assert_eq!(cell, Some(200.0), "2021 at {age}");
        } else {
            assert_eq!(cell, None, "2021 at {age}");
        }
    }
}

#[test]
fn coarsening_keeps_an_unobserved_interior_period_missing() {
    // 2020Q1 has no cell in calendar 2021; 2021Q1 values the year.
    let q1 = Month::january;
    let mut y2020 = flat(3, 12, 100.0);
    y2020.extend(flat(27, 36, 180.0));
    let data = vec![
        ("A", q1(2020), y2020),
        ("A", q1(2021), flat(3, 24, 200.0)),
    ];
    let y = quarterly(&rows(&data)).grain(Grain::Year, Grain::Year).unwrap();
    assert_eq!(y.development(), [12, 24, 36]);
    assert_eq!(y.get(0, 0, 0, 0), Some(100.0));
    assert_eq!(y.get(0, 0, 0, 1), None);
    assert_eq!(y.get(0, 0, 0, 2), Some(180.0));
    assert_eq!(y.get(0, 0, 1, 0), Some(200.0));
    assert_eq!(y.get(0, 0, 1, 1), Some(200.0));
}

#[test]
fn coarsening_judges_each_segment_and_complete_periods_on_their_own() {
    // Segment B is the triangle with a missing diagonal; segment A has
    // every sub-origin valued in every quarter.
    let q = |y, m| Month::new(y, m).unwrap();
    let mut data: Vec<OwnedRow> = Vec::new();
    for (k, start) in [q(2020, 1), q(2020, 4), q(2020, 7), q(2020, 10)].into_iter().enumerate() {
        let last = 36 - 3 * k as Lag;
        data.push(("A", start, (3..=last).step_by(3).map(|a| (a, a as f64)).collect()));
    }
    for (k, start) in [q(2021, 1), q(2021, 4), q(2021, 7), q(2021, 10)].into_iter().enumerate() {
        let last = 24 - 3 * k as Lag;
        data.push(("A", start, (3..=last).step_by(3).map(|a| (a, a as f64)).collect()));
    }
    data.push(("A", q(2022, 1), flat(3, 12, 5.0)));
    data.extend(missing_trailing_diagonal().into_iter().map(|(_, m, c)| ("B", m, c)));
    let y = quarterly(&rows(&data)).grain(Grain::Year, Grain::Year).unwrap();
    let get = |i, o, d| y.get(i, 0, o, d);
    // A: each year's quarters, cumulative in months elapsed.
    assert_eq!(get(0, 0, 0), Some((12 + 9 + 6 + 3) as f64));
    assert_eq!(get(0, 0, 1), Some((24 + 21 + 18 + 15) as f64));
    assert_eq!(get(0, 0, 2), Some((36 + 33 + 30 + 27) as f64));
    assert_eq!(get(0, 1, 0), Some((12 + 9 + 6 + 3) as f64));
    assert_eq!(get(0, 1, 1), Some((24 + 21 + 18 + 15) as f64));
    assert_eq!(get(0, 2, 0), Some(5.0));
    // B: its 2021 at 24 months stays missing.
    assert_eq!(get(1, 0, 2), Some(180.0));
    assert_eq!(get(1, 1, 0), Some(200.0));
    assert_eq!(get(1, 1, 1), None);
    assert_eq!(get(1, 2, 0), Some(100.0));
}

/// Quarterly origins of 2021 valued at December 2021 beside a 2020Q1 that
/// is complete: 2021Q2 is observed in June and September, and its December
/// cell is `december` (missing when `None`).
fn one_sub_origin_missing(december: Option<f64>) -> Triangle {
    let q = |m| Month::new(2021, m).unwrap();
    let mut q2 = vec![(3, 10.0), (6, 20.0)];
    q2.extend(december.map(|v| (9, v)));
    quarterly(&[
        ("A", Month::new(2020, 1).unwrap(), &flat(3, 24, 5.0)),
        ("A", q(1), &[(3, 10.0), (6, 20.0), (9, 30.0), (12, 40.0)]),
        ("A", q(4), &q2),
        ("A", q(7), &[(3, 10.0), (6, 20.0)]),
        ("A", q(10), &[(3, 10.0)]),
    ])
}

#[test]
fn coarsening_needs_every_started_sub_origin_at_the_valuation() {
    let q = one_sub_origin_missing(None);
    assert_eq!(q.valuation(), Month::new(2021, 12).unwrap());
    // 2021 by quarter: the quarters not started yet add nothing, and
    // December is unknown because 2021Q2 is not observed then, though
    // 2021Q1, 2021Q3 and 2021Q4 are.
    let yq = q.grain(Grain::Year, Grain::Quarter).unwrap();
    assert_eq!(yq.development()[..4], [3, 6, 9, 12]);
    let row: Vec<_> = (0..4).map(|d| yq.get(0, 0, 1, d)).collect();
    assert_eq!(row, [Some(10.0), Some(30.0), Some(60.0), None]);
    let yy = q.grain(Grain::Year, Grain::Year).unwrap();
    assert_eq!(yy.development(), [12, 24]);
    assert_eq!(yy.get(0, 0, 0, 0), Some(5.0));
    assert_eq!(yy.get(0, 0, 0, 1), Some(5.0));
    assert_eq!(yy.get(0, 0, 1, 0), None);
    // The increments of the same triangle coarsen alike.
    assert_eq!(
        q.to_incremental().grain(Grain::Year, Grain::Quarter).unwrap(),
        yq.to_incremental()
    );

    // With 2021Q2's December cell the year is the sum of its quarters.
    let full = one_sub_origin_missing(Some(25.0));
    let yq = full.grain(Grain::Year, Grain::Quarter).unwrap();
    let row: Vec<_> = (0..4).map(|d| yq.get(0, 0, 1, d)).collect();
    assert_eq!(row, [Some(10.0), Some(30.0), Some(60.0), Some(95.0)]);
    let yy = full.grain(Grain::Year, Grain::Year).unwrap();
    assert_eq!(yy.get(0, 0, 1, 0), Some(95.0));
}

#[test]
fn coarsening_the_development_alone_keeps_a_missing_cell_missing() {
    // Annual origins by quarter of development: 2021 is observed to
    // September and not in December.
    let origin = [[Month::january(2020); 8].as_slice(), &[Month::january(2021); 3]].concat();
    let ages: Vec<Lag> = (1..=8).chain(1..=3).map(|k| 3 * k).collect();
    let values: Vec<f64> = (1..=8).chain(1..=3).map(f64::from).collect();
    let t = Triangle::from_long(&Long {
        keys: &[],
        origin: &origin,
        development: DevelopmentColumn::Age(&ages),
        values: &[("paid", &values)],
        origin_grain: Grain::Year,
        development_grain: Grain::Quarter,
        cumulative: true,
    })
    .unwrap();
    assert_eq!(t.valuation(), Month::new(2021, 12).unwrap());
    let y = t.grain(Grain::Year, Grain::Year).unwrap();
    assert_eq!(y.development(), [12, 24]);
    assert_eq!(y.get(0, 0, 0, 0), Some(4.0));
    assert_eq!(y.get(0, 0, 0, 1), Some(8.0));
    assert_eq!(y.get(0, 0, 1, 0), None);
}

const QUARTER: f64 = 0.25;

fn options(units: usize) -> GroupOptions {
    GroupOptions {
        period_years: QUARTER,
        coverage_units: Some(vec![1.0; units]),
        oci: true,
        ..GroupOptions::default()
    }
}

fn cover() -> ExpectedCashFlows {
    ExpectedCashFlows::new(4)
        .with_premiums(vec![400.0, 0.0, 0.0, 0.0])
        .with_claims(vec![80.0; 4])
}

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

/// Runs the group off as expected, at `current` when given, and returns the
/// sum of its periods' OCI.
fn run_off(group: &mut Group, current: Option<&DiscountCurve>) -> f64 {
    let mut oci = 0.0;
    while !group.expected().premiums.is_empty() {
        let n = group.expected().periods() as f64;
        let ra = group.balances().risk_adjustment * (n - 1.0) / n;
        let mut inputs = PeriodInputs::new(group.as_expected(), tail(group.expected()), ra);
        if let Some(curve) = current {
            inputs = inputs.with_current_curve(curve.clone());
        }
        oci += group.roll_forward(&inputs).unwrap().other_comprehensive_income();
    }
    oci
}

#[test]
fn added_contracts_leave_the_accumulated_oci_where_it_was() {
    let four = DiscountCurve::flat(0.04).unwrap();
    let six = DiscountCurve::flat(0.06).unwrap();
    for current in [None, Some(DiscountCurve::flat(0.05).unwrap())] {
        // At recognition, before any time passes.
        let mut group = Group::recognise(cover(), 20.0, four.clone(), options(4)).unwrap();
        close("oci at recognition", group.balances().accumulated_oci(), 0.0);
        group.add_contracts(cover(), 20.0, &six, vec![1.0; 4]).unwrap();
        close("oci after the addition", group.balances().accumulated_oci(), 0.0);
        let oci = run_off(&mut group, current.as_ref());
        let end = group.balances();
        close("closing liability", end.liability(), 0.0);
        close("closing accumulated oci", end.accumulated_oci(), 0.0);
        close("oci over the life", oci, 0.0);

        // A quarter on, with an accumulated OCI under a current curve.
        let mut group = Group::recognise(cover(), 20.0, four.clone(), options(4)).unwrap();
        let n = group.expected().periods() as f64;
        let ra = group.balances().risk_adjustment * (n - 1.0) / n;
        let mut inputs = PeriodInputs::new(group.as_expected(), tail(group.expected()), ra);
        if let Some(curve) = &current {
            inputs = inputs.with_current_curve(curve.clone());
        }
        let mut oci = group.roll_forward(&inputs).unwrap().other_comprehensive_income();
        let before = group.balances().accumulated_oci();
        close("oci of the first quarter", oci, before);
        group.add_contracts(cover(), 20.0, &six, vec![1.0; 4]).unwrap();
        close("oci after a later addition", group.balances().accumulated_oci(), before);
        oci += run_off(&mut group, current.as_ref());
        let end = group.balances();
        close("closing liability, later", end.liability(), 0.0);
        close("closing accumulated oci, later", end.accumulated_oci(), 0.0);
        close("oci over the life, later", oci, 0.0);
    }
}

/// A cover of `n` quarters, the premium at once and claims of 80 a quarter.
fn long_cover(n: usize) -> ExpectedCashFlows {
    let mut premiums = vec![0.0; n];
    premiums[0] = 100.0 * n as f64;
    ExpectedCashFlows::new(n)
        .with_premiums(premiums)
        .with_claims(vec![80.0; n])
}

/// One period as expected, at `current` when given, with the identities
/// that tie it to the balances before it checked: the liability moves by
/// the cash flows and the finance expenses less the service result, and
/// the accumulated OCI by the period's OCI. Returns the period and the
/// finance expense on the present value in profit or loss (the CSM's
/// accretion left out).
fn checked_period(group: &mut Group, before: Balances, current: Option<&DiscountCurve>) -> (GroupPeriod, f64) {
    let n = group.expected().periods() as f64;
    let ra = group.balances().risk_adjustment * (n - 1.0) / n;
    let mut inputs = PeriodInputs::new(group.as_expected(), tail(group.expected()), ra);
    if let Some(curve) = current {
        inputs = inputs.with_current_curve(curve.clone());
    }
    let p = group.roll_forward(&inputs).unwrap();
    let row = |line| p.component(line).unwrap().present_value;
    let cash = row(ComponentLine::PremiumsReceived)
        + row(ComponentLine::ClaimsAndExpensesPaid)
        + row(ComponentLine::AcquisitionPaid);
    close(
        "liability roll-forward",
        p.closing.liability() - before.liability(),
        cash + p.finance_expenses - p.insurance_service_result(),
    );
    close(
        "accumulated oci roll-forward",
        p.closing.accumulated_oci() - before.accumulated_oci(),
        p.other_comprehensive_income(),
    );
    let accretion = p.component(ComponentLine::FinanceExpenses).unwrap().csm;
    let pv_in_profit = p.finance_expenses_in_profit() - accretion;
    (p, pv_in_profit)
}

#[test]
fn added_contracts_accrete_in_profit_or_loss_as_the_two_groups_would() {
    let two = DiscountCurve::flat(0.02).unwrap();
    let eight = DiscountCurve::flat(0.08).unwrap();
    for current in [None, Some(DiscountCurve::flat(0.05).unwrap())] {
        let current = current.as_ref();
        // The pooled group, and the two groups it pools, standing alone.
        let mut pooled = Group::recognise(long_cover(4), 20.0, two.clone(), options(4)).unwrap();
        let mut first = pooled.clone();
        let opening = pooled.balances();
        let (p, a) = checked_period(&mut pooled, opening, current);
        let mut oci = p.other_comprehensive_income();
        let (_, b) = checked_period(&mut first, opening, current);
        close("first quarter", a, b);

        // Twelve quarters of claims at 8% join a quarter on.
        let before = pooled.balances();
        pooled.add_contracts(long_cover(12), 20.0, &eight, vec![1.0; 12]).unwrap();
        let added = pooled.balances();
        close("oci at the addition", added.accumulated_oci(), before.accumulated_oci());
        let gap = added.present_value_allocated - added.present_value_locked_in;
        assert!(gap.abs() > 5.0, "the two measurements differ by {gap}");
        let second_options = GroupOptions {
            coverage_units: Some(vec![1.0; 12]),
            ..options(12)
        };
        let mut second = Group::recognise(long_cover(12), 20.0, eight.clone(), second_options).unwrap();

        let (mut pooled_total, mut alone_total) = (a, b);
        let mut last = before;
        while !pooled.expected().premiums.is_empty() {
            let (p, pooled_pv) = checked_period(&mut pooled, last, current);
            last = p.closing;
            oci += p.other_comprehensive_income();
            let mut alone_pv = 0.0;
            for g in [&mut first, &mut second] {
                if !g.expected().premiums.is_empty() {
                    let opening = g.balances();
                    alone_pv += checked_period(g, opening, current).1;
                }
            }
            // Each period's finance expense in profit or loss is near the
            // two groups' own (within a fifth of the gap here); before the
            // fix the period after the addition took the whole gap.
            assert!(
                (pooled_pv - alone_pv).abs() < 0.25 * gap.abs(),
                "period {}: {pooled_pv} against {alone_pv}, gap {gap}",
                p.period
            );
            assert!(pooled_pv > 0.0, "period {}: {pooled_pv}", p.period);
            pooled_total += pooled_pv;
            alone_total += alone_pv;
        }
        // Over the group's life they agree exactly, and the OCI is nil.
        close("finance in profit over the life", pooled_total, alone_total);
        let end = pooled.balances();
        close("closing liability", end.liability(), 0.0);
        close("closing accumulated oci", end.accumulated_oci(), 0.0);
        close("oci over the life", oci, 0.0);
    }
}

#[test]
fn two_additions_in_the_year_keep_every_identity() {
    let curves = [0.03, 0.07, 0.01].map(|r| DiscountCurve::flat(r).unwrap());
    for current in [None, Some(DiscountCurve::flat(0.05).unwrap())] {
        let current = current.as_ref();
        let mut group = Group::recognise(long_cover(4), 20.0, curves[0].clone(), options(4)).unwrap();
        let mut last = group.balances();
        let mut oci = 0.0;
        for (k, curve) in curves.iter().enumerate().skip(1) {
            let (p, _) = checked_period(&mut group, last, current);
            last = p.closing;
            oci += p.other_comprehensive_income();
            group.add_contracts(long_cover(4 + 2 * k), 20.0, curve, vec![1.0; 4 + 2 * k]).unwrap();
            close("oci at the addition", group.balances().accumulated_oci(), last.accumulated_oci());
        }
        let back = Group::from_json(&group.to_json()).unwrap();
        assert_eq!(back, group);
        while !group.expected().premiums.is_empty() {
            let (p, _) = checked_period(&mut group, last, current);
            last = p.closing;
            oci += p.other_comprehensive_income();
        }
        close("closing liability", last.liability(), 0.0);
        close("closing accumulated oci", last.accumulated_oci(), 0.0);
        close("oci over the life", oci, 0.0);
    }
}

#[test]
fn recognition_refuses_coverage_units_of_the_wrong_length() {
    let curve = DiscountCurve::flat(0.04).unwrap();
    for units in [3, 5] {
        let err = Group::recognise(cover(), 20.0, curve.clone(), options(units)).unwrap_err();
        assert!(
            matches!(err, Error::LengthMismatch { expected: 4, found, .. } if found == units),
            "{err:?}"
        );
    }
    assert!(Group::recognise(cover(), 20.0, curve.clone(), options(4)).is_ok());

    let ceded = || CededCashFlows::new(vec![300.0, 0.0, 0.0], vec![100.0; 3]);
    for units in [2, 4] {
        let options = ReinsuranceOptions {
            coverage_units: Some(vec![1.0; units]),
            ..ReinsuranceOptions::default()
        };
        let err = ReinsuranceHeld::recognise(ceded(), 20.0, curve.clone(), options, &[]).unwrap_err();
        assert!(
            matches!(err, Error::LengthMismatch { expected: 3, found, .. } if found == units),
            "{err:?}"
        );
    }
    let options = ReinsuranceOptions {
        coverage_units: Some(vec![1.0; 3]),
        ..ReinsuranceOptions::default()
    };
    assert!(ReinsuranceHeld::recognise(ceded(), 20.0, curve, options, &[]).is_ok());
}

#[test]
fn separation_and_apc_refuse_ages_that_skip_a_period() {
    // Three annual origins whose oldest skips age 36: 2020 at 48 months is
    // calendar 2023, not 2022.
    let origin = [2020, 2020, 2020, 2021, 2021, 2022].map(Month::january);
    let triangle = Triangle::from_long(&Long {
        keys: &[],
        origin: &origin,
        development: DevelopmentColumn::Age(&[12, 24, 48, 12, 24, 12]),
        values: &[("paid", &[100.0, 150.0, 160.0, 110.0, 160.0, 120.0])],
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative: true,
    })
    .unwrap();
    assert_eq!(triangle.development(), [12, 24, 36, 48]);
    let separation = Separation {
        kind: SeparationKind::Arithmetic,
        normaliser: None,
        future: FutureInflation::Rate(0.0),
    };
    assert!(separation.fit(&triangle, "paid").is_err());
    assert!(ApcGlm::default().fit(&triangle, "paid").is_err());
}
