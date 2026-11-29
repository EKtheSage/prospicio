//! IFRS 17 Illustrative Example 15 (IE152 to IE172): insurance finance
//! income or expense under the OCI option for contracts whose cash flows
//! vary with financial risk, against the IASB's figures. The text was read
//! from the Illustrative Examples the user supplied, `www.ifrs.org` being
//! refused to cloud sessions.
//!
//! A single premium of 1,500, 1,890 expected at the end of year 3 (1,420 at
//! 10%); at the end of year 1 the rate falls to 5% and the payment is
//! revised to 1,802, a change in financial assumptions. The total insurance
//! finance expense is the change in the present value at current rates
//! (IE163 and IE171, row A): 215, 81 and 86, the same in 15A and 15B.
//!
//! What profit or loss takes differs: Example 15A allocates at an effective
//! yield revised to 7.42% after the change (B132(a)(i),
//! `FinanceAllocation::EffectiveYield`: 142, 116 and 124), Example 15B at
//! projected crediting rates times a constant (B132(a)(ii),
//! `FinanceAllocation::ProjectedCrediting`: 142, 156 and 84). The locked-in
//! allocation of B131, for cash flows that financial risk does not affect,
//! gives 69, 149 and 164 on the same cash flows. In each the OCI over the
//! coverage totals nil (B130(b)).
//!
//! Example 15B sets its constant `K` from the initial carrying amount over
//! the whole duration (IE169: 1.0184); the engine sets it as 15A sets its
//! rate, from the carrying amount at the period end over the periods left
//! (1.01837 at the end of year 1), which agrees with every printed figure to
//! the unit (`reserving-ifrs17-measurement.md`, PR 2).

use prospicio_reserving::DiscountCurve;
use prospicio_reserving::ifrs17::{
    ActualCashFlows, CashFlowTiming, ComponentLine, ExpectedCashFlows, FinanceAllocation, Group,
    GroupOptions, GroupPeriod, PeriodInputs,
};

/// The example's figures are rounded at each step: one unit either way.
fn unit(name: &str, ours: f64, printed: f64) {
    assert!(
        (ours - printed).abs() <= 1.0,
        "{name}: {ours:.2} against the printed {printed}"
    );
}

fn flat(rate: f64) -> DiscountCurve {
    DiscountCurve::flat(rate).unwrap()
}

/// Premiums at the start of each period, the payment at its end.
fn view(premiums: &[f64], claims: &[f64]) -> ExpectedCashFlows {
    ExpectedCashFlows::new(claims.len())
        .with_premiums(premiums.to_vec())
        .with_claims(claims.to_vec())
        .with_timing(
            CashFlowTiming::StartOfPeriod,
            CashFlowTiming::EndOfPeriod,
            CashFlowTiming::StartOfPeriod,
        )
}

fn paid(premiums: f64, claims: f64) -> ActualCashFlows {
    ActualCashFlows {
        premiums,
        claims,
        ..ActualCashFlows::default()
    }
}

fn pv_finance(p: &GroupPeriod) -> f64 {
    p.component(ComponentLine::FinanceExpenses).unwrap().present_value
}

/// The finance expense in profit or loss from the fulfilment cash flows:
/// the CSM's accretion, which the example leaves out (IE157), taken off.
fn in_profit(p: &GroupPeriod) -> f64 {
    p.finance_expenses_in_profit() - p.component(ComponentLine::FinanceExpenses).unwrap().csm
}

/// The three years of the example under an allocation; `crediting` gives
/// 15B's rates, credited in year 1 and expected after it (IE168(b)).
fn run(allocation: FinanceAllocation, crediting: Option<[f64; 3]>) -> (Group, [GroupPeriod; 3]) {
    let options = GroupOptions {
        oci: true,
        allocation,
        crediting_rates: crediting.map(|_| vec![0.08; 3]),
        ..GroupOptions::default()
    };
    let mut group =
        Group::recognise(view(&[1_500.0, 0.0, 0.0], &[0.0, 0.0, 1_890.0]), 0.0, flat(0.10), options)
            .unwrap();
    // IE155(c): the payment's present value is 1,420.
    unit("PV of the payment", group.balances().present_value + 1_500.0, 1_420.0);
    // IE160 and IE169: 10% at recognition, as 8% times K = 1.1 / 1.08.
    for r in group.allocation_rates() {
        assert!((r - 0.10).abs() < 1e-9, "the rate at recognition: {r}");
    }

    // Year 1: the premium received; the rate falls to 5% and the payment is
    // revised to 1,802 (IE161, IE168), a change in financial assumptions.
    let mut inputs = PeriodInputs::new(paid(1_500.0, 0.0), view(&[0.0, 0.0], &[0.0, 1_802.0]), 0.0)
        .with_financial_revision(view(&[1_500.0, 0.0, 0.0], &[0.0, 0.0, 1_802.0]))
        .with_current_curve(flat(0.05));
    if let Some(rates) = crediting {
        inputs = inputs.with_crediting_rates(rates.to_vec());
    }
    let year_1 = group.roll_forward(&inputs).unwrap();
    let year_2 = group
        .roll_forward(
            &PeriodInputs::new(paid(0.0, 0.0), view(&[0.0], &[1_802.0]), 0.0)
                .with_current_curve(flat(0.05)),
        )
        .unwrap();
    let year_3 = group
        .roll_forward(&PeriodInputs::new(paid(0.0, 1_802.0), view(&[], &[]), 0.0))
        .unwrap();
    // IE163 and IE171, row A: the present value at current rates.
    unit("PV at the end of year 1", year_1.closing.present_value, 1_635.0);
    unit("PV at the end of year 2", year_2.closing.present_value, 1_716.0);
    unit("PV at the end of year 3", year_3.closing.present_value, 0.0);
    // IE164 and IE172: the total comprehensive income from the fulfilment
    // cash flows.
    unit("total in year 1", pv_finance(&year_1), 215.0);
    unit("total in year 2", pv_finance(&year_2), 81.0);
    unit("total in year 3", pv_finance(&year_3), 86.0);
    // B130(b): the OCI over the coverage totals nil.
    let years = [year_1, year_2, year_3];
    let oci: f64 = years.iter().map(|p| p.other_comprehensive_income()).sum();
    assert!(oci.abs() < 1e-9, "OCI over the coverage: {oci}");
    assert!(years[2].closing.accumulated_oci().abs() < 1e-9);
    (group, years)
}

/// The split of IE164 or IE172: profit or loss, OCI (income, so the
/// expense's opposite sign) and the PV at the allocation's rates (row B).
fn split(years: &[GroupPeriod; 3], profit: [f64; 3], oci: [f64; 3], row_b: [f64; 2]) {
    for (k, p) in years.iter().enumerate() {
        unit(&format!("profit or loss, year {}", k + 1), in_profit(p), profit[k]);
        // The example's OCI is its total less its profit, each rounded from
        // rounded present values (year 2's 81 is 1,716 - 1,635, unrounded
        // 81.72), so it is matched within a unit and a half.
        let ours = -p.other_comprehensive_income();
        assert!(
            (ours - oci[k]).abs() <= 1.5,
            "OCI, year {}: {ours:.2} against the printed {}",
            k + 1,
            oci[k]
        );
    }
    for (k, b) in row_b.iter().enumerate() {
        unit(&format!("row B, year {}", k + 1), years[k].closing.present_value_allocated, *b);
    }
}

#[test]
fn example_15a_the_effective_yield() {
    let (_, years) = run(FinanceAllocation::EffectiveYield, None);
    // IE164, and IE163's row B: 1,562 and 1,678.
    split(&years, [142.0, 116.0, 124.0], [73.0, -35.0, -38.0], [1_562.0, 1_678.0]);
    // IE163: the accumulated OCI (A - B) is 73 and 38.
    unit("A - B, year 1", -years[0].closing.accumulated_oci(), 73.0);
    unit("A - B, year 2", -years[1].closing.accumulated_oci(), 38.0);
}

#[test]
fn example_15a_revises_the_rate_to_7_42_percent() {
    let options = GroupOptions {
        oci: true,
        allocation: FinanceAllocation::EffectiveYield,
        ..GroupOptions::default()
    };
    let mut group =
        Group::recognise(view(&[1_500.0, 0.0, 0.0], &[0.0, 0.0, 1_890.0]), 0.0, flat(0.10), options)
            .unwrap();
    group
        .roll_forward(
            &PeriodInputs::new(paid(1_500.0, 0.0), view(&[0.0, 0.0], &[0.0, 1_802.0]), 0.0)
                .with_financial_revision(view(&[1_500.0, 0.0, 0.0], &[0.0, 0.0, 1_802.0]))
                .with_current_curve(flat(0.05)),
        )
        .unwrap();
    // IE162(b): (1,802 / 1,562)^(1/2) - 1, which is 7.408%; the example
    // prints 7.42%, a rounding of its own, its amounts unaffected.
    let want = (1_802.0 / (1_890.0 / 1.21_f64)).sqrt() - 1.0;
    for r in group.allocation_rates() {
        assert!((r - want).abs() < 1e-9, "{r} against {want}");
        assert!((r - 0.0742).abs() < 1.5e-4, "{r} against the printed 7.42%");
    }
}

#[test]
fn example_15b_the_projected_crediting_rates() {
    let (group, years) = run(FinanceAllocation::ProjectedCrediting, Some([0.08, 0.08, 0.03]));
    // IE172, and IE171's row B: 1,562 and 1,718.
    split(&years, [142.0, 156.0, 84.0], [73.0, -75.0, 2.0], [1_562.0, 1_718.0]);
    // IE171(c): 2 accumulated in OCI at the end of year 2 (A - B).
    unit("A - B, year 2", -years[1].closing.accumulated_oci(), -2.0);
    assert!(group.allocation_rates().is_empty());
}

#[test]
fn example_15b_accretes_at_the_crediting_rates_times_k() {
    let options = GroupOptions {
        oci: true,
        allocation: FinanceAllocation::ProjectedCrediting,
        crediting_rates: Some(vec![0.08; 3]),
        ..GroupOptions::default()
    };
    let mut group =
        Group::recognise(view(&[1_500.0, 0.0, 0.0], &[0.0, 0.0, 1_890.0]), 0.0, flat(0.10), options)
            .unwrap();
    group
        .roll_forward(
            &PeriodInputs::new(paid(1_500.0, 0.0), view(&[0.0, 0.0], &[0.0, 1_802.0]), 0.0)
                .with_financial_revision(view(&[1_500.0, 0.0, 0.0], &[0.0, 0.0, 1_802.0]))
                .with_current_curve(flat(0.05))
                .with_crediting_rates(vec![0.08, 0.08, 0.03]),
        )
        .unwrap();
    // IE169 and IE171: 10% in year 2 (1.08 K) and 4.9% in year 3 (1.03 K),
    // K the IASB's 1.0184 to its four places.
    let rates = group.allocation_rates();
    let k = (1.0 + rates[0]) / 1.08;
    assert!((k - 1.0184).abs() < 1e-4, "K = {k}");
    assert!((rates[0] - 0.10).abs() < 5e-4, "{}", rates[0]);
    assert!((rates[1] - 0.049).abs() < 5e-4, "{}", rates[1]);
    assert!(((1.0 + rates[1]) / 1.03 - k).abs() < 1e-12);
}

#[test]
fn the_locked_in_allocation_on_example_15() {
    // B131 on the same cash flows: profit or loss takes the change in the
    // present value at the locked-in 10%, the revision to 1,802 included.
    let (_, years) = run(FinanceAllocation::LockedIn, None);
    let locked = |t: i32| 1_802.0 / 1.1_f64.powi(3 - t);
    let want = [locked(1) - 1_890.0 / 1.1_f64.powi(3), locked(2) - locked(1), 1_802.0 - locked(2)];
    for (k, p) in years.iter().enumerate() {
        assert!((in_profit(p) - want[k]).abs() < 1e-6, "year {}: {}", k + 1, in_profit(p));
    }
    unit("locked-in, year 1", in_profit(&years[0]), 69.0);
    unit("locked-in, year 2", in_profit(&years[1]), 149.0);
    unit("locked-in, year 3", in_profit(&years[2]), 164.0);
}
