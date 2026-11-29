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
//! yield revised to 7.42% after the change (B132(a)(i): 142, 116 and 124),
//! Example 15B at projected crediting rates times a constant (B132(a)(ii):
//! 142, 156 and 84). `GroupOptions::oci` builds neither: it puts in profit
//! or loss the finance expense at the locked-in 10% on the cash flows as
//! revised (B131), the systematic allocation for cash flows that financial
//! risk does not affect. So this test checks what the engine shares with
//! the example, the total and OCI recycling to nil over the coverage, and
//! records the gap: the allocations of B132(a) are a Next item of the
//! Reserving lane (`[ifrs17-effective-yield]`).

use prospicio_reserving::DiscountCurve;
use prospicio_reserving::ifrs17::{
    ActualCashFlows, CashFlowTiming, ComponentLine, ExpectedCashFlows, Group, GroupOptions,
    GroupPeriod, PeriodInputs,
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

#[test]
fn example_15_the_total_finance_expense_and_oci_recycling() {
    let options = GroupOptions {
        oci: true,
        ..GroupOptions::default()
    };
    let mut group =
        Group::recognise(view(&[1_500.0, 0.0, 0.0], &[0.0, 0.0, 1_890.0]), 0.0, flat(0.10), options)
            .unwrap();
    // IE155(c): the payment's present value is 1,420.
    unit("PV of the payment", group.balances().present_value + 1_500.0, 1_420.0);

    // Year 1: the premium received; the rate falls to 5% and the payment is
    // revised to 1,802 (IE161), a change in financial assumptions.
    let year_1 = group
        .roll_forward(
            &PeriodInputs::new(paid(1_500.0, 0.0), view(&[0.0, 0.0], &[0.0, 1_802.0]), 0.0)
                .with_financial_revision(view(&[1_500.0, 0.0, 0.0], &[0.0, 0.0, 1_802.0]))
                .with_current_curve(flat(0.05)),
        )
        .unwrap();
    let year_2 = group
        .roll_forward(
            &PeriodInputs::new(paid(0.0, 0.0), view(&[0.0], &[1_802.0]), 0.0)
                .with_current_curve(flat(0.05)),
        )
        .unwrap();
    let year_3 = group
        .roll_forward(&PeriodInputs::new(paid(0.0, 1_802.0), view(&[], &[]), 0.0))
        .unwrap();
    let years = [&year_1, &year_2, &year_3];
    // IE163 and IE171, row A: the present value at current rates.
    unit("PV at the end of year 1", year_1.closing.present_value, 1_635.0);
    unit("PV at the end of year 2", year_2.closing.present_value, 1_716.0);
    unit("PV at the end of year 3", year_3.closing.present_value, 0.0);
    // IE164 and IE172: the total comprehensive income from the fulfilment
    // cash flows.
    unit("total in year 1", pv_finance(&year_1), 215.0);
    unit("total in year 2", pv_finance(&year_2), 81.0);
    unit("total in year 3", pv_finance(&year_3), 86.0);
    // B130(b): the OCI over the coverage totals nil, in both examples.
    let oci: f64 = years.iter().map(|p| p.other_comprehensive_income()).sum();
    // Not the example's: profit or loss takes the change in the present
    // value at the locked-in 10%, the revision to 1,802 included, so 69, 149
    // and 164 on the cash flows against 15A's 142, 116 and 124 and 15B's
    // 142, 156 and 84.
    let csm_accretion = |p: &GroupPeriod| p.component(ComponentLine::FinanceExpenses).unwrap().csm;
    let in_profit = |p: &GroupPeriod| p.finance_expenses_in_profit() - csm_accretion(p);
    let locked = |t: i32| 1_802.0 / 1.1_f64.powi(3 - t);
    let want = [locked(1) - 1_890.0 / 1.1_f64.powi(3), locked(2) - locked(1), 1_802.0 - locked(2)];
    for (k, p) in years.iter().enumerate() {
        assert!((in_profit(p) - want[k]).abs() < 1e-6, "year {}: {}", k + 1, in_profit(p));
    }
    unit("locked-in, year 1", in_profit(&year_1), 69.0);
    unit("locked-in, year 2", in_profit(&year_2), 149.0);
    unit("locked-in, year 3", in_profit(&year_3), 164.0);
    assert!(oci.abs() < 1e-9, "OCI over the coverage: {oci}");
    assert!(year_3.closing.accumulated_oci().abs() < 1e-9);
}
