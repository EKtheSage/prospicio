//! IFRS 17 Illustrative Examples 11 (IE124 to IE129) and 12A to 12C (IE130
//! to IE138O): reinsurance contracts held (`ifrs17::reinsurance`), against
//! the IASB's figures. The text was read from the Illustrative Examples the
//! user supplied, `www.ifrs.org` being refused to cloud sessions.
//!
//! Every example ignores discounting and non-performance, so the curve is
//! flat at nil. The IASB shows the asset's components with the reverse sign
//! of a liability (an asset of 115 as (115)); here the asset and its
//! fulfilment cash flows are positive, and the reinsurance CSM is positive
//! for a net cost and negative for a net gain.

use prospicio_reserving::DiscountCurve;
use prospicio_reserving::ifrs17::reinsurance::{
    CededActual, CededCashFlows, CededLine, CededRow, ReinsuranceHeld, ReinsuranceInputs,
    ReinsuranceOptions, ReinsurancePeriod,
};
use prospicio_reserving::ifrs17::{ExpectedCashFlows, Group, GroupOptions, PeriodInputs};

fn near(name: &str, ours: f64, want: f64) {
    assert!((ours - want).abs() < 1e-9, "{name}: {ours} against {want}");
}

fn flat() -> DiscountCurve {
    DiscountCurve::flat(0.0).unwrap()
}

/// Each column of the reconciliation adds up to its closing row, and the
/// asset moves by the profit or loss and the cash.
fn adds_up(p: &ReinsurancePeriod, opening_asset: f64) {
    let (last, body) = p.by_component.split_last().unwrap();
    assert_eq!(last.line, CededLine::Closing);
    let sum = |f: fn(&CededRow) -> f64| body.iter().map(f).sum::<f64>();
    near("PV", sum(|r| r.present_value), last.present_value);
    near("RA", sum(|r| r.risk_adjustment), last.risk_adjustment);
    near("CSM", sum(|r| r.csm), last.csm);
    near("asset", last.total(), p.closing.asset());
    let cash = p.component(CededLine::PremiumsPaid).unwrap().present_value
        + p.component(CededLine::RecoveriesReceived).unwrap().present_value;
    near("asset movement", p.closing.asset() - opening_asset, p.profit() + cash);
    let lr = p.loss_recovery;
    near(
        "loss-recovery component",
        lr.opening + lr.losses - lr.reversals + lr.finance - lr.released,
        lr.closing,
    );
}

/// Example 11: a 30% cover of a group whose outflows are worth 900 with an
/// RA of 60, so recoveries of 270 and an RA of 18, for a premium of 260
/// (11A) or 300 (11B). The CSM takes the net gain or net cost, and the
/// asset is nil at recognition with nothing in profit or loss.
#[test]
fn example_11_a_net_gain_and_a_net_cost_at_recognition() {
    for (premium, fcf, csm) in [(260.0, 28.0, -28.0), (300.0, -12.0, 12.0)] {
        let held = ReinsuranceHeld::recognise(
            CededCashFlows::new(vec![premium], vec![270.0]),
            18.0,
            flat(),
            ReinsuranceOptions::default(),
            &[],
        )
        .unwrap();
        let b = held.balances();
        // IE129: the present value of the cash flows (10) or 30, the RA
        // (18), the fulfilment cash flows (28) or 12.
        near("PV", b.present_value, 270.0 - premium);
        near("RA", b.risk_adjustment, 18.0);
        near("FCF", b.fulfilment_cash_flows(), fcf);
        near("CSM", b.csm, csm);
        near("asset", b.asset(), 0.0);
        near("no loss recovery", b.loss_recovery, 0.0);
    }
}

/// Examples 12A and 12B: an underlying group with fulfilment cash flows of
/// 300 and a CSM of 100 just before the end of year 1, and a 30% cover with
/// fulfilment cash flows of 90 and a CSM of 25 (a net cost; IE135). Both
/// are set up as two periods: the premiums of 400 and 115 paid in year 1,
/// the claims and recoveries expected in year 2, the coverage units all in
/// year 2, so that nothing is released before the revision at the end of
/// year 1 (IE136) is measured.
fn example_12() -> (Group, ReinsuranceHeld) {
    let group = Group::recognise(
        ExpectedCashFlows::new(2)
            .with_premiums(vec![400.0, 0.0])
            .with_claims(vec![0.0, 300.0]),
        0.0,
        flat(),
        GroupOptions {
            coverage_units: Some(vec![0.0, 1.0]),
            ..GroupOptions::default()
        },
    )
    .unwrap();
    near("underlying CSM", group.balances().csm, 100.0);
    let held = ReinsuranceHeld::recognise(
        CededCashFlows::new(vec![115.0, 0.0], vec![0.0, 90.0]),
        0.0,
        flat(),
        ReinsuranceOptions {
            coverage_units: Some(vec![0.0, 1.0]),
            ..ReinsuranceOptions::default()
        },
        &[(&group, 0.3)],
    )
    .unwrap();
    near("reinsurance CSM", held.balances().csm, 25.0);
    near("reinsurance asset", held.balances().asset(), 0.0);
    (group, held)
}

/// Year 1 with the underlying claims revised to `claims` and the
/// recoveries to 30% of them.
fn example_12_year_1(claims: f64) -> (Group, ReinsurancePeriod, prospicio_reserving::ifrs17::GroupPeriod) {
    let (mut group, mut held) = example_12();
    let u = group
        .roll_forward(&PeriodInputs::new(
            group.as_expected(),
            ExpectedCashFlows::new(1).with_claims(vec![claims]),
            0.0,
        ))
        .unwrap();
    // Just before the revision the asset is 115 (IE135): the premium paid.
    let p = held
        .roll_forward(
            &ReinsuranceInputs::new(
                CededActual {
                    premiums: 115.0,
                    premiums_for_future_service: 0.0,
                    recoveries: 0.0,
                },
                CededCashFlows::new(vec![0.0], vec![0.3 * claims]),
                0.0,
            ),
            &[&u],
        )
        .unwrap();
    adds_up(&p, 0.0);
    (group, p, u)
}

/// Example 12A (IE137): the underlying fulfilment cash flows rise by 50,
/// absorbed by its CSM; the cover's rise of 15 adjusts its CSM in full,
/// from 25 to 10, and nothing reaches profit or loss.
#[test]
fn example_12a_an_underlying_group_that_stays_profitable() {
    let (_, p, u) = example_12_year_1(350.0);
    near("underlying FCF", u.closing.fulfilment_cash_flows(), 350.0);
    near("underlying CSM", u.closing.csm, 50.0);
    near("underlying liability", u.closing.liability(), 400.0);
    near("underlying loss", u.onerous_losses, 0.0);
    near("FCF", p.closing.fulfilment_cash_flows(), 105.0);
    near("CSM", p.closing.csm, 10.0);
    near("asset", p.closing.asset(), 115.0);
    near("future service", p.component(CededLine::FutureService).unwrap().csm, -15.0);
    near("no loss recovery", p.closing.loss_recovery, 0.0);
    near("profit", p.profit(), 0.0);
}

/// Example 12B (IE138): the underlying fulfilment cash flows rise by 160,
/// 100 absorbed by its CSM and 60 a loss. The cover's rise of 48 adjusts
/// its CSM by 30% of 100 = 30, from a net cost of 25 to a net gain of 5,
/// and 30% of 60 = 18 is income.
#[test]
fn example_12b_an_underlying_group_that_becomes_onerous() {
    let (_, p, u) = example_12_year_1(460.0);
    near("underlying FCF", u.closing.fulfilment_cash_flows(), 460.0);
    near("underlying CSM", u.closing.csm, 0.0);
    near("underlying liability", u.closing.liability(), 460.0);
    near("underlying loss", u.onerous_losses, 60.0);
    near("underlying profit", u.profit(), -60.0);
    near("FCF", p.closing.fulfilment_cash_flows(), 138.0);
    near("CSM", p.closing.csm, -5.0);
    near("asset", p.closing.asset(), 133.0);
    near("income", p.recovered.losses, 18.0);
    near("loss-recovery component", p.closing.loss_recovery, 18.0);
    near("profit", p.profit(), 18.0);
}

/// Example 12C (IE138A to IE138O): a 30% cover of a profitable group
/// (premiums 900, claims of 200 a year) and an onerous one (premiums 210,
/// claims of 100 a year, a loss of 90) over three years, for a premium of
/// 315; at the end of year 2 the remaining claims of both groups rise by
/// 10%, and the recoveries with them.
#[test]
fn example_12c_a_cover_of_an_onerous_and_a_profitable_group() {
    let three = |premium: f64, claims: f64| {
        Group::recognise(
            ExpectedCashFlows::new(3)
                .with_premiums(vec![premium, 0.0, 0.0])
                .with_claims(vec![claims; 3]),
            0.0,
            flat(),
            GroupOptions::default(),
        )
        .unwrap()
    };
    let mut profitable = three(900.0, 200.0);
    let mut onerous = three(210.0, 100.0);
    // IE138G.
    near("profitable CSM", profitable.balances().csm, 300.0);
    near("onerous liability", onerous.balances().liability(), 90.0);
    near("onerous loss", onerous.balances().loss_component, 90.0);
    let mut held = ReinsuranceHeld::recognise(
        CededCashFlows::new(vec![315.0, 0.0, 0.0], vec![90.0; 3]),
        0.0,
        flat(),
        ReinsuranceOptions::default(),
        &[(&profitable, 0.3), (&onerous, 0.3)],
    )
    .unwrap();
    // IE138K: fulfilment cash flows of 45 net outflows, a CSM of 45 before
    // and 72 after the loss-recovery adjustment of 27, an asset of 27.
    let b = held.balances();
    near("FCF at recognition", b.fulfilment_cash_flows(), -45.0);
    near("CSM at recognition", b.csm, 72.0);
    near("loss-recovery component at recognition", b.loss_recovery, 27.0);
    near("asset at recognition", b.asset(), 27.0);

    // The remaining claims of each group, by year, and the recoveries.
    let remaining = |year: usize, claims: f64| {
        let left = 3 - year;
        let rise = if year >= 2 { 1.1 } else { 1.0 };
        vec![claims * rise; left]
    };
    // IE138O, year by year: insurance revenue, insurance service expenses,
    // the allocation of reinsurance premiums paid and the amounts
    // recovered; IE138L and IE138M: the asset, its CSM and its
    // loss-recovery component at the year end.
    let want = [
        (370.0, 360.0, 105.0, 108.0, 228.0, 48.0, 18.0),
        (360.0, 280.0, 102.0, 84.0, 120.0, 21.0, 12.0),
        (380.0, 290.0, 108.0, 87.0, 0.0, 0.0, 0.0),
    ];
    // The first period's reconciliation starts before recognition, so its
    // profit includes the income of 27 at recognition.
    let mut opening = 0.0;
    let (mut revenue, mut expenses, mut allocation, mut recovered) = (0.0, 0.0, 0.0, 0.0);
    for (year, w) in (1..=3).zip(want) {
        let up = profitable
            .roll_forward(&PeriodInputs::new(
                profitable.as_expected(),
                ExpectedCashFlows::new(3 - year).with_claims(remaining(year, 200.0)),
                0.0,
            ))
            .unwrap();
        let uo = onerous
            .roll_forward(&PeriodInputs::new(
                onerous.as_expected(),
                ExpectedCashFlows::new(3 - year).with_claims(remaining(year, 100.0)),
                0.0,
            ))
            .unwrap();
        let recoveries = held.as_expected().recoveries;
        let p = held
            .roll_forward(
                &ReinsuranceInputs::new(
                    held.as_expected(),
                    CededCashFlows::new(vec![0.0; 3 - year], remaining(year, 90.0)),
                    0.0,
                ),
                &[&up, &uo],
            )
            .unwrap();
        adds_up(&p, opening);
        let name = |s: &str| format!("year {year}: {s}");
        near(&name("revenue"), up.insurance_revenue() + uo.insurance_revenue(), w.0);
        near(
            &name("service expenses"),
            up.insurance_service_expenses() + uo.insurance_service_expenses(),
            w.1,
        );
        near(&name("allocation of premiums"), p.allocation.total(), w.2);
        near(&name("amounts recovered"), p.recovered.total(), w.3);
        near(&name("asset"), p.closing.asset(), w.4);
        near(&name("CSM"), p.closing.csm, w.5);
        near(&name("loss-recovery component"), p.closing.loss_recovery, w.6);
        near(&name("net"), p.recovered.total() - p.allocation.total(), w.3 - w.2);
        near(&name("profit"), p.profit(), w.3 - w.2);
        match year {
            1 => {
                // IE138L(a): 72 / 3 released; the component's reversal of
                // 9 follows the onerous group's 30; the recoveries of 90
                // are received.
                near("year 1: CSM released", p.allocation.csm_released, 24.0);
                near("year 1: reversal", p.loss_recovery.released, 9.0);
                near("year 1: recoveries", recoveries, 90.0);
                near("year 1: profitable CSM", up.closing.csm, 200.0);
            }
            2 => {
                // IE138M: the underlying CSM 200 - 20 - 90 = 90, a further
                // underlying loss of 10, its 30% of 3 in profit or loss and
                // the rest of the rise of 9 in the CSM, (48 - 6) / 2
                // released; IE138N: the asset for remaining coverage
                // excluding the component from 210 to 108.
                near("year 2: profitable CSM", up.closing.csm, 90.0);
                near("year 2: underlying loss", uo.onerous_losses, 10.0);
                near("year 2: onerous liability", uo.closing.liability(), 110.0);
                near("year 2: loss recovered", p.recovered.losses, 3.0);
                near("year 2: future service", p.component(CededLine::FutureService).unwrap().csm, -9.0);
                near("year 2: matched", p.component(CededLine::LossRecovery).unwrap().csm, 3.0);
                near("year 2: CSM released", p.allocation.csm_released, 21.0);
                near("year 2: reversal", p.loss_recovery.released, 9.0);
                near("year 2: FCF", p.closing.fulfilment_cash_flows(), 99.0);
                near(
                    "year 2: asset excluding the component",
                    p.closing.asset() - p.closing.loss_recovery,
                    108.0,
                );
            }
            _ => {
                near("year 3: reversal", p.loss_recovery.released, 12.0);
                near("year 3: recoveries", recoveries, 99.0);
            }
        }
        revenue += up.insurance_revenue() + uo.insurance_revenue();
        expenses += up.insurance_service_expenses() + uo.insurance_service_expenses();
        allocation += p.allocation.total();
        recovered += p.recovered.total();
        opening = p.closing.asset();
    }
    // IE138O's totals: 1,110, 930, 315 and 279, an insurance service result
    // of 144.
    near("total revenue", revenue, 1_110.0);
    near("total expenses", expenses, 930.0);
    near("total allocation", allocation, 315.0);
    near("total recovered", recovered, 279.0);
    near("service result", revenue - expenses + recovered - allocation, 144.0);
}
