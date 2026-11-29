//! IFRS 17 Illustrative Example 10 (IE113 to IE123): the premium allocation
//! approach (`ifrs17::paa`), against the IASB's figures. The text was read
//! from the Illustrative Examples the user supplied, `www.ifrs.org` being
//! refused to cloud sessions.
//!
//! A 10-month coverage from 1 July 20x1, premium 1,220 and acquisition 20
//! received and paid at once, the acquisition expensed when paid (paragraph
//! 59(a)), nothing discounted (paragraphs 56 and 59(b)). The periods are the
//! entity's half years: July to December 20x1 (six months of coverage, 60%),
//! January to June 20x2 (the last four months, 40%) and July to December
//! 20x2 (no coverage left; the claims are settled for 1,070 in August).
//! Revenue on the passage of time is the pattern 6, 4, 0.

use prospicio_reserving::ifrs17::paa::{Lic, PaaGroup, PaaInputs, PaaOptions, PaaPeriod};
use prospicio_reserving::ifrs17::{CoverageLine, CoverageRow};

fn near(name: &str, ours: f64, want: f64) {
    assert!((ours - want).abs() < 1e-9, "{name}: {ours} against {want}");
}

/// Each column of the reconciliation adds up to its closing row.
fn adds_up(p: &PaaPeriod) {
    let (last, body) = p.by_coverage.split_last().unwrap();
    assert_eq!(last.line, CoverageLine::Closing);
    let sum = |f: fn(&CoverageRow) -> f64| body.iter().map(f).sum::<f64>();
    near("LRC", sum(|r| r.excluding_loss_component), last.excluding_loss_component);
    near("LC", sum(|r| r.loss_component), last.loss_component);
    near("LIC", sum(|r| r.incurred_claims), last.incurred_claims);
}

fn line(p: &PaaPeriod, line: CoverageLine) -> &CoverageRow {
    p.coverage(line).unwrap()
}

#[test]
fn example_10_the_premium_allocation_approach() {
    let options = PaaOptions {
        revenue_pattern: vec![6.0, 4.0, 0.0],
        expense_acquisition: true,
        lic_curve: None,
        period_years: 0.5,
    };
    let mut group = PaaGroup::recognise(1_220.0, 20.0, options).unwrap();

    // July to December 20x1 (IE117(a) and (b)): the premium and the
    // acquisition cash flows at once; claims of 600 with an RA of 36
    // incurred, none paid.
    let h1 = group
        .roll_forward(&PaaInputs::new(1_220.0, 20.0, 636.0, 0.0, Lic::new(600.0, 36.0)))
        .unwrap();
    // IE122: cash inflows 1,220, revenue (732), LRC 488; the LIC 636.
    near("H1 premiums", line(&h1, CoverageLine::PremiumsReceived).excluding_loss_component, 1_220.0);
    near("H1 revenue", h1.insurance_revenue, 732.0);
    near("H1 LRC", h1.closing.lrc_excluding_loss_component, 488.0);
    near("H1 LIC", h1.closing.lic.total(), 636.0);
    near("H1 LIC PV", h1.closing.lic.present_value, 600.0);
    near("H1 LIC RA", h1.closing.lic.risk_adjustment, 36.0);
    // IE123: expenses 656 (636 and the acquisition's 20), profit 76; IE120:
    // the liability 1,124.
    near("H1 acquisition", h1.acquisition_expense, 20.0);
    near("H1 past service", h1.past_service, 0.0);
    near("H1 expenses", h1.insurance_service_expenses(), 656.0);
    near("H1 profit", h1.profit(), 76.0);
    near("H1 liability", h1.closing.liability(), 1_124.0);
    near("H1 loss component", h1.closing.loss_component, 0.0);
    adds_up(&h1);

    // January to June 20x2 (IE117(c)): claims of 400 with an RA of 24.
    let h2 = group
        .roll_forward(&PaaInputs::new(0.0, 0.0, 424.0, 0.0, Lic::new(1_000.0, 60.0)))
        .unwrap();
    // IE122: revenue (488), the LRC nil, the LIC 1,060; IE123: expenses
    // 424, profit 64; IE120: the liability 1,060 and equity 140.
    near("H2 revenue", h2.insurance_revenue, 488.0);
    near("H2 LRC", h2.closing.lrc(), 0.0);
    near("H2 LIC", h2.closing.lic.total(), 1_060.0);
    near("H2 expenses", h2.insurance_service_expenses(), 424.0);
    near("H2 profit", h2.profit(), 64.0);
    near("H2 liability", h2.closing.liability(), 1_060.0);
    near("equity at June 20x2", h1.profit() + h2.profit(), 140.0);
    adds_up(&h2);

    // July to December 20x2 (IE117(d) and (e)): every claim settled for
    // 1,070, the RA released when paid.
    let h3 = group
        .roll_forward(&PaaInputs::new(0.0, 0.0, 0.0, 1_070.0, Lic::new(0.0, 0.0)))
        .unwrap();
    // IE122 note (e): expenses 10, a loss of 70 on the estimate and a gain
    // of 60 from the RA, both changes for past service; cash outflows
    // (1,070); IE123: a loss of 10; IE120: equity 130.
    near("H3 revenue", h3.insurance_revenue, 0.0);
    near("H3 past service", h3.past_service, 70.0 - 60.0);
    near("H3 expenses", h3.insurance_service_expenses(), 10.0);
    near("H3 paid", line(&h3, CoverageLine::ClaimsAndExpensesPaid).incurred_claims, -1_070.0);
    near("H3 profit", h3.profit(), -10.0);
    near("H3 liability", h3.closing.liability(), 0.0);
    near("equity at December 20x2", h1.profit() + h2.profit() + h3.profit(), 130.0);
    adds_up(&h3);

    // The coverage has ended.
    assert!(
        group
            .roll_forward(&PaaInputs::new(0.0, 0.0, 0.0, 0.0, Lic::default()))
            .is_err()
    );
}
