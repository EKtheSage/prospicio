//! Short-rate cancellations and audit premium adjustments in
//! `prospicio_pricing::earned` (`[earned-short-rate]`): hand-computed
//! premiums, the pro-rata cancellation as a penalty of 0, and unearned
//! premium rolling forward as opening plus written less earned in every
//! window, by calendar and by policy period, for every earning method.

use prospicio_pricing::earned::{
    Date, EarnedRow, EarningMethod, Policy, ShortRate, ShortRateTable, Windows, earned_exposure,
};
use prospicio_pricing::ratemaking::PeriodKind;

const METHODS: [EarningMethod; 3] = [
    EarningMethod::Daily,
    EarningMethod::HalfMonth,
    EarningMethod::TwentyFourths,
];

fn d(year: i32, month: u8, day: u8) -> Date {
    Date::new(year, month, day).unwrap()
}

fn near(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
}

fn table(policies: &[Policy], windows: &Windows, kind: PeriodKind, method: EarningMethod, valuation: Option<Date>) -> Vec<EarnedRow> {
    earned_exposure(policies, windows, kind, method, valuation).unwrap().rows().to_vec()
}

/// Every window of every calendar table: opening unearned plus written
/// less earned is the closing unearned, up to the valuation date. The
/// windows start before every policy, so the first opening is 0.
fn assert_rolls_forward(policies: &[Policy], windows: &Windows, method: EarningMethod, valuation: Option<Date>) {
    let rows = table(policies, windows, PeriodKind::Calendar, method, valuation);
    let mut opening = 0.0;
    let mut label = None;
    for row in rows.iter().filter(|r| valuation.is_none_or(|v| r.from < v)) {
        if label != Some(&row.label) {
            opening = 0.0;
            label = Some(&row.label);
        }
        let closing = opening + row.written - row.earned;
        assert!(
            (closing - row.unearned).abs() <= 1e-12 * (1.0 + opening.abs() + row.written.abs() + row.earned.abs()),
            "{method:?} {}..{}: {opening} + {} - {} is {closing}, not {}",
            row.from,
            row.to,
            row.written,
            row.earned,
            row.unearned
        );
        opening = row.unearned;
    }
}

/// Every policy period as of a valuation date: written less earned is
/// unearned; at ultimate, earned is written.
fn assert_policy_periods_balance(policies: &[Policy], windows: &Windows, method: EarningMethod, valuation: Option<Date>) {
    for row in table(policies, windows, PeriodKind::Policy, method, valuation) {
        assert!(
            (row.written - row.earned - row.unearned).abs() <= 1e-12 * (1.0 + row.written.abs() + row.earned.abs()),
            "{method:?} {}..{} at {valuation:?}: {} - {} is not {}",
            row.from,
            row.to,
            row.written,
            row.earned,
            row.unearned
        );
    }
}

fn all_windows() -> [Windows; 3] {
    [
        Windows::years(2022, 2026).unwrap(),
        Windows::quarters(2022, 2026).unwrap(),
        Windows::months(2022, 2026).unwrap(),
    ]
}

fn assert_balances_everywhere(policies: &[Policy]) {
    for windows in all_windows() {
        for method in METHODS {
            for valuation in [None, Some(d(2023, 7, 1)), Some(d(2024, 2, 15)), Some(d(2024, 3, 1)), Some(d(2025, 3, 16))] {
                assert_rolls_forward(policies, &windows, method, valuation);
                assert_policy_periods_balance(policies, &windows, method, valuation);
            }
        }
    }
}

/// 3,650 for 2023, cancelled on 1 July: 181 days elapsed, 184 unearned,
/// so 1,810 earned pro rata and 1,840 unearned pro rata.
fn annual() -> Policy {
    Policy::new(d(2023, 1, 1), d(2024, 1, 1), 3650.0).unwrap()
}

#[test]
fn a_ten_percent_penalty_keeps_a_tenth_of_the_unearned() {
    let policy = annual().cancelled_short_rate(d(2023, 7, 1), &ShortRate::Penalty(0.1)).unwrap();
    let years = Windows::years(2023, 2024).unwrap();
    let rows = table(std::slice::from_ref(&policy), &years, PeriodKind::Calendar, EarningMethod::Daily, None);
    // Written 3,650 less a return of 90% of 1,840; earned 1,810 plus 184 kept.
    assert!(near(rows[0].written, 1994.0, 1e-15));
    assert!(near(rows[0].earned, 1994.0, 1e-15));
    assert!(rows[0].unearned.abs() < 1e-9);
    assert_eq!(rows[0].in_force, 0.0);
    assert_eq!((rows[1].written, rows[1].earned, rows[1].in_force), (0.0, 0.0, 0.0));
    // The return and the penalty fall on 30 June, the last day in force.
    assert!(near(policy.earned_between(d(2023, 6, 30), d(2023, 7, 1)), 10.0 + 184.0, 1e-12));
    // On 30 June one day is left pro rata, and the penalty is still to come.
    assert!(near(policy.unearned_at(d(2023, 6, 30)), 10.0 + 184.0, 1e-12));
    assert_eq!(policy.unearned_at(d(2023, 7, 1)), 0.0);
    let by_policy = table(&[policy], &years, PeriodKind::Policy, EarningMethod::Daily, None);
    assert!(near(by_policy[0].written, 1994.0, 1e-15) && near(by_policy[0].earned, 1994.0, 1e-15));
}

#[test]
fn a_penalty_of_one_returns_nothing() {
    let policy = annual().cancelled_short_rate(d(2023, 7, 1), &ShortRate::Penalty(1.0)).unwrap();
    let years = Windows::years(2023, 2024).unwrap();
    let rows = table(std::slice::from_ref(&policy), &years, PeriodKind::Calendar, EarningMethod::Daily, None);
    assert!(near(rows[0].written, 3650.0, 1e-15));
    assert!(near(rows[0].earned, 3650.0, 1e-15));
    assert!(rows[0].unearned.abs() < 1e-9);
    assert!(near(policy.earned_between(d(2023, 1, 1), d(2024, 1, 1)), 3650.0, 1e-15));
}

#[test]
fn a_table_reads_the_short_rate_share_of_the_term() {
    // Earned share 0.1 + t up to half the term: at t = 181/365 the insurer
    // earns 3,650 * (t + 0.1), the pro-rata 1,810 plus 365.
    let table_rate = ShortRateTable::new(vec![(0.0, 0.1), (0.5, 0.6), (1.0, 1.0)]).unwrap();
    let policy = annual().cancelled_short_rate(d(2023, 7, 1), &ShortRate::Table(table_rate)).unwrap();
    let earned = policy.earned_between(d(2023, 1, 1), d(2024, 1, 1));
    assert!(near(earned, 1810.0 + 365.0, 1e-12), "{earned}");
    let years = Windows::years(2023, 2024).unwrap();
    let rows = table(&[policy], &years, PeriodKind::Calendar, EarningMethod::Daily, None);
    assert!(near(rows[0].written, 2175.0, 1e-12) && near(rows[0].earned, 2175.0, 1e-12));
    // A table at or under pro rata keeps nothing.
    let flat = ShortRateTable::new(vec![(0.0, 0.0), (1.0, 1.0)]).unwrap();
    assert_eq!(ShortRate::Table(flat).retained_share(0.4).unwrap(), 0.0);
}

/// A mixed book: annual and short terms through leap years, some endorsed,
/// some cancelled on any day.
fn book() -> Vec<(Policy, Option<Date>)> {
    let mut state = 20_261_130u64;
    let mut next = |n: u64| {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % n
    };
    let first = d(2022, 3, 1);
    let mut out = Vec::new();
    for _ in 0..80 {
        let effective = first.plus_days(next(900) as i64).unwrap();
        let term = [91, 182, 365, 366, 730][next(5) as usize];
        let expiration = effective.plus_days(term).unwrap();
        let mut policy = Policy::new(effective, expiration, 100.0 + next(2000) as f64).unwrap();
        if next(2) == 0 {
            let date = effective.plus_days(1 + next((term / 2) as u64) as i64).unwrap();
            policy = policy.endorsed(date, 50.0 + next(3000) as f64).unwrap();
        }
        let after = policy.changes().last().map_or(effective, |c| c.0);
        let room = expiration.days_since(after) - 1;
        let cancel = (room > 0 && next(3) > 0).then(|| after.plus_days(1 + next(room as u64) as i64).unwrap());
        out.push((policy, cancel));
    }
    out
}

#[test]
fn a_penalty_of_zero_is_the_pro_rata_cancellation_bit_for_bit() {
    let (pro_rata, short): (Vec<Policy>, Vec<Policy>) = book()
        .into_iter()
        .filter_map(|(p, c)| c.map(|c| (p.clone().cancelled(c).unwrap(), p.cancelled_short_rate(c, &ShortRate::Penalty(0.0)).unwrap())))
        .unzip();
    assert!(pro_rata.len() > 30);
    for windows in all_windows() {
        for method in METHODS {
            for kind in [PeriodKind::Calendar, PeriodKind::Policy] {
                for valuation in [None, Some(d(2023, 11, 17)), Some(d(2025, 1, 1))] {
                    assert_eq!(
                        table(&pro_rata, &windows, kind, method, valuation),
                        table(&short, &windows, kind, method, valuation),
                        "{method:?} {kind:?} {valuation:?}"
                    );
                }
            }
        }
    }
    for (a, b) in pro_rata.iter().zip(&short) {
        for date in [d(2022, 6, 1), d(2023, 2, 28), d(2024, 2, 29), d(2025, 9, 30)] {
            assert_eq!(a.unearned_at(date).to_bits(), b.unearned_at(date).to_bits());
            assert_eq!(
                a.earned_between(d(2022, 1, 1), date).to_bits(),
                b.earned_between(d(2022, 1, 1), date).to_bits()
            );
        }
    }
}

#[test]
fn a_short_rate_book_rolls_forward_in_every_window() {
    let rate = ShortRate::Table(ShortRateTable::new(vec![(0.0, 0.05), (0.25, 0.4), (0.75, 0.85), (1.0, 1.0)]).unwrap());
    let policies: Vec<Policy> = book()
        .into_iter()
        .enumerate()
        .map(|(k, (p, c))| {
            let p = p.with_label(if k % 2 == 0 { "a" } else { "b" });
            match c {
                Some(c) if k % 3 == 0 => p.cancelled_short_rate(c, &ShortRate::Penalty(0.1)).unwrap(),
                Some(c) if k % 3 == 1 => p.cancelled_short_rate(c, &rate).unwrap(),
                Some(c) => p.cancelled(c).unwrap(),
                None => p,
            }
        })
        .collect();
    assert_balances_everywhere(&policies);
    // At ultimate every policy has earned all it wrote.
    for method in METHODS {
        let rows = table(&policies, &Windows::years(2022, 2027).unwrap(), PeriodKind::Calendar, method, None);
        let written: f64 = rows.iter().map(|r| r.written).sum();
        let earned: f64 = rows.iter().map(|r| r.earned).sum();
        assert!(near(written, earned, 1e-12), "{method:?}: {written} {earned}");
        assert!(rows.iter().filter(|r| r.from.ymd().0 == 2027).all(|r| r.unearned.abs() < 1e-8));
    }
    // By exact days, what is unearned at one date less at a later one is
    // what is earned between them.
    for p in &policies {
        let (a, b) = (d(2023, 4, 17), d(2024, 8, 3));
        assert!(near(p.unearned_at(a) - p.unearned_at(b), p.earned_between(a, b), 1e-12));
    }
}

#[test]
fn an_endorsed_policy_cancelled_short_rate_in_the_next_year() {
    // 400 for the year from 1 July 2023 (366 days, over 29 February 2024),
    // 800 from 1 October, cancelled on 1 March 2024 with a 10% penalty.
    let policy = Policy::new(d(2023, 7, 1), d(2024, 7, 1), 400.0)
        .unwrap()
        .endorsed(d(2023, 10, 1), 800.0)
        .unwrap()
        .cancelled_short_rate(d(2024, 3, 1), &ShortRate::Penalty(0.1))
        .unwrap();
    let unearned = 800.0 * 122.0 / 366.0; // 1 March to 1 July
    let years = Windows::years(2023, 2024).unwrap();
    let rows = table(std::slice::from_ref(&policy), &years, PeriodKind::Calendar, EarningMethod::Daily, None);
    let written_2023 = 400.0 + 400.0 * 274.0 / 366.0;
    let earned_2023 = (400.0 * 92.0 + 800.0 * 92.0) / 366.0;
    assert!(near(rows[0].written, written_2023, 1e-14));
    assert!(near(rows[0].earned, earned_2023, 1e-14));
    assert!(near(rows[0].unearned, written_2023 - earned_2023, 1e-14));
    // 2024 writes the short-rate return, negative, on 29 February, and earns
    // January and February pro rata plus the penalty.
    assert!(near(rows[1].written, -0.9 * unearned, 1e-14));
    assert!(near(rows[1].earned, 800.0 * 60.0 / 366.0 + 0.1 * unearned, 1e-14));
    assert!(rows[1].unearned.abs() < 1e-10);
    assert_eq!(rows[1].in_force, 0.0);
    assert_balances_everywhere(&[policy]);
}

#[test]
fn a_late_month_cancellation_balances_on_the_month_grids() {
    // Cancelled on 31 January and on 1 February: the half-month grid takes
    // 31 January to the next month's start, while the return is written on
    // 30 January; nothing stays unearned past the window of the last day.
    for cancel in [d(2024, 1, 31), d(2024, 2, 1), d(2024, 1, 16), d(2024, 1, 17)] {
        let policy = Policy::new(d(2023, 5, 20), d(2024, 5, 20), 1200.0)
            .unwrap()
            .cancelled_short_rate(cancel, &ShortRate::Penalty(0.25))
            .unwrap();
        let months = Windows::months(2023, 2024).unwrap();
        for method in METHODS {
            assert_rolls_forward(std::slice::from_ref(&policy), &months, method, None);
            // The twenty-fourths rule takes a cancellation to the middle of
            // its month, and earns up to there.
            if method == EarningMethod::TwentyFourths {
                continue;
            }
            let rows = table(std::slice::from_ref(&policy), &months, PeriodKind::Calendar, method, None);
            let last_day = cancel.plus_days(-1).unwrap();
            let k = rows.iter().position(|r| r.from <= last_day && last_day < r.to).unwrap();
            assert!(rows[k..].iter().all(|r| r.unearned.abs() < 1e-9), "{method:?} {cancel}: {:?}", rows[k]);
            assert!(rows[k + 1..].iter().all(|r| r.written == 0.0 && r.earned == 0.0));
        }
    }
}

/// A deposit premium of 1,000 for 2023 audited twice: +150 on 15 March 2024
/// and -80 on 31 January 2024; and one cancelled short rate and audited.
fn audited() -> Vec<Policy> {
    vec![
        Policy::new(d(2023, 1, 1), d(2024, 1, 1), 1000.0)
            .unwrap()
            .audited(d(2024, 3, 15), 150.0)
            .unwrap()
            .audited(d(2024, 1, 31), -80.0)
            .unwrap(),
        Policy::new(d(2023, 4, 1), d(2024, 4, 1), 2000.0)
            .unwrap()
            .cancelled_short_rate(d(2023, 10, 1), &ShortRate::Penalty(0.1))
            .unwrap()
            .audited(d(2023, 12, 31), 40.0)
            .unwrap(),
    ]
}

#[test]
fn audits_are_written_and_earned_on_their_dates() {
    let policies = audited();
    assert_eq!(policies[0].audits(), &[(d(2024, 1, 31), -80.0), (d(2024, 3, 15), 150.0)]);
    let years = Windows::years(2023, 2025).unwrap();
    for method in [EarningMethod::Daily, EarningMethod::HalfMonth] {
        let rows = table(&policies[..1], &years, PeriodKind::Calendar, method, None);
        assert!(near(rows[0].written, 1000.0, 1e-15) && near(rows[0].earned, 1000.0, 1e-12));
        assert!(rows[0].unearned.abs() < 1e-9);
        assert!(near(rows[1].written, 70.0, 1e-15) && near(rows[1].earned, 70.0, 1e-15));
        assert!(rows[1].unearned.abs() < 1e-9 && rows[1].in_force == 0.0);
        // As of 1 March 2024 only the January audit is known.
        let rows = table(&policies[..1], &years, PeriodKind::Calendar, method, Some(d(2024, 3, 1)));
        assert!(near(rows[1].written, -80.0, 1e-15) && near(rows[1].earned, -80.0, 1e-15));
        // A policy period holds every audit, once booked.
        let rows = table(&policies[..1], &years, PeriodKind::Policy, method, None);
        assert!(near(rows[0].written, 1070.0, 1e-15) && near(rows[0].earned, 1070.0, 1e-12));
        assert_eq!((rows[1].written, rows[1].earned), (0.0, 0.0));
        let rows = table(&policies[..1], &years, PeriodKind::Policy, method, Some(d(2024, 3, 1)));
        assert!(near(rows[0].written, 920.0, 1e-15) && near(rows[0].earned, 920.0, 1e-12));
        assert!(rows[0].unearned.abs() < 1e-9);
        let rows = table(&policies[..1], &years, PeriodKind::Policy, method, Some(d(2023, 7, 1)));
        assert!(near(rows[0].written, 1000.0, 1e-15));
        assert!(near(rows[0].written - rows[0].earned, rows[0].unearned, 1e-12));
    }
    // By exact days: earned on the audit's date, never unearned.
    let p = &policies[0];
    assert_eq!(p.earned_between(d(2024, 3, 15), d(2024, 3, 16)), 150.0);
    assert_eq!(p.earned_between(d(2024, 3, 16), d(2025, 1, 1)), 0.0);
    assert_eq!(p.unearned_at(d(2024, 1, 1)), 0.0);
    assert!(!p.in_force_at(d(2024, 3, 15)));
    // The audit of a short-rate cancelled policy, in December 2023.
    let q = &policies[1];
    let rows = table(std::slice::from_ref(q), &years, PeriodKind::Calendar, EarningMethod::Daily, None);
    let unearned = 2000.0 * 183.0 / 366.0; // 1 October 2023 to 1 April 2024
    assert!(near(rows[0].written, 2000.0 - 0.9 * unearned + 40.0, 1e-14));
    assert!(near(rows[0].earned, 2000.0 * 183.0 / 366.0 + 0.1 * unearned + 40.0, 1e-14));
    assert!(rows[0].unearned.abs() < 1e-9);
}

#[test]
fn audits_on_month_ends_stay_in_their_windows() {
    // 31 January is on the next month's start on the half-month grid; the
    // audit stays in January with what it writes.
    let policies = audited();
    let months = Windows::months(2023, 2024).unwrap();
    for method in METHODS {
        let rows = table(&policies, &months, PeriodKind::Calendar, method, None);
        let jan = rows.iter().position(|r| r.from == d(2024, 1, 1)).unwrap();
        assert!(near(rows[jan].written, -80.0, 1e-15), "{method:?}");
        // On the twenty-fourths rule the deposit premium earns its last
        // twenty-fourth in January 2024 too.
        let pro_rata = if method == EarningMethod::TwentyFourths { 1000.0 / 24.0 } else { 0.0 };
        assert!(near(rows[jan].earned, pro_rata - 80.0, 1e-10), "{method:?}: {}", rows[jan].earned);
    }
    assert_balances_everywhere(&policies);
}

#[test]
fn bad_short_rates_and_audits_are_refused() {
    let p = annual();
    for penalty in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
        assert!(p.clone().cancelled_short_rate(d(2023, 7, 1), &ShortRate::Penalty(penalty)).is_err(), "{penalty}");
    }
    // The cancellation itself must be valid, and only once.
    let rate = ShortRate::Penalty(0.1);
    assert!(p.clone().cancelled_short_rate(d(2023, 1, 1), &rate).is_err());
    assert!(p.clone().cancelled_short_rate(d(2024, 1, 1), &rate).is_err());
    let cancelled = p.clone().cancelled(d(2023, 5, 1)).unwrap();
    assert!(cancelled.clone().cancelled_short_rate(d(2023, 6, 1), &rate).is_err());
    assert!(cancelled.cancelled(d(2023, 6, 1)).is_err());
    let short = p.clone().cancelled_short_rate(d(2023, 5, 1), &rate).unwrap();
    assert_eq!(short.short_rate(), Some(&rate));
    assert!(short.clone().cancelled_short_rate(d(2023, 6, 1), &rate).is_err());
    assert!(short.cancelled(d(2023, 6, 1)).is_err());
    // Tables.
    for knots in [
        vec![(0.0, 0.1)],
        vec![(0.1, 0.2), (1.0, 1.0)],
        vec![(0.0, 0.1), (0.9, 0.95)],
        vec![(0.0, 0.1), (0.5, 0.6), (0.5, 0.7), (1.0, 1.0)],
        vec![(0.0, 0.5), (0.5, 0.4), (1.0, 1.0)],
        vec![(0.0, 0.1), (0.5, 0.3), (1.0, 1.0)],
        vec![(0.0, f64::NAN), (1.0, 1.0)],
        vec![(0.0, -0.1), (1.0, 1.0)],
        vec![(0.0, 0.1), (1.0, 1.1)],
    ] {
        assert!(ShortRateTable::new(knots.clone()).is_err(), "{knots:?}");
    }
    assert!(ShortRate::Penalty(0.1).retained_share(f64::NAN).is_err());
    // Audits.
    for adjustment in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(p.clone().audited(d(2024, 2, 1), adjustment).is_err());
    }
    assert!(p.clone().audited(d(2022, 12, 31), 10.0).is_err());
    assert!(p.audited(d(2023, 1, 1), -10.0).is_ok());
}

#[test]
fn the_half_month_grid_counts_the_elapsed_share_on_its_own_axis() {
    // 1,200 for 2023 cancelled on 1 July: on the half-month grid exactly
    // half the term has run and 600 is unearned pro rata.
    let years = Windows::years(2023, 2024).unwrap();
    let base = Policy::new(d(2023, 1, 1), d(2024, 1, 1), 1200.0).unwrap();
    let table_rate = ShortRate::Table(ShortRateTable::new(vec![(0.0, 0.1), (0.5, 0.6), (1.0, 1.0)]).unwrap());
    // A 10% penalty keeps 60; the table earns 0.6, keeping 120 of 600.
    for (rate, total) in [(ShortRate::Penalty(0.1), 660.0), (table_rate, 720.0)] {
        let policy = base.clone().cancelled_short_rate(d(2023, 7, 1), &rate).unwrap();
        let rows = table(&[policy], &years, PeriodKind::Calendar, EarningMethod::HalfMonth, None);
        assert!(near(rows[0].written, total, 1e-12), "{rate:?}: {}", rows[0].written);
        assert!(near(rows[0].earned, total, 1e-12), "{rate:?}: {}", rows[0].earned);
        assert!(rows[0].unearned.abs() < 1e-9);
    }
}
