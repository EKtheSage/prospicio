//! Input checks found before 0.5.0: the DFA breach test refuses a
//! required capital that is not finite and a projection whose dimensions
//! overflow, the projection refuses a simulated value that is not finite,
//! and `Date::plus_days` stays within the years `Date::new` accepts.

use prospicio_aggregate::dfa::{Cycle, Line, Projection, RequiredCapital};
use prospicio_pricing::earned::{Date, EarningMethod, Policy, Windows, earned_exposure};
use prospicio_pricing::ratemaking::PeriodKind;

/// Three paths of two years; the surplus starts at 1 and the second path
/// loses 2 in its first year.
fn paths() -> prospicio_aggregate::dfa::ProjectionPaths {
    let losses = vec![0.0, 0.0, 2.0, 0.0, 0.5, 0.5];
    Projection::new(2, 1.0, losses, 3)
        .unwrap()
        .run_without_economy()
        .unwrap()
}

#[test]
fn a_required_capital_that_is_not_finite_is_refused() {
    let paths = paths();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let rules = [
            RequiredCapital::Fixed(bad),
            RequiredCapital::ByYear(vec![0.0, bad]),
            RequiredCapital::PremiumRatio(bad),
            RequiredCapital::ReserveRatio(bad),
        ];
        for rule in rules {
            assert!(paths.breach(2, &rule).is_err(), "{rule:?}");
        }
    }
    // A value past the horizon is checked too: it is part of the rule.
    assert!(
        paths
            .breach(1, &RequiredCapital::ByYear(vec![0.0, f64::NAN]))
            .is_err()
    );
    // Still too few years.
    assert!(paths.breach(2, &RequiredCapital::ByYear(vec![0.0])).is_err());
}

#[test]
fn a_finite_required_capital_still_counts_the_breaches() {
    let paths = paths();
    let breach = paths.breach(2, &RequiredCapital::Fixed(0.0)).unwrap();
    assert!((breach.estimate.probability - 1.0 / 3.0).abs() < 1e-15);
    assert_eq!(breach.shortfall, Some(1.0));
    let none = paths.breach(2, &RequiredCapital::Fixed(-10.0)).unwrap();
    assert_eq!(none.estimate.probability, 0.0);
    assert_eq!(none.shortfall, None);
    let by_year = paths
        .breach(2, &RequiredCapital::ByYear(vec![0.0, 0.0]))
        .unwrap();
    assert_eq!(by_year, breach);
}

#[test]
fn a_rate_adequacy_that_overflows_is_refused() {
    // exp(1000) overflows on every draw. On a zero premium 0 * inf is NaN,
    // which every breach comparison would have counted as solvent; on a
    // positive one the premium and the surplus are infinite.
    let cycle = Cycle::new(1000.0, 0.0, 0.0, 1.0, 1000.0).unwrap();
    for premium in [0.0, 1.0] {
        let err = Projection::new(2, 1.0, vec![0.0; 6], 3)
            .unwrap()
            .with_premiums(vec![premium; 2])
            .with_cycle(cycle, 7)
            .run_without_economy()
            .unwrap_err();
        assert!(err.to_string().contains("not finite"), "{premium}: {err}");
    }
    // A cycle whose adequacy stays finite still projects.
    let calm = Cycle::new(0.0, 0.0, 0.0, 0.1, 0.0).unwrap();
    let paths = Projection::new(2, 1.0, vec![0.0; 6], 3)
        .unwrap()
        .with_premiums(vec![1.0; 2])
        .with_cycle(calm, 7)
        .run_without_economy()
        .unwrap();
    assert!(paths.breach(2, &RequiredCapital::Fixed(0.0)).is_ok());
}

#[test]
fn a_required_capital_ratio_that_overflows_is_refused() {
    // Losses of 2 paid the year after: a reserve of 2 at the first year end.
    let paths = Projection::new(2, 10.0, vec![2.0, 0.0, 2.0, 0.0, 2.0, 0.0], 3)
        .unwrap()
        .with_premiums(vec![2.0; 2])
        .with_payout(vec![0.0, 1.0])
        .run_without_economy()
        .unwrap();
    assert_eq!(paths.value(Line::Premium, 0, 1).unwrap(), 2.0);
    assert_eq!(paths.value(Line::Reserves, 0, 1).unwrap(), 2.0);
    // f64::MAX times 2 is infinite: no path may count as breached with an
    // infinite shortfall.
    for rule in [
        RequiredCapital::PremiumRatio(f64::MAX),
        RequiredCapital::ReserveRatio(f64::MAX),
    ] {
        let err = paths.breach(2, &rule).unwrap_err();
        assert!(err.to_string().contains("not finite"), "{rule:?}: {err}");
    }
    // A large ratio that stays finite still breaches every path.
    let large = paths
        .breach(2, &RequiredCapital::PremiumRatio(1e300))
        .unwrap();
    assert_eq!(large.estimate.probability, 1.0);
    assert!(large.shortfall.is_some_and(f64::is_finite));
}

#[test]
fn projection_dimensions_that_overflow_are_refused() {
    // usize::MAX * 2 wraps to usize::MAX - 1 unchecked; it must not be
    // compared with the losses' length, nor allocated.
    let err = Projection::new(usize::MAX, 0.0, vec![0.0; 2], 2).unwrap_err();
    assert!(err.to_string().contains("capacity"), "{err}");
    assert!(Projection::new(2, 0.0, vec![0.0; 2], usize::MAX).is_err());
}

#[test]
fn plus_days_stays_within_the_years_new_accepts() {
    let first = Date::new(1, 1, 1).unwrap();
    let last = Date::new(9999, 12, 31).unwrap();
    assert_eq!(first.plus_days(0).unwrap(), first);
    assert_eq!(last.plus_days(0).unwrap(), last);
    assert_eq!(first.plus_days(last.days_since(first)).unwrap(), last);
    assert_eq!(last.plus_days(-last.days_since(first)).unwrap(), first);
    assert!(first.plus_days(-1).is_err());
    assert!(last.plus_days(1).is_err());
    assert!(last.plus_days(10).is_err());
    // No wrap through i32 or overflow of i64.
    for days in [i64::MAX, i64::MIN, i64::from(i32::MAX), i64::from(u32::MAX)] {
        assert!(first.plus_days(days).is_err() || days < 0, "{days}");
        assert!(last.plus_days(days).is_err(), "{days}");
        assert!(first.plus_days(-days.saturating_abs()).is_err(), "{days}");
    }
    // Every date it returns is one `new` would make, so the year fraction,
    // which rebuilds the year's first day, does not panic.
    let next = Date::new(9999, 12, 30).unwrap().plus_days(1).unwrap();
    assert_eq!(next, last);
    assert!(next.year_fraction() < 10_000.0);
    let back = Date::new(1, 1, 2).unwrap().plus_days(-1).unwrap();
    assert_eq!(back.to_string(), "0001-01-01");
    assert_eq!(back.year_fraction(), 1.0);
}

#[test]
fn a_cancellation_the_day_after_the_first_date_is_written_off_on_it() {
    // The write-off falls on the day before the cancellation, here the
    // first date a `Date` can hold.
    let effective = Date::new(1, 1, 1).unwrap();
    let policy = Policy::new(effective, Date::new(2, 1, 1).unwrap(), 365.0)
        .unwrap()
        .cancelled(Date::new(1, 1, 2).unwrap())
        .unwrap();
    let windows = Windows::years(1, 1).unwrap();
    let table = earned_exposure(
        &[policy],
        &windows,
        PeriodKind::Calendar,
        EarningMethod::Daily,
        None,
    )
    .unwrap();
    let row = &table.rows()[0];
    assert!((row.written - 1.0).abs() < 1e-9, "{}", row.written);
    assert!((row.earned - 1.0).abs() < 1e-9, "{}", row.earned);
}
