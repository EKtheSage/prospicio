//! Earned exposure and premium from policies: what each policy's term
//! puts in a calendar window, or in the window it was written in. See
//! `docs/design/primary-rating.md`.
//!
//! The parallelogram method of [`ratemaking`](crate::ratemaking) assumes
//! policies written evenly over time, because it has only totals. With the
//! policies themselves nothing is assumed: a policy with an amount (an
//! exposure count, or a premium) earns it evenly over its term, and the
//! part earned in a window is the share of the term's days that fall in
//! it.
//!
//! Following Werner and Modlin (*Basic Ratemaking*, chapter 4), a window
//! gets four figures:
//!
//! | Figure | A policy's contribution |
//! |---|---|
//! | written | its whole amount, in the window that holds its effective date |
//! | earned | its amount times the share of its term inside the window |
//! | unearned | at the window's end: the part of a written policy not yet earned |
//! | in force | at the window's end: its amount, if written and not yet expired |
//!
//! "At the window's end" is the close of its last day: a policy that
//! expires the next morning is still in force, and one effective the next
//! morning is not yet written. A valuation date is read the same way, as
//! the close of the day before it.
//!
//! A window is aggregated by calendar period
//! ([`PeriodKind::Calendar`]: what was written, and what was earned, in
//! the window) or by policy period ([`PeriodKind::Policy`]: the policies
//! written in the window, with everything they earn wherever it falls).
//!
//! Dates are days: a term runs from its effective date up to, and not
//! including, its expiration date (the 12:01 a.m. convention), so an
//! annual policy has 365 or 366 days.
//!
//! A policy can change mid-term ([`Policy::endorsed`]: a new full-term
//! amount from a date) and be cancelled ([`Policy::cancelled`]). Each is
//! written when it happens: a change as the difference in full-term
//! amounts for the term still to run, a cancellation as the return of
//! what was not yet earned, on the last day in force. So a calendar
//! period's written amount can be negative, while a policy period holds
//! everything its policies wrote, net.
//!
//! A premium policy can instead be cancelled short rate
//! ([`Policy::cancelled_short_rate`]): the insurer keeps a share of the
//! pro-rata unearned premium ([`ShortRate`]), so the return written on the
//! last day in force is smaller, and the share kept is earned that day.
//! An audit ([`Policy::audited`]) books an adjustment to the premium on
//! its date, written and earned at once: it is never unearned and never in
//! force. Unearned premium still rolls forward as opening plus written
//! less earned.
//!
//! [`EarningMethod`] says how time is counted: by exact days, on the
//! half-month grid the ratemaking exhibits use, or by the "15th of the
//! month" rule (twenty-fourths) for data summarized by month.
//!
//! ```
//! use prospicio_pricing::earned::{Date, EarningMethod, Policy, Windows, earned_exposure};
//! use prospicio_pricing::ratemaking::PeriodKind;
//!
//! // One car-year written on 1 October 2010.
//! let policy = Policy::new(
//!     Date::new(2010, 10, 1).unwrap(),
//!     Date::new(2011, 10, 1).unwrap(),
//!     1.0,
//! )
//! .unwrap();
//! let table = earned_exposure(
//!     &[policy],
//!     &Windows::years(2010, 2011).unwrap(),
//!     PeriodKind::Calendar,
//!     EarningMethod::Daily,
//!     None,
//! )
//! .unwrap();
//! let rows = table.rows();
//! // 92 of its 365 days fall in 2010.
//! assert_eq!(rows[0].written, 1.0);
//! assert!((rows[0].earned - 92.0 / 365.0).abs() < 1e-15);
//! assert!((rows[0].unearned - 273.0 / 365.0).abs() < 1e-15);
//! assert_eq!((rows[0].in_force, rows[1].written, rows[1].in_force), (1.0, 0.0, 0.0));
//! ```

use std::collections::BTreeMap;
use std::fmt;

use prospicio_core::{Error, Result};

use crate::ratemaking::PeriodKind;

/// A calendar date in the proleptic Gregorian calendar, held as a day
/// number, so that dates subtract to days. No time of day and no time
/// zone.
///
/// ```
/// use prospicio_pricing::earned::Date;
///
/// let a = Date::new(2024, 2, 28).unwrap();
/// let b = Date::parse("2024-03-01").unwrap();
/// assert_eq!(b.days_since(a), 2); // 2024 is a leap year
/// assert_eq!(b.to_string(), "2024-03-01");
/// assert!(Date::new(2023, 2, 29).is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Date {
    /// Days since 1970-01-01.
    days: i32,
}

/// The days in `month` of `year`.
fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        _ if is_leap(year) => 29,
        _ => 28,
    }
}

/// The day numbers of 0001-01-01 and 9999-12-31, the first and last dates
/// [`Date::new`] accepts.
const FIRST_DAY: i64 = -719_162;
const LAST_DAY: i64 = 2_932_896;

fn is_leap(year: i32) -> bool {
    year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
}

impl Date {
    /// The date `year`-`month`-`day`. Fails for a month outside 1 to 12, a
    /// day the month does not have, or a year outside 1 to 9999.
    pub fn new(year: i32, month: u8, day: u8) -> Result<Self> {
        if !(1..=9999).contains(&year) {
            return Err(Error::InvalidParameter {
                name: "year",
                value: f64::from(year),
                reason: "must be between 1 and 9999",
            });
        }
        if !(1..=12).contains(&month) {
            return Err(Error::InvalidMonth(month));
        }
        if day == 0 || day > days_in_month(year, month) {
            return Err(Error::InvalidParameter {
                name: "day",
                value: f64::from(day),
                reason: "the month has no such day",
            });
        }
        // Days from the civil date (Hinnant's algorithm), with the year
        // starting in March so that the leap day comes last.
        let y = i64::from(year) - i64::from(month <= 2);
        let era = y.div_euclid(400);
        let year_of_era = y.rem_euclid(400);
        let shifted_month = (i64::from(month) + 9) % 12;
        let day_of_year = (153 * shifted_month + 2) / 5 + i64::from(day) - 1;
        let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
        Ok(Self {
            days: (era * 146_097 + day_of_era - 719_468) as i32,
        })
    }

    /// The date written `YYYY-MM-DD`. Fails on any other form, or on a
    /// date that does not exist.
    pub fn parse(iso: &str) -> Result<Self> {
        let bad = || Error::Data(format!("{iso:?} is not a date of the form YYYY-MM-DD"));
        let bytes = iso.as_bytes();
        if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
            return Err(bad());
        }
        let number = |range: std::ops::Range<usize>| -> Result<u32> {
            let part = &iso[range];
            if part.bytes().all(|b| b.is_ascii_digit()) {
                part.parse().map_err(|_| bad())
            } else {
                Err(bad())
            }
        };
        let (year, month, day) = (number(0..4)?, number(5..7)?, number(8..10)?);
        Self::new(year as i32, month as u8, day as u8).map_err(|_| bad())
    }

    /// The year, month and day.
    pub fn ymd(self) -> (i32, u8, u8) {
        // Hinnant's civil-from-days.
        let z = i64::from(self.days) + 719_468;
        let era = z.div_euclid(146_097);
        let day_of_era = z.rem_euclid(146_097);
        let year_of_era =
            (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
        let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
        let shifted_month = (5 * day_of_year + 2) / 153;
        let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
        let month = if shifted_month < 10 {
            shifted_month + 3
        } else {
            shifted_month - 9
        };
        let year = year_of_era + era * 400 + i64::from(month <= 2);
        (year as i32, month as u8, day as u8)
    }

    /// The days from `earlier` to this date; negative if this date is the
    /// earlier one.
    pub fn days_since(self, earlier: Date) -> i64 {
        i64::from(self.days) - i64::from(earlier.days)
    }

    /// The date as an exact year fraction: 1 July 2011 is `2011 + 181 /
    /// 365`. [`year_fraction`](crate::ratemaking::year_fraction) rounds to
    /// the half month instead, as the ratemaking exhibits do.
    pub fn year_fraction(self) -> f64 {
        let (year, _, _) = self.ymd();
        let start = Date::new(year, 1, 1).expect("the year is in range");
        let length = if is_leap(year) { 366.0 } else { 365.0 };
        f64::from(year) + self.days_since(start) as f64 / length
    }

    /// The date `days` days later, or earlier for a negative number.
    ///
    /// Fails when the result would fall outside 0001-01-01 to 9999-12-31,
    /// the years [`new`](Self::new) accepts.
    ///
    /// ```
    /// use prospicio_pricing::earned::Date;
    ///
    /// let d = Date::new(2024, 2, 28).unwrap();
    /// assert_eq!(d.plus_days(2).unwrap().to_string(), "2024-03-01");
    /// assert!(Date::new(9999, 12, 31).unwrap().plus_days(1).is_err());
    /// ```
    pub fn plus_days(self, days: i64) -> Result<Date> {
        i64::from(self.days)
            .checked_add(days)
            .filter(|d| (FIRST_DAY..=LAST_DAY).contains(d))
            .map(|d| Date { days: d as i32 })
            .ok_or(Error::InvalidParameter {
                name: "days",
                value: days as f64,
                reason: "the date would fall outside 0001-01-01 to 9999-12-31",
            })
    }

    /// The date on the half-month grid of
    /// [`year_fraction`](crate::ratemaking::year_fraction): the first of a
    /// month is its start, the middle half way, the last day the next
    /// month's start.
    fn half_month(self) -> f64 {
        let (year, month, day) = self.ymd();
        crate::ratemaking::year_fraction(year, month, day).expect("a Date is a valid date")
    }

    /// The middle of the date's month, as a year fraction.
    fn mid_month(self) -> f64 {
        let (year, month, _) = self.ymd();
        f64::from(year) + (f64::from(month) - 0.5) / 12.0
    }
}

impl fmt::Display for Date {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (year, month, day) = self.ymd();
        write!(f, "{year:04}-{month:02}-{day:02}")
    }
}

/// A policy: a term and an amount earned evenly over it, with any
/// mid-term changes and a cancellation.
///
/// The amount is whatever is being earned, for the full term: an exposure
/// count (1 for one car-year on an annual policy) or the term's premium.
///
/// ```
/// use prospicio_pricing::earned::{Date, Policy};
///
/// let d = |y, m, day| Date::new(y, m, day).unwrap();
/// // Werner and Modlin's Policy D: 400 for the year from 1 July 2011, changed
/// // on 1 January 2012 to a full-term premium of 800.
/// let policy = Policy::new(d(2011, 7, 1), d(2012, 7, 1), 400.0)
///     .unwrap()
///     .endorsed(d(2012, 1, 1), 800.0)
///     .unwrap();
/// assert_eq!(policy.amount_at(d(2011, 12, 31)), 400.0);
/// assert_eq!(policy.amount_at(d(2012, 1, 1)), 800.0);
/// // The policyholder pays about half of each: 184 and 182 of 366 days.
/// let paid = policy.earned_between(d(2011, 7, 1), d(2012, 7, 1));
/// assert!((paid - (400.0 * 184.0 + 800.0 * 182.0) / 366.0).abs() < 1e-9);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Policy {
    effective: Date,
    expiration: Date,
    amount: f64,
    label: String,
    /// Mid-term changes: the date and the full-term amount from it on, in
    /// date order.
    changes: Vec<(Date, f64)>,
    /// The first day the policy is no longer in force, if cancelled.
    cancellation: Option<Date>,
    /// How much of the pro-rata unearned the insurer keeps at a
    /// cancellation; `None` for a pro-rata one.
    short_rate: Option<ShortRate>,
    /// Audit adjustments: the date each is booked on and its amount, in
    /// date order.
    audits: Vec<(Date, f64)>,
}

/// Short-rate earned shares by the share of the term elapsed, for a
/// cancellation that keeps more than the pro-rata premium: a short-rate
/// table, as a bureau or a company files it.
///
/// The table is a list of knots `(elapsed, earned)`, both shares of the
/// term, read by linear interpolation between knots. The first knot is at
/// `elapsed = 0` and the last at `(1, 1)`; the elapsed shares increase, the
/// earned shares do not decrease, and every earned share is at least its
/// elapsed share (a short rate never earns less than pro rata). A table
/// stated by days, as for an annual policy, divides them by the term's
/// days. No bureau's table is shipped: they are filed and licensed, and
/// the caller supplies one (`docs/design/primary-rating.md`, decision
/// (b)).
///
/// ```
/// use prospicio_pricing::earned::ShortRateTable;
///
/// // A minimum of 10% earned at once, rising to the full premium.
/// let table = ShortRateTable::new(vec![(0.0, 0.1), (0.5, 0.6), (1.0, 1.0)]).unwrap();
/// assert!((table.earned_share(0.25) - 0.35).abs() < 1e-15);
/// assert!(ShortRateTable::new(vec![(0.0, 0.5), (0.5, 0.4), (1.0, 1.0)]).is_err());
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ShortRateTable {
    knots: Vec<(f64, f64)>,
}

impl ShortRateTable {
    /// The table through `knots`, each `(elapsed share, earned share)` of
    /// the term.
    ///
    /// Fails unless there are at least two knots, every share is finite
    /// and in `[0, 1]`, the first elapsed share is 0, the last knot is
    /// `(1, 1)`, the elapsed shares strictly increase, the earned shares
    /// do not decrease, and no earned share is below its elapsed share.
    pub fn new(knots: Vec<(f64, f64)>) -> Result<Self> {
        let bad = |reason: String| Err(Error::Data(format!("a short-rate table {reason}")));
        if knots.len() < 2 {
            return bad("needs at least two knots, from elapsed 0 to (1, 1)".into());
        }
        if let Some(k) = knots.iter().find(|k| {
            !(k.0.is_finite()
                && k.1.is_finite()
                && (0.0..=1.0).contains(&k.0)
                && (0.0..=1.0).contains(&k.1))
        }) {
            return bad(format!("has a knot ({}, {}) outside [0, 1]", k.0, k.1));
        }
        if knots[0].0 != 0.0 {
            return bad(format!("starts at elapsed {}, not 0", knots[0].0));
        }
        if knots[knots.len() - 1] != (1.0, 1.0) {
            let last = knots[knots.len() - 1];
            return bad(format!("ends at ({}, {}), not (1, 1)", last.0, last.1));
        }
        if let Some(w) = knots.windows(2).find(|w| w[1].0 <= w[0].0) {
            return bad(format!(
                "has elapsed shares that do not increase: {} then {}",
                w[0].0, w[1].0
            ));
        }
        if let Some(w) = knots.windows(2).find(|w| w[1].1 < w[0].1) {
            return bad(format!(
                "has earned shares that decrease: {} then {}",
                w[0].1, w[1].1
            ));
        }
        if let Some(k) = knots.iter().find(|k| k.1 < k.0) {
            return bad(format!(
                "earns {} at elapsed {}, less than pro rata",
                k.1, k.0
            ));
        }
        Ok(Self { knots })
    }

    /// The knots, as given.
    pub fn knots(&self) -> &[(f64, f64)] {
        &self.knots
    }

    /// The short-rate earned share of the term when `elapsed` of it has
    /// run, interpolated linearly; `elapsed` is clamped to `[0, 1]`.
    pub fn earned_share(&self, elapsed: f64) -> f64 {
        let t = elapsed.clamp(0.0, 1.0);
        let k = self
            .knots
            .partition_point(|k| k.0 <= t)
            .clamp(1, self.knots.len() - 1);
        let ((x0, y0), (x1, y1)) = (self.knots[k - 1], self.knots[k]);
        y0 + (y1 - y0) * (t - x0) / (x1 - x0)
    }
}

/// How much premium the insurer keeps when a policy is cancelled short
/// rate: [`Policy::cancelled_short_rate`].
///
/// ```
/// use prospicio_pricing::earned::{ShortRate, ShortRateTable};
///
/// // A penalty of 10% of the pro-rata unearned, whenever it is cancelled.
/// assert!((ShortRate::Penalty(0.1).retained_share(0.3).unwrap() - 0.1).abs() < 1e-15);
/// // A table: 40% earned when 25% of the term has run keeps a fifth of the
/// // 75% unearned.
/// let table = ShortRateTable::new(vec![(0.0, 0.1), (0.25, 0.4), (1.0, 1.0)]).unwrap();
/// let kept = ShortRate::Table(table).retained_share(0.25).unwrap();
/// assert!((kept - 0.2).abs() < 1e-15);
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ShortRate {
    /// The share of the pro-rata unearned premium kept as a penalty, in
    /// `[0, 1]`, whenever the policy is cancelled: 0.1 keeps a tenth (the
    /// return is 90% of pro rata), 0 is a pro-rata cancellation, and 1
    /// returns nothing.
    Penalty(f64),
    /// A short-rate table of the earned share by the share of the term
    /// elapsed.
    Table(ShortRateTable),
}

impl ShortRate {
    /// The share of the pro-rata unearned premium the insurer keeps when
    /// `elapsed` of the term has run, in `[0, 1]`. For a table earning `s`
    /// at `elapsed = t`, it is `(s - t) / (1 - t)`, so that the pro-rata
    /// earned share plus what is kept is `s`; at the end of the term
    /// nothing is unearned and it is 0.
    ///
    /// Fails when a penalty is not finite or outside `[0, 1]`, or
    /// `elapsed` is not finite.
    pub fn retained_share(&self, elapsed: f64) -> Result<f64> {
        if !elapsed.is_finite() {
            return Err(Error::InvalidParameter {
                name: "elapsed",
                value: elapsed,
                reason: "must be finite",
            });
        }
        match self {
            Self::Penalty(p) => {
                if p.is_finite() && (0.0..=1.0).contains(p) {
                    Ok(*p)
                } else {
                    Err(Error::InvalidParameter {
                        name: "penalty",
                        value: *p,
                        reason: "must be a share of the unearned premium, in [0, 1]",
                    })
                }
            }
            Self::Table(table) => {
                let t = elapsed.clamp(0.0, 1.0);
                if t >= 1.0 {
                    return Ok(0.0);
                }
                let s = table.earned_share(t).max(t);
                Ok(((s - t) / (1.0 - t)).clamp(0.0, 1.0))
            }
        }
    }
}

/// What a booking records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Booked {
    Inception,
    Change,
    Cancellation,
    Audit,
}

/// A policy's booking: what is written on a date and what of it is
/// earned at once (a short-rate penalty, an audit adjustment).
#[derive(Debug, Clone, Copy)]
struct Booking {
    kind: Booked,
    date: Date,
    written: f64,
    earned: f64,
}

fn check_amount(amount: f64) -> Result<f64> {
    if amount.is_finite() && amount >= 0.0 {
        Ok(amount)
    } else {
        Err(Error::InvalidParameter {
            name: "amount",
            value: amount,
            reason: "must be finite and non-negative",
        })
    }
}

impl Policy {
    /// A policy in force from `effective` up to, and not including,
    /// `expiration`, earning `amount` over that term.
    ///
    /// Fails unless the expiration is after the effective date and the
    /// amount is finite and non-negative.
    pub fn new(effective: Date, expiration: Date, amount: f64) -> Result<Self> {
        if expiration <= effective {
            return Err(Error::Data(format!(
                "a policy effective {effective} cannot expire {expiration}: \
                 the expiration must be later"
            )));
        }
        Ok(Self {
            effective,
            expiration,
            amount: check_amount(amount)?,
            label: String::new(),
            changes: Vec::new(),
            cancellation: None,
            short_rate: None,
            audits: Vec::new(),
        })
    }

    /// The policy with a label (a state, a class, a program): the table
    /// has a set of rows for each label.
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = label.into();
        self
    }

    /// The policy with a mid-term change: from `date` on its full-term
    /// amount is `full_term_amount` (a changed exposure, or the full-term
    /// premium after an endorsement). The change is written on `date`, as
    /// the difference between the new and the old amount for the part of
    /// the term still to run.
    ///
    /// Fails unless `date` is inside the term, after any earlier change
    /// and before any cancellation, and the amount is finite and
    /// non-negative.
    pub fn endorsed(mut self, date: Date, full_term_amount: f64) -> Result<Self> {
        let after = self.changes.last().map_or(self.effective, |c| c.0);
        if date <= after || date >= self.end() {
            return Err(Error::Data(format!(
                "a change on {date} is not after {after} and before {}",
                self.end()
            )));
        }
        self.changes.push((date, check_amount(full_term_amount)?));
        Ok(self)
    }

    /// The policy cancelled: `date` is the first day it is no longer in
    /// force. What was not yet earned is written off on the last day in
    /// force, the day before.
    ///
    /// Fails unless `date` is after the effective date, after any change
    /// and before the expiration, or if the policy is already cancelled.
    pub fn cancelled(self, date: Date) -> Result<Self> {
        self.cancel(date, None)
    }

    /// The policy cancelled short rate: `date` is the first day it is no
    /// longer in force, as for [`cancelled`](Self::cancelled), and the
    /// insurer keeps a share of the pro-rata unearned premium, by
    /// `short_rate` ([`ShortRate::retained_share`] at the share of the term
    /// elapsed by `date`, counted on the earning method's time axis). On
    /// the last day in force the return written is the pro-rata unearned
    /// premium less the share kept, and the share kept is earned that day,
    /// so nothing is unearned from `date` on.
    ///
    /// After an endorsement the share applies to the unearned premium at
    /// the full-term amount then in effect; a table is read at the share of
    /// the whole term elapsed. A penalty of 0 is the pro-rata cancellation,
    /// exactly.
    ///
    /// Fails as [`cancelled`](Self::cancelled) does, and when a penalty is
    /// not finite or outside `[0, 1]`.
    ///
    /// ```
    /// use prospicio_pricing::earned::{Date, Policy, ShortRate};
    ///
    /// let d = |y, m, day| Date::new(y, m, day).unwrap();
    /// // 3,650 for 2023, cancelled on 1 July with a 10% penalty: 184 of 365
    /// // days are unearned, 1,840 pro rata, of which 184 is kept.
    /// let policy = Policy::new(d(2023, 1, 1), d(2024, 1, 1), 3650.0)
    ///     .unwrap()
    ///     .cancelled_short_rate(d(2023, 7, 1), &ShortRate::Penalty(0.1))
    ///     .unwrap();
    /// let earned = policy.earned_between(d(2023, 1, 1), d(2024, 1, 1));
    /// assert!((earned - (1810.0 + 184.0)).abs() < 1e-9);
    /// assert_eq!(policy.unearned_at(d(2023, 7, 1)), 0.0);
    /// ```
    pub fn cancelled_short_rate(self, date: Date, short_rate: &ShortRate) -> Result<Self> {
        short_rate.retained_share(0.0)?;
        self.cancel(date, Some(short_rate.clone()))
    }

    fn cancel(mut self, date: Date, short_rate: Option<ShortRate>) -> Result<Self> {
        if self.cancellation.is_some() {
            return Err(Error::Data("the policy is already cancelled".into()));
        }
        let after = self.changes.last().map_or(self.effective, |c| c.0);
        if date <= after || date >= self.expiration {
            return Err(Error::Data(format!(
                "a cancellation on {date} is not after {after} and before the expiration {}",
                self.expiration
            )));
        }
        self.cancellation = Some(date);
        self.short_rate = short_rate;
        Ok(self)
    }

    /// The policy with an audit adjustment: on `date` the premium changes
    /// by `adjustment` (positive for additional premium, negative for a
    /// return), as a final audit of payroll or sales finds. It is written
    /// and earned on `date` at once, so it is never unearned nor in force:
    /// a calendar period holds it in the window of `date`, and a policy
    /// period in the policy's own window, once `date` is before the
    /// valuation date.
    ///
    /// An audit is usually at or after the expiration or cancellation,
    /// and a policy can have several (interim audits). Since the
    /// adjustment is earned on its date, [`unearned_at`](Self::unearned_at)
    /// never includes it, so `earned_between(a, b)` exceeds
    /// `unearned_at(a) - unearned_at(b)` by the audits in `[a, b)`.
    ///
    /// Fails unless `adjustment` is finite and `date` is on or after the
    /// effective date.
    ///
    /// ```
    /// use prospicio_pricing::earned::{Date, Policy};
    ///
    /// let d = |y, m, day| Date::new(y, m, day).unwrap();
    /// // A deposit premium of 1,000 for 2023, audited at 1,150 in March 2024.
    /// let policy = Policy::new(d(2023, 1, 1), d(2024, 1, 1), 1000.0)
    ///     .unwrap()
    ///     .audited(d(2024, 3, 15), 150.0)
    ///     .unwrap();
    /// assert_eq!(policy.earned_between(d(2024, 1, 1), d(2025, 1, 1)), 150.0);
    /// assert_eq!(policy.unearned_at(d(2024, 1, 1)), 0.0);
    /// ```
    pub fn audited(mut self, date: Date, adjustment: f64) -> Result<Self> {
        if !adjustment.is_finite() {
            return Err(Error::InvalidParameter {
                name: "adjustment",
                value: adjustment,
                reason: "must be finite",
            });
        }
        if date < self.effective {
            return Err(Error::Data(format!(
                "an audit on {date} is before the effective date {}",
                self.effective
            )));
        }
        let at = self.audits.partition_point(|a| a.0 <= date);
        self.audits.insert(at, (date, adjustment));
        Ok(self)
    }

    /// The effective date.
    pub fn effective(&self) -> Date {
        self.effective
    }

    /// The expiration date of the term as written, the first day the
    /// policy would not be in force.
    pub fn expiration(&self) -> Date {
        self.expiration
    }

    /// The cancellation date, the first day not in force, if cancelled.
    pub fn cancellation(&self) -> Option<Date> {
        self.cancellation
    }

    /// The mid-term changes: each date with the full-term amount from it.
    pub fn changes(&self) -> &[(Date, f64)] {
        &self.changes
    }

    /// The short rate of a short-rate cancellation; `None` for a policy
    /// cancelled pro rata or not cancelled.
    pub fn short_rate(&self) -> Option<&ShortRate> {
        self.short_rate.as_ref()
    }

    /// The audit adjustments: each date with its amount, in date order.
    pub fn audits(&self) -> &[(Date, f64)] {
        &self.audits
    }

    /// The full-term amount at inception.
    pub fn amount(&self) -> f64 {
        self.amount
    }

    /// The label; empty unless one was given.
    pub fn label(&self) -> &str {
        &self.label
    }

    /// The term as written, in days.
    pub fn term_days(&self) -> i64 {
        self.expiration.days_since(self.effective)
    }

    /// The first day the policy is not in force: its cancellation, or its
    /// expiration.
    fn end(&self) -> Date {
        self.cancellation.unwrap_or(self.expiration)
    }

    /// The full-term amount in effect on `date`: Werner and Modlin's
    /// in-force amount. Zero when the policy is not in force.
    pub fn amount_at(&self, date: Date) -> f64 {
        if !self.in_force_at(date) {
            return 0.0;
        }
        self.changes
            .iter()
            .rev()
            .find(|c| c.0 <= date)
            .map_or(self.amount, |c| c.1)
    }

    /// Whether the policy is in force on `date`: effective on or before
    /// it, and not yet expired or cancelled.
    pub fn in_force_at(&self, date: Date) -> bool {
        self.effective <= date && date < self.end()
    }

    /// The amount earned between the coordinates `a` and `b` of `method`.
    fn earned_in(&self, method: EarningMethod, a: f64, b: f64) -> f64 {
        let start = method.event(self.effective);
        let term = method.event(self.expiration) - start;
        let end = method.event(self.end());
        if term <= 0.0 {
            // A term shorter than the method's grid is earned at once.
            return if a <= start && start < b {
                self.amount
            } else {
                0.0
            };
        }
        let mut earned = 0.0;
        let mut from = start;
        let mut amount = self.amount;
        let steps = self.changes.iter().map(|c| (method.event(c.0), c.1));
        for (to, next) in steps.chain(std::iter::once((end, 0.0))) {
            let to = to.min(end);
            let overlap = to.min(b) - from.max(a);
            if overlap > 0.0 {
                earned += amount * overlap / term;
            }
            from = to;
            amount = next;
        }
        earned
    }

    /// The amount earned in `[from, to)` by exact days: each day of the
    /// term in the window earns the full-term amount then in effect over
    /// the term's days, and a short-rate penalty or an audit adjustment
    /// booked in the window is earned at once. Zero when they do not
    /// overlap.
    pub fn earned_between(&self, from: Date, to: Date) -> f64 {
        let m = EarningMethod::Daily;
        let at_once: f64 = self
            .transactions(m)
            .iter()
            .filter(|t| from <= t.date && t.date < to)
            .map(|t| t.earned)
            .sum();
        self.earned_in(m, m.bound(from), m.bound(to)) + at_once
    }

    /// The amount still to be earned from `date` on, by exact days: the
    /// pro-rata part not yet earned, and a short-rate penalty kept on a
    /// last day in force on or after `date`. An audit adjustment, earned
    /// on its date, is never in it.
    pub fn unearned_at(&self, date: Date) -> f64 {
        let m = EarningMethod::Daily;
        let kept: f64 = self
            .transactions(m)
            .iter()
            .filter(|t| t.kind == Booked::Cancellation && t.date >= date)
            .map(|t| t.earned)
            .sum();
        self.earned_in(m, m.bound(date), f64::INFINITY) + kept
    }

    /// The bookings: the date each is booked on, the amount written and
    /// the amount earned at once. The whole amount at inception; at a
    /// change, the difference in full-term amounts for the term still to
    /// run; at a cancellation, on the last day in force, the return of
    /// what was not yet earned, less any short-rate penalty, which is
    /// earned that day; at an audit, its adjustment, written and earned.
    fn transactions(&self, method: EarningMethod) -> Vec<Booking> {
        let start = method.event(self.effective);
        let expiry = method.event(self.expiration);
        let term = expiry - start;
        let to_run = |date: Date| {
            if term > 0.0 {
                ((expiry - method.event(date)) / term).clamp(0.0, 1.0)
            } else {
                0.0
            }
        };
        let booked = |kind, date, written, earned| Booking {
            kind,
            date,
            written,
            earned,
        };
        let mut out = vec![booked(Booked::Inception, self.effective, self.amount, 0.0)];
        let mut amount = self.amount;
        for &(date, next) in &self.changes {
            out.push(booked(
                Booked::Change,
                date,
                (next - amount) * to_run(date),
                0.0,
            ));
            amount = next;
        }
        if let Some(date) = self.cancellation {
            // `cancelled` puts the date after the effective date, so the
            // day before is a valid date.
            let last_day = date
                .plus_days(-1)
                .expect("a cancellation falls after the effective date");
            let unearned = amount * to_run(date);
            let share = match &self.short_rate {
                // Checked when the policy was cancelled.
                Some(s) => s.retained_share(1.0 - to_run(date)).unwrap_or(0.0),
                None => 0.0,
            };
            if share > 0.0 {
                let kept = unearned * share;
                out.push(booked(
                    Booked::Cancellation,
                    last_day,
                    kept - unearned,
                    kept,
                ));
            } else {
                out.push(booked(
                    Booked::Cancellation,
                    last_day,
                    -amount * to_run(date),
                    0.0,
                ));
            }
        }
        for &(date, adjustment) in &self.audits {
            out.push(booked(Booked::Audit, date, adjustment, adjustment));
        }
        out
    }

    /// The full-term amount in force at the close of the day before
    /// `end`, on `method`'s grid: how a window ending at `end` sees the
    /// policy. One that expires on `end` is still in force, one effective
    /// on `end` is not yet, and a change on `end` has not yet happened.
    fn in_force_at_close(&self, method: EarningMethod, end: Date) -> f64 {
        let at = method.bound(end);
        if !(method.event(self.effective) < at && at <= method.event(self.end())) {
            return 0.0;
        }
        self.changes
            .iter()
            .rev()
            .find(|c| method.event(c.0) < at)
            .map_or(self.amount, |c| c.1)
    }
}

/// How a policy's amount is earned over its term.
///
/// ```
/// use prospicio_pricing::earned::{Date, EarningMethod, Policy, Windows, earned_exposure};
/// use prospicio_pricing::ratemaking::PeriodKind;
///
/// // An annual policy from 1 October 2010: its share earned in 2010.
/// let d = |y, m, day| Date::new(y, m, day).unwrap();
/// let policy = [Policy::new(d(2010, 10, 1), d(2011, 10, 1), 1.0).unwrap()];
/// let earned_2010 = |method| {
///     let years = Windows::years(2010, 2011).unwrap();
///     earned_exposure(&policy, &years, PeriodKind::Calendar, method, None).unwrap().rows()[0].earned
/// };
/// assert!((earned_2010(EarningMethod::Daily) - 92.0 / 365.0).abs() < 1e-15);
/// assert!((earned_2010(EarningMethod::HalfMonth) - 0.25).abs() < 1e-12); // three months of twelve
/// assert!((earned_2010(EarningMethod::TwentyFourths) - 5.0 / 24.0).abs() < 1e-12); // from 15 October
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum EarningMethod {
    /// Evenly by day, on the exact days of the term.
    #[default]
    Daily,
    /// Evenly by half month, on the grid of
    /// [`year_fraction`](crate::ratemaking::year_fraction): every date is
    /// taken to the nearest start or middle of a month, so a month is a
    /// twelfth of a year whatever its length. Werner and Modlin's exhibits
    /// count this way.
    HalfMonth,
    /// The "15th of the month" rule, for data summarized by month: every
    /// policy date (effective, expiration, change, cancellation) is taken
    /// to the middle of its month, so an annual policy earns 1/24 in the
    /// month it is written, 2/24 in each of the next eleven and 1/24 in
    /// the thirteenth.
    TwentyFourths,
}

impl EarningMethod {
    /// Every name the Python and R front ends accept, with its method, the
    /// canonical name of each first.
    pub const NAMES: &'static [(&'static str, Self)] = &[
        ("daily", Self::Daily),
        ("half_month", Self::HalfMonth),
        ("twenty_fourths", Self::TwentyFourths),
        ("24ths", Self::TwentyFourths),
    ];

    /// The method named `name` ([`NAMES`](Self::NAMES)), or `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::NAMES
            .iter()
            .find(|(n, _)| *n == name)
            .map(|&(_, m)| m)
    }

    /// The canonical name: `"daily"`, `"half_month"` or
    /// `"twenty_fourths"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Daily => "daily",
            Self::HalfMonth => "half_month",
            Self::TwentyFourths => "twenty_fourths",
        }
    }

    /// A policy date (effective, expiration, change, cancellation) on the
    /// method's time axis.
    fn event(self, date: Date) -> f64 {
        match self {
            Self::Daily => f64::from(date.days),
            Self::HalfMonth => date.half_month(),
            Self::TwentyFourths => date.mid_month(),
        }
    }

    /// A window bound or a valuation date on the method's time axis.
    fn bound(self, date: Date) -> f64 {
        match self {
            Self::Daily => f64::from(date.days),
            Self::HalfMonth | Self::TwentyFourths => date.half_month(),
        }
    }
}

/// Consecutive windows `[b_0, b_1), [b_1, b_2), …` between dates.
///
/// ```
/// use prospicio_pricing::earned::{Date, Windows};
///
/// let w = Windows::quarters(2024, 2024).unwrap();
/// assert_eq!(w.len(), 4);
/// assert_eq!(w.bounds()[1], Date::new(2024, 4, 1).unwrap());
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Windows {
    bounds: Vec<Date>,
}

impl Windows {
    /// The windows between consecutive `bounds`. Fails unless there are at
    /// least two, strictly increasing.
    pub fn new(bounds: Vec<Date>) -> Result<Self> {
        if bounds.len() < 2 {
            return Err(Error::Data(
                "a window needs a start and an end: give at least two dates".into(),
            ));
        }
        if let Some(w) = bounds.windows(2).find(|w| w[1] <= w[0]) {
            return Err(Error::Data(format!(
                "the window bounds must increase: {} is not after {}",
                w[1], w[0]
            )));
        }
        Ok(Self { bounds })
    }

    /// One window per `months` months, from 1 January of `first_year`
    /// through 31 December of `last_year`.
    fn every(first_year: i32, last_year: i32, months: u8) -> Result<Self> {
        if last_year < first_year {
            return Err(Error::Data(format!(
                "the last year {last_year} is before the first year {first_year}"
            )));
        }
        let mut bounds = Vec::new();
        for year in first_year..=last_year {
            for month in (1..=12).step_by(usize::from(months)) {
                bounds.push(Date::new(year, month, 1)?);
            }
        }
        bounds.push(Date::new(last_year + 1, 1, 1)?);
        Self::new(bounds)
    }

    /// Calendar years `first_year` to `last_year`, both included.
    pub fn years(first_year: i32, last_year: i32) -> Result<Self> {
        Self::every(first_year, last_year, 12)
    }

    /// Calendar quarters of the years `first_year` to `last_year`.
    pub fn quarters(first_year: i32, last_year: i32) -> Result<Self> {
        Self::every(first_year, last_year, 3)
    }

    /// Calendar months of the years `first_year` to `last_year`.
    pub fn months(first_year: i32, last_year: i32) -> Result<Self> {
        Self::every(first_year, last_year, 1)
    }

    /// Calendar windows by the name of their length: `"year"`,
    /// `"quarter"` or `"month"`, for the years `first_year` to
    /// `last_year`.
    pub fn calendar(by: &str, first_year: i32, last_year: i32) -> Result<Self> {
        match by {
            "year" => Self::years(first_year, last_year),
            "quarter" => Self::quarters(first_year, last_year),
            "month" => Self::months(first_year, last_year),
            other => Err(Error::Data(format!(
                "unknown window length {other:?}: use \"year\", \"quarter\" or \"month\""
            ))),
        }
    }

    /// The dates the windows lie between, one more than there are windows.
    pub fn bounds(&self) -> &[Date] {
        &self.bounds
    }

    /// The number of windows.
    pub fn len(&self) -> usize {
        self.bounds.len() - 1
    }

    /// Whether there is no window; never, since a `Windows` has at least
    /// one.
    pub fn is_empty(&self) -> bool {
        false
    }
}

/// The amount in force on `date`: the sum of the full-term amounts, as
/// they stand on that date, of the policies with an effective date on or
/// before it and an expiration or cancellation after it
/// (Werner and Modlin's in-force exposure as of a date, a snapshot with no
/// regard to how long each policy runs).
///
/// A window's `in_force` in an [`EarnedTable`] is this on the window's
/// last day.
///
/// ```
/// use prospicio_pricing::earned::{Date, Policy, in_force};
///
/// let d = |y, m, day| Date::new(y, m, day).unwrap();
/// let policies = [
///     Policy::new(d(2010, 10, 1), d(2011, 10, 1), 1.0).unwrap(),
///     Policy::new(d(2011, 1, 1), d(2012, 1, 1), 1.0).unwrap(),
/// ];
/// assert_eq!(in_force(&policies, d(2011, 1, 1)), 2.0);
/// assert_eq!(in_force(&policies, d(2011, 10, 1)), 1.0); // the first has expired
/// ```
pub fn in_force(policies: &[Policy], date: Date) -> f64 {
    policies.iter().map(|p| p.amount_at(date)).sum()
}

/// Policies from columns, one entry a policy: the form a table of
/// policies arrives in, and the one the Python and R front ends pass.
///
/// `labels` and `cancellations` are empty, or one entry a policy (`None`
/// for a policy not cancelled). `changes` holds mid-term changes in any
/// order, each the index of its policy, its date and the full-term amount
/// from that date.
///
/// Fails when the columns differ in length, a change names a policy that
/// is not there, or a policy, a change or a cancellation is not valid
/// ([`Policy::new`], [`Policy::endorsed`], [`Policy::cancelled`]); the
/// message names the policy by its position, from 1.
///
/// ```
/// use prospicio_pricing::earned::{Date, policies_from_columns};
///
/// let d = |y, m, day| Date::new(y, m, day).unwrap();
/// let policies = policies_from_columns(
///     &[d(2011, 7, 1), d(2011, 10, 1)],
///     &[d(2012, 7, 1), d(2012, 10, 1)],
///     &[400.0, 350.0],
///     &[],
///     &[(0, d(2012, 1, 1), 800.0)],
///     &[None, Some(d(2012, 4, 1))],
/// )
/// .unwrap();
/// assert_eq!(policies[0].amount_at(d(2012, 2, 1)), 800.0);
/// assert_eq!(policies[1].cancellation(), Some(d(2012, 4, 1)));
/// ```
pub fn policies_from_columns(
    effective: &[Date],
    expiration: &[Date],
    amount: &[f64],
    labels: &[String],
    changes: &[(usize, Date, f64)],
    cancellations: &[Option<Date>],
) -> Result<Vec<Policy>> {
    let n = effective.len();
    let same = |name: &str, len: usize, optional: bool| {
        if len == n || (optional && len == 0) {
            Ok(())
        } else {
            Err(Error::Data(format!(
                "{name} has {len} entries for {n} policies"
            )))
        }
    };
    same("expiration", expiration.len(), false)?;
    same("amount", amount.len(), false)?;
    same("label", labels.len(), true)?;
    same("cancellation", cancellations.len(), true)?;
    if let Some(bad) = changes.iter().find(|c| c.0 >= n) {
        return Err(Error::Data(format!(
            "a change names policy {}, and there are {n}",
            bad.0 + 1
        )));
    }
    let named = |k: usize, e: Error| Error::Data(format!("policy {}: {e}", k + 1));
    let mut sorted = changes.to_vec();
    sorted.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    (0..n)
        .map(|k| {
            let mut policy =
                Policy::new(effective[k], expiration[k], amount[k]).map_err(|e| named(k, e))?;
            if let Some(label) = labels.get(k) {
                policy = policy.with_label(label.clone());
            }
            for change in sorted.iter().filter(|c| c.0 == k) {
                policy = policy
                    .endorsed(change.1, change.2)
                    .map_err(|e| named(k, e))?;
            }
            if let Some(Some(date)) = cancellations.get(k) {
                policy = policy.cancelled(*date).map_err(|e| named(k, e))?;
            }
            Ok(policy)
        })
        .collect()
}

/// One window's figures for one label: [`EarnedTable::rows`].
#[derive(Debug, Clone, PartialEq)]
pub struct EarnedRow {
    /// The policies' label; empty when none was given.
    pub label: String,
    /// The window's first day.
    pub from: Date,
    /// The day after the window's last.
    pub to: Date,
    /// The amount written: the policies effective in the window.
    pub written: f64,
    /// The amount earned: in the window for a calendar period, and by the
    /// window's policies, up to the valuation date, for a policy period.
    pub earned: f64,
    /// The amount written and not yet earned: at the window's end for a
    /// calendar period, at the valuation date for a policy period.
    pub unearned: f64,
    /// The amount in force: at the window's end for a calendar period, at
    /// the valuation date for a policy period.
    pub in_force: f64,
}

/// Written, earned, unearned and in-force amounts by window and label:
/// [`earned_exposure`].
#[derive(Debug, Clone, PartialEq)]
pub struct EarnedTable {
    kind: PeriodKind,
    rows: Vec<EarnedRow>,
}

impl EarnedTable {
    /// Whether the windows are calendar periods or policy periods.
    pub fn kind(&self) -> PeriodKind {
        self.kind
    }

    /// The rows: the labels in order, and for each the windows in order.
    pub fn rows(&self) -> &[EarnedRow] {
        &self.rows
    }

    /// The rows of one label.
    pub fn label(&self, label: &str) -> Vec<&EarnedRow> {
        self.rows.iter().filter(|r| r.label == label).collect()
    }
}

/// Written, earned, unearned and in-force amounts of `policies` in each
/// window, for each label.
///
/// With [`PeriodKind::Calendar`] a window holds what happened in it: the
/// amounts written by policies effective in it, the amounts earned on its
/// days by any policy, and the unearned and in-force amounts at its end.
///
/// With [`PeriodKind::Policy`] a window holds the policies effective in
/// it, with all they earn, wherever it falls: at ultimate the earned
/// amount is the written one. Give `valuation` to see the policy periods
/// as of a date: earned stops there, and the unearned and in-force
/// amounts are at that date.
///
/// `valuation` also cuts a calendar table off: nothing is written or
/// earned from that date on.
///
/// A policy effective before the first window or after the last is not
/// written in any window, though a calendar window still gets what it
/// earns there.
///
/// ```
/// use prospicio_pricing::earned::{Date, EarningMethod, Policy, Windows, earned_exposure};
/// use prospicio_pricing::ratemaking::PeriodKind;
///
/// let d = |y, m, day| Date::new(y, m, day).unwrap();
/// // Two annual policies of 1,200 premium, written 1 July 2023 and 1 April 2024.
/// let policies = [
///     Policy::new(d(2023, 7, 1), d(2024, 7, 1), 1200.0).unwrap(),
///     Policy::new(d(2024, 4, 1), d(2025, 4, 1), 1200.0).unwrap(),
/// ];
/// let years = Windows::years(2023, 2025).unwrap();
/// let by_policy_year =
///     earned_exposure(&policies, &years, PeriodKind::Policy, EarningMethod::Daily, None).unwrap();
/// // At ultimate a policy year has earned all it wrote.
/// assert_eq!(by_policy_year.rows()[1].written, 1200.0);
/// assert!((by_policy_year.rows()[1].earned - 1200.0).abs() < 1e-12);
/// ```
pub fn earned_exposure(
    policies: &[Policy],
    windows: &Windows,
    kind: PeriodKind,
    method: EarningMethod,
    valuation: Option<Date>,
) -> Result<EarnedTable> {
    let bounds = windows.bounds();
    let n = windows.len();
    if let Some(v) = valuation
        && v <= bounds[0]
    {
        return Err(Error::Data(format!(
            "the valuation date {v} is not after the first window's start {}",
            bounds[0]
        )));
    }
    // The window that holds a date.
    let window_of = |date: Date| match bounds.partition_point(|b| *b <= date) {
        0 => None,
        k if k > n => None,
        k => Some(k - 1),
    };
    // Per label: written, earned, unearned and in force, by window.
    let mut by_label: BTreeMap<&str, Vec<[f64; 4]>> = BTreeMap::new();
    for policy in policies {
        // Not yet written at the valuation date: not in the table.
        if valuation.is_some_and(|v| policy.effective >= v) {
            continue;
        }
        let cells = by_label
            .entry(policy.label.as_str())
            .or_insert_with(|| vec![[0.0; 4]; n]);
        // What has been booked by the valuation date.
        let transactions: Vec<Booking> = policy
            .transactions(method)
            .into_iter()
            .filter(|t| valuation.is_none_or(|v| t.date < v))
            .collect();
        match kind {
            PeriodKind::Calendar => {
                for t in &transactions {
                    if let Some(k) = window_of(t.date) {
                        cells[k][0] += t.written;
                    }
                }
                for (k, cell) in cells.iter_mut().enumerate() {
                    let (from, to) = (bounds[k], bounds[k + 1]);
                    // A window cut by the valuation date ends there.
                    let end = valuation.map_or(to, |v| v.min(to));
                    if end <= from {
                        continue;
                    }
                    let (a, b) = (method.bound(from), method.bound(end));
                    // What is earned at once (a short-rate penalty, an
                    // audit) falls in the window of the day it is booked.
                    let at_once: f64 = transactions
                        .iter()
                        .filter(|t| from <= t.date && t.date < end)
                        .map(|t| t.earned)
                        .sum();
                    cell[1] += policy.earned_in(method, a, b) + at_once;
                    // Written by the window's end, less earned by then; what
                    // is earned at once nets out booking by booking.
                    let pending: f64 = transactions
                        .iter()
                        .filter(|t| t.date < end)
                        .map(|t| t.written - t.earned)
                        .sum();
                    cell[2] += pending - policy.earned_in(method, f64::NEG_INFINITY, b);
                    cell[3] += policy.in_force_at_close(method, end);
                }
            }
            PeriodKind::Policy => {
                // Everything a policy writes is booked in its own period.
                let Some(k) = window_of(policy.effective) else {
                    continue;
                };
                let cell = &mut cells[k];
                let written: f64 = transactions.iter().map(|t| t.written).sum();
                cell[0] += written;
                match valuation {
                    None => cell[1] += written,
                    Some(v) => {
                        let at_once: f64 = transactions.iter().map(|t| t.earned).sum();
                        let pending: f64 = transactions.iter().map(|t| t.written - t.earned).sum();
                        let pro_rata = policy.earned_in(method, f64::NEG_INFINITY, method.bound(v));
                        cell[1] += pro_rata + at_once;
                        cell[2] += pending - pro_rata;
                        cell[3] += policy.in_force_at_close(method, v);
                    }
                }
            }
        }
    }
    let rows = by_label
        .into_iter()
        .flat_map(|(label, cells)| {
            cells.into_iter().enumerate().map(move |(k, c)| EarnedRow {
                label: label.to_string(),
                from: bounds[k],
                to: bounds[k + 1],
                written: c[0],
                earned: c[1],
                unearned: c[2],
                in_force: c[3],
            })
        })
        .collect();
    Ok(EarnedTable { kind, rows })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(year: i32, month: u8, day: u8) -> Date {
        Date::new(year, month, day).unwrap()
    }

    #[test]
    fn dates_count_days_and_round_trip() {
        assert_eq!(d(1970, 1, 1).days_since(d(1969, 12, 31)), 1);
        assert_eq!(d(2000, 3, 1).days_since(d(2000, 2, 28)), 2); // 2000 is a leap year
        assert_eq!(d(1900, 3, 1).days_since(d(1900, 2, 28)), 1); // 1900 is not
        assert_eq!(d(2025, 1, 1).days_since(d(2024, 1, 1)), 366);
        assert_eq!(d(2024, 1, 1).days_since(d(2025, 1, 1)), -366);
        // Every day of four centuries comes back as itself, one day apart.
        let mut previous = d(1899, 12, 31);
        for year in [1900, 1999, 2000, 2023, 2024, 2100] {
            for month in 1..=12 {
                for day in 1..=days_in_month(year, month) {
                    let date = d(year, month, day);
                    assert_eq!(date.ymd(), (year, month, day));
                    assert_eq!(Date::parse(&date.to_string()).unwrap(), date);
                    if (year, month, day) != (1900, 1, 1) && month == 1 && day == 1 {
                        previous = d(year - 1, 12, 31);
                    }
                    assert_eq!(date.days_since(previous), 1, "{date}");
                    previous = date;
                }
            }
        }
        assert!(d(2011, 7, 1) > d(2011, 6, 30));
    }

    #[test]
    fn bad_dates_are_refused() {
        assert!(Date::new(2023, 2, 29).is_err() && Date::new(2024, 2, 29).is_ok());
        assert!(Date::new(2023, 13, 1).is_err() && Date::new(2023, 0, 1).is_err());
        assert!(Date::new(2023, 4, 31).is_err() && Date::new(2023, 4, 0).is_err());
        assert!(Date::new(0, 1, 1).is_err() && Date::new(10_000, 1, 1).is_err());
        for bad in [
            "2023-2-29",
            "2023/01/01",
            "20230101",
            "2023-02-30",
            "2023-1x-01",
            "",
            "+023-01-01",
        ] {
            assert!(Date::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn year_fractions_are_exact() {
        assert_eq!(d(2011, 1, 1).year_fraction(), 2011.0);
        assert!((d(2011, 7, 1).year_fraction() - (2011.0 + 181.0 / 365.0)).abs() < 1e-12);
        assert!((d(2012, 12, 31).year_fraction() - (2012.0 + 365.0 / 366.0)).abs() < 1e-12);
    }

    /// Six annual policies of one exposure each, written a quarter apart
    /// from 1 October 2010: Werner and Modlin's chapter 4 (Table 4.7).
    fn six_policies() -> Vec<Policy> {
        [
            (2010, 10),
            (2011, 1),
            (2011, 4),
            (2011, 7),
            (2011, 10),
            (2012, 1),
        ]
        .into_iter()
        .map(|(year, month)| Policy::new(d(year, month, 1), d(year + 1, month, 1), 1.0).unwrap())
        .collect()
    }

    #[test]
    fn calendar_years_of_six_quarterly_policies() {
        let table = earned_exposure(
            &six_policies(),
            &Windows::years(2010, 2013).unwrap(),
            PeriodKind::Calendar,
            EarningMethod::Daily,
            None,
        )
        .unwrap();
        assert_eq!(table.kind(), PeriodKind::Calendar);
        let rows = table.rows();
        assert_eq!(rows.len(), 4);
        let written: Vec<f64> = rows.iter().map(|r| r.written).collect();
        assert_eq!(written, [1.0, 4.0, 1.0, 0.0]);
        // Exact days: 2010 has the last 92 days of the first policy's 365.
        let exact = [
            92.0 / 365.0,
            273.0 / 365.0 + 1.0 + 275.0 / 366.0 + 184.0 / 366.0 + 92.0 / 366.0,
            91.0 / 366.0 + 182.0 / 366.0 + 274.0 / 366.0 + 1.0,
            0.0,
        ];
        // Counting months instead, a quarter of a policy a quarter: a day
        // count is within a day or two in the year of that.
        let by_month = [0.25, 3.25, 2.5, 0.0];
        for (k, row) in rows.iter().enumerate() {
            assert!(
                (row.earned - exact[k]).abs() < 1e-12,
                "year {k}: {}",
                row.earned
            );
            assert!(
                (row.earned - by_month[k]).abs() < 6e-3,
                "year {k}: {}",
                row.earned
            );
        }
        // In force at the close of each year: the first policy; the four
        // written in 2011 (the one of 1 January 2011 expires the next
        // morning); the one written on 1 January 2012; none.
        let in_force: Vec<f64> = rows.iter().map(|r| r.in_force).collect();
        assert_eq!(in_force, [1.0, 4.0, 1.0, 0.0]);
        // Unearned at the end of 2010: 273 of the first policy's 365 days.
        assert!((rows[0].unearned - 273.0 / 365.0).abs() < 1e-15);
        // Everything written is earned in the end.
        let earned: f64 = rows.iter().map(|r| r.earned).sum();
        assert!((earned - 6.0).abs() < 1e-12);
        // Unearned rolls forward: opening + written − earned = closing.
        let mut unearned = 0.0;
        for row in rows {
            unearned += row.written - row.earned;
            assert!((row.unearned - unearned).abs() < 1e-12);
        }
    }

    #[test]
    fn policy_years_at_ultimate_and_at_a_valuation_date() {
        let years = Windows::years(2010, 2012).unwrap();
        let ultimate = earned_exposure(
            &six_policies(),
            &years,
            PeriodKind::Policy,
            EarningMethod::Daily,
            None,
        )
        .unwrap();
        for (row, written) in ultimate.rows().iter().zip([1.0, 4.0, 1.0]) {
            assert_eq!((row.written, row.earned), (written, written));
            assert_eq!((row.unearned, row.in_force), (0.0, 0.0));
        }
        // As of 1 January 2012: policy year 2011's four policies have
        // earned 365, 275, 184 and 92 days.
        let at = earned_exposure(
            &six_policies(),
            &years,
            PeriodKind::Policy,
            EarningMethod::Daily,
            Some(d(2012, 1, 1)),
        )
        .unwrap();
        let rows = at.rows();
        assert_eq!(
            (rows[0].earned, rows[0].unearned, rows[0].in_force),
            (1.0, 0.0, 0.0)
        );
        let earned_2011 = 1.0 + 275.0 / 366.0 + 184.0 / 366.0 + 92.0 / 366.0;
        assert!((rows[1].earned - earned_2011).abs() < 1e-12);
        assert!((rows[1].earned + rows[1].unearned - 4.0).abs() < 1e-12);
        // The policy of 1 January 2011 expires on the valuation date and
        // is still in force at the close of the day before.
        assert_eq!(rows[1].in_force, 4.0);
        // The policy written on the valuation date is not yet in the table.
        assert_eq!((rows[2].written, rows[2].earned), (0.0, 0.0));
    }

    #[test]
    fn a_valuation_date_cuts_a_calendar_table_off() {
        let rows_at = |valuation| {
            earned_exposure(
                &six_policies(),
                &Windows::years(2010, 2012).unwrap(),
                PeriodKind::Calendar,
                EarningMethod::Daily,
                valuation,
            )
            .unwrap()
            .rows()
            .to_vec()
        };
        let (full, cut) = (rows_at(None), rows_at(Some(d(2011, 7, 1))));
        assert_eq!(cut[0], full[0]);
        // Half of 2011: two policies written, the one of 1 July itself not.
        assert_eq!(cut[1].written, 2.0);
        let half = 181.0 / 365.0 + 181.0 / 365.0 + 91.0 / 366.0;
        assert!((cut[1].earned - half).abs() < 1e-12);
        assert_eq!(cut[1].in_force, 3.0);
        assert_eq!(
            (cut[2].written, cut[2].earned, cut[2].in_force),
            (0.0, 0.0, 0.0)
        );
        assert!(
            earned_exposure(
                &six_policies(),
                &Windows::years(2010, 2012).unwrap(),
                PeriodKind::Calendar,
                EarningMethod::Daily,
                Some(d(2010, 1, 1)),
            )
            .is_err()
        );
    }

    #[test]
    fn labels_split_the_table_and_short_terms_earn_on_their_own_days() {
        // A six-month policy of 600 and a two-year policy of 2,400.
        let policies = [
            Policy::new(d(2024, 3, 1), d(2024, 9, 1), 600.0)
                .unwrap()
                .with_label("b"),
            Policy::new(d(2023, 1, 1), d(2025, 1, 1), 2_400.0)
                .unwrap()
                .with_label("a"),
        ];
        let table = earned_exposure(
            &policies,
            &Windows::quarters(2024, 2024).unwrap(),
            PeriodKind::Calendar,
            EarningMethod::Daily,
            None,
        )
        .unwrap();
        assert_eq!(table.rows().len(), 8);
        let (a, b) = (table.label("a"), table.label("b"));
        assert_eq!(
            (a.len(), b.len(), table.rows()[0].label.as_str()),
            (4, 4, "a")
        );
        // The two-year policy: 731 days, written before the first window.
        assert!(a.iter().all(|r| r.written == 0.0));
        assert!((a[0].earned - 2_400.0 * 91.0 / 731.0).abs() < 1e-9);
        // It expires on 1 January 2025, so it is in force through the year.
        assert_eq!((a[2].in_force, a[3].in_force), (2_400.0, 2_400.0));
        // The six-month policy: 184 days, 31 of them in the first quarter.
        assert_eq!(b[0].written, 600.0);
        assert!((b[0].earned - 600.0 * 31.0 / 184.0).abs() < 1e-9);
        assert!((b[1].earned - 600.0 * 91.0 / 184.0).abs() < 1e-9);
        assert!((b[2].earned - 600.0 * 62.0 / 184.0).abs() < 1e-9);
        assert_eq!(
            (b[3].earned, b[2].in_force, b[1].in_force),
            (0.0, 0.0, 600.0)
        );
        assert!(table.label("c").is_empty());
    }

    #[test]
    fn policies_outside_the_windows() {
        // Written before the windows: earned in them, written in none.
        // Written after them: nothing.
        let policies = [
            Policy::new(d(2019, 7, 1), d(2020, 7, 1), 1.0).unwrap(),
            Policy::new(d(2022, 1, 1), d(2023, 1, 1), 1.0).unwrap(),
        ];
        let years = Windows::years(2020, 2021).unwrap();
        let calendar = earned_exposure(
            &policies,
            &years,
            PeriodKind::Calendar,
            EarningMethod::Daily,
            None,
        )
        .unwrap();
        let rows = calendar.rows();
        assert_eq!((rows[0].written, rows[1].written), (0.0, 0.0));
        assert!((rows[0].earned - 182.0 / 366.0).abs() < 1e-15 && rows[1].earned == 0.0);
        let policy = earned_exposure(
            &policies,
            &years,
            PeriodKind::Policy,
            EarningMethod::Daily,
            None,
        )
        .unwrap();
        assert!(
            policy
                .rows()
                .iter()
                .all(|r| r.written == 0.0 && r.earned == 0.0)
        );
        // No policies: no rows.
        assert!(
            earned_exposure(&[], &years, PeriodKind::Policy, EarningMethod::Daily, None)
                .unwrap()
                .rows()
                .is_empty()
        );
    }

    #[test]
    fn bad_policies_and_windows_are_refused() {
        assert!(Policy::new(d(2024, 1, 1), d(2024, 1, 1), 1.0).is_err());
        assert!(Policy::new(d(2024, 1, 2), d(2024, 1, 1), 1.0).is_err());
        assert!(Policy::new(d(2024, 1, 1), d(2025, 1, 1), -1.0).is_err());
        assert!(Policy::new(d(2024, 1, 1), d(2025, 1, 1), f64::NAN).is_err());
        let p = Policy::new(d(2024, 1, 1), d(2024, 1, 2), 5.0).unwrap();
        assert_eq!((p.term_days(), p.amount(), p.label()), (1, 5.0, ""));
        assert_eq!(
            (p.effective(), p.expiration()),
            (d(2024, 1, 1), d(2024, 1, 2))
        );
        assert!(Windows::new(vec![d(2024, 1, 1)]).is_err());
        assert!(Windows::new(vec![d(2024, 1, 1), d(2024, 1, 1)]).is_err());
        assert!(Windows::years(2024, 2023).is_err());
        let months = Windows::months(2023, 2024).unwrap();
        assert_eq!((months.len(), months.is_empty()), (24, false));
        assert_eq!(months.bounds()[24], d(2025, 1, 1));
    }

    #[test]
    fn names_and_columns() {
        for &(name, method) in EarningMethod::NAMES {
            assert_eq!(EarningMethod::from_name(name), Some(method));
            assert_eq!(EarningMethod::from_name(method.name()), Some(method));
        }
        assert_eq!(EarningMethod::from_name("weekly"), None);
        assert_eq!(Windows::calendar("quarter", 2024, 2024).unwrap().len(), 4);
        assert_eq!(Windows::calendar("year", 2023, 2024).unwrap().len(), 2);
        assert_eq!(Windows::calendar("month", 2024, 2024).unwrap().len(), 12);
        assert!(Windows::calendar("week", 2024, 2024).is_err());

        let (eff, exp) = (
            [d(2024, 1, 1), d(2024, 3, 1)],
            [d(2025, 1, 1), d(2025, 3, 1)],
        );
        // Changes in any order; the second policy changed twice and cancelled.
        let policies = policies_from_columns(
            &eff,
            &exp,
            &[100.0, 200.0],
            &["a".to_string(), "b".to_string()],
            &[(1, d(2024, 9, 1), 50.0), (1, d(2024, 6, 1), 300.0)],
            &[None, Some(d(2024, 12, 1))],
        )
        .unwrap();
        assert_eq!((policies[0].label(), policies[1].label()), ("a", "b"));
        assert_eq!(
            policies[1].changes(),
            [(d(2024, 6, 1), 300.0), (d(2024, 9, 1), 50.0)]
        );
        assert_eq!(policies[1].cancellation(), Some(d(2024, 12, 1)));
        assert!(policies[0].changes().is_empty() && policies[0].cancellation().is_none());
        // Columns of other lengths, a change for no policy, and a bad
        // policy named by its position.
        let columns = |amount: &[f64], changes: &[(usize, Date, f64)]| {
            policies_from_columns(&eff, &exp, amount, &[], changes, &[])
        };
        assert!(columns(&[1.0], &[]).is_err());
        assert!(columns(&[1.0, 1.0], &[(2, d(2024, 6, 1), 1.0)]).is_err());
        let message = columns(&[1.0, -1.0], &[]).unwrap_err().to_string();
        assert!(message.contains("policy 2"), "{message}");
        let message = columns(&[1.0, 1.0], &[(0, d(2026, 1, 1), 1.0)])
            .unwrap_err()
            .to_string();
        assert!(message.contains("policy 1"), "{message}");
        assert!(
            policies_from_columns(&eff, &exp, &[1.0, 1.0], &["x".to_string()], &[], &[]).is_err()
        );
    }
}
