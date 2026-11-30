//! Aggregate lane: earned exposure from policy dates for the R `earned.R`
//! API (`docs/design/primary-rating.md`). Dates cross as `YYYY-MM-DD`
//! strings, an empty string for none.

use extendr_api::prelude::*;
use extendr_api::{Error, Result};
use prospicio_pricing::earned::{
    Date, EarningMethod, Policy, ShortRate, ShortRateTable, Windows, earned_exposure, in_force,
    policies_from_columns,
};
use prospicio_pricing::ratemaking::PeriodKind;

use crate::{to_r, unknown_name, whole};

fn dates(text: &[String]) -> Result<Vec<Date>> {
    text.iter().map(|t| Date::parse(t).map_err(to_r)).collect()
}

fn optional(text: &str) -> Result<Option<Date>> {
    if text.is_empty() {
        Ok(None)
    } else {
        Date::parse(text).map(Some).map_err(to_r)
    }
}

/// Short-rate cancellations and audit adjustments, by policy (counting
/// from 1 for the audits), as R passes them: `penalty` a policy (NaN for
/// none) and `elapsed` and `earned` the knots of a short-rate table a
/// policy (empty for none).
struct Extras<'a> {
    penalty: &'a [f64],
    elapsed: &'a List,
    earned: &'a List,
    audit_policy: &'a [f64],
    audit_date: &'a [String],
    audit_amount: &'a [f64],
}

/// A short-rate table's knots: real or integer, empty (or `NULL`) for none.
fn knots(x: Robj) -> Result<Vec<f64>> {
    if x.is_null() {
        return Ok(Vec::new());
    }
    if let Some(real) = x.as_real_vector() {
        return Ok(real);
    }
    if let Some(int) = x.as_integer_vector() {
        return int
            .into_iter()
            .map(|k| {
                if k == i32::MIN {
                    Err(Error::Other(
                        "a short-rate table's knots must not be NA".into(),
                    ))
                } else {
                    Ok(f64::from(k))
                }
            })
            .collect();
    }
    Err(Error::Other(
        "a short-rate table's knots must be numbers".into(),
    ))
}

fn table_of(elapsed: &[f64], earned: &[f64]) -> Result<ShortRateTable> {
    if elapsed.len() != earned.len() {
        return Err(Error::Other(
            "the table's elapsed and earned knots differ in length".into(),
        ));
    }
    ShortRateTable::new(
        elapsed
            .iter()
            .copied()
            .zip(earned.iter().copied())
            .collect(),
    )
    .map_err(to_r)
}

/// The short rate of each policy, `None` for none.
fn short_rates(extras: &Extras, n: usize) -> Result<Vec<Option<ShortRate>>> {
    let (p, e, g) = (
        extras.penalty.len(),
        extras.elapsed.len(),
        extras.earned.len(),
    );
    if p == 0 && e == 0 && g == 0 {
        return Ok(Vec::new());
    }
    if p != n || e != n || g != n {
        return Err(Error::Other(format!(
            "short_rate has {} entries for {n} policies",
            p.max(e).max(g)
        )));
    }
    extras
        .elapsed
        .values()
        .zip(extras.earned.values())
        .zip(extras.penalty)
        .map(|((elapsed, earned), &penalty)| {
            let (elapsed, earned) = (knots(elapsed)?, knots(earned)?);
            if !elapsed.is_empty() || !earned.is_empty() {
                Ok(Some(ShortRate::Table(table_of(&elapsed, &earned)?)))
            } else if penalty.is_nan() {
                Ok(None)
            } else {
                let rate = ShortRate::Penalty(penalty);
                rate.retained_share(0.0).map_err(to_r)?;
                Ok(Some(rate))
            }
        })
        .collect()
}

/// The policies of the columns R passes; `change_policy` counts from 1.
#[allow(clippy::too_many_arguments)]
fn policies(
    effective: &[String],
    expiration: &[String],
    amount: &[f64],
    label: &[String],
    change_policy: &[f64],
    change_date: &[String],
    change_amount: &[f64],
    cancellation: &[String],
    extras: &Extras,
) -> Result<Vec<Policy>> {
    if change_policy.len() != change_date.len() || change_policy.len() != change_amount.len() {
        return Err(Error::Other(
            "the changes' policy, date and amount columns differ in length".into(),
        ));
    }
    let change_dates = dates(change_date)?;
    let changes = change_policy
        .iter()
        .zip(change_dates)
        .zip(change_amount)
        .map(|((&k, date), &amount)| {
            let k = whole(k, "the changes' policy")? as usize;
            if k == 0 {
                return Err(Error::Other("the changes' policy counts from 1".into()));
            }
            Ok((k - 1, date, amount))
        })
        .collect::<Result<Vec<_>>>()?;
    let cancellation = cancellation
        .iter()
        .map(|c| optional(c))
        .collect::<Result<Vec<_>>>()?;
    let n = effective.len();
    let rates = short_rates(extras, n)?;
    if extras.audit_policy.len() != extras.audit_date.len()
        || extras.audit_policy.len() != extras.audit_amount.len()
    {
        return Err(Error::Other(
            "the audits' policy, date and amount columns differ in length".into(),
        ));
    }
    let audit_dates = dates(extras.audit_date)?;
    let audits = extras
        .audit_policy
        .iter()
        .zip(audit_dates)
        .zip(extras.audit_amount)
        .map(|((&k, date), &amount)| {
            let k = whole(k, "the audits' policy")? as usize;
            if k == 0 || k > n {
                return Err(Error::Other(format!(
                    "an audit names policy {k}, and there are {n}"
                )));
            }
            Ok((k - 1, date, amount))
        })
        .collect::<Result<Vec<_>>>()?;
    // A short-rate cancellation is made after the policies are built
    // without it.
    let mut pro_rata = cancellation.clone();
    let mut short_rated = Vec::new();
    for (k, rate) in rates.iter().enumerate() {
        let Some(rate) = rate else { continue };
        match cancellation.get(k).copied().flatten() {
            Some(date) => {
                short_rated.push((k, date, rate));
                pro_rata[k] = None;
            }
            None => {
                return Err(Error::Other(format!(
                    "policy {}: a short rate needs a cancellation date",
                    k + 1
                )));
            }
        }
    }
    let mut built = policies_from_columns(
        &dates(effective)?,
        &dates(expiration)?,
        amount,
        label,
        &changes,
        &pro_rata,
    )
    .map_err(to_r)?;
    for (k, date, rate) in short_rated {
        built[k] = built[k]
            .clone()
            .cancelled_short_rate(date, rate)
            .map_err(|e| Error::Other(format!("policy {}: {e}", k + 1)))?;
    }
    for (k, date, adjustment) in audits {
        built[k] = built[k]
            .clone()
            .audited(date, adjustment)
            .map_err(|e| Error::Other(format!("policy {}: {e}", k + 1)))?;
    }
    Ok(built)
}

/// The table for R's `earned_exposure()`.
#[extendr]
#[allow(clippy::too_many_arguments)]
fn earned_exposure_rust(
    effective: Vec<String>,
    expiration: Vec<String>,
    amount: &[f64],
    bounds: Vec<String>,
    kind: &str,
    method: &str,
    valuation: &str,
    label: Vec<String>,
    change_policy: &[f64],
    change_date: Vec<String>,
    change_amount: &[f64],
    cancellation: Vec<String>,
    short_rate_penalty: &[f64],
    short_rate_elapsed: List,
    short_rate_earned: List,
    audit_policy: &[f64],
    audit_date: Vec<String>,
    audit_amount: &[f64],
) -> Result<List> {
    let extras = Extras {
        penalty: short_rate_penalty,
        elapsed: &short_rate_elapsed,
        earned: &short_rate_earned,
        audit_policy,
        audit_date: &audit_date,
        audit_amount,
    };
    let kind =
        PeriodKind::from_name(kind).ok_or_else(|| unknown_name("kind", kind, PeriodKind::NAMES))?;
    let method = EarningMethod::from_name(method)
        .ok_or_else(|| unknown_name("method", method, EarningMethod::NAMES))?;
    let policies = policies(
        &effective,
        &expiration,
        amount,
        &label,
        change_policy,
        &change_date,
        change_amount,
        &cancellation,
        &extras,
    )?;
    let windows = Windows::new(dates(&bounds)?).map_err(to_r)?;
    let table =
        earned_exposure(&policies, &windows, kind, method, optional(valuation)?).map_err(to_r)?;
    let rows = table.rows();
    Ok(list!(
        label = rows
            .iter()
            .map(|r| r.label.clone())
            .collect::<Vec<String>>(),
        from = rows
            .iter()
            .map(|r| r.from.to_string())
            .collect::<Vec<String>>(),
        to = rows
            .iter()
            .map(|r| r.to.to_string())
            .collect::<Vec<String>>(),
        written = rows.iter().map(|r| r.written).collect::<Vec<f64>>(),
        earned = rows.iter().map(|r| r.earned).collect::<Vec<f64>>(),
        unearned = rows.iter().map(|r| r.unearned).collect::<Vec<f64>>(),
        in_force = rows.iter().map(|r| r.in_force).collect::<Vec<f64>>()
    ))
}

/// The window bounds for R's `calendar_windows()`, as ISO dates.
#[extendr]
fn calendar_windows_rust(first_year: f64, last_year: f64, by: &str) -> Result<Vec<String>> {
    let (first, last) = (
        whole(first_year, "first_year")?,
        whole(last_year, "last_year")?,
    );
    let windows = Windows::calendar(by, first as i32, last as i32).map_err(to_r)?;
    Ok(windows.bounds().iter().map(Date::to_string).collect())
}

/// The in-force amount on each of `at` for R's `in_force_amount()`.
#[extendr]
#[allow(clippy::too_many_arguments)]
fn in_force_amount_rust(
    effective: Vec<String>,
    expiration: Vec<String>,
    amount: &[f64],
    at: Vec<String>,
    change_policy: &[f64],
    change_date: Vec<String>,
    change_amount: &[f64],
    cancellation: Vec<String>,
) -> Result<Vec<f64>> {
    let none = List::new(0);
    let extras = Extras {
        penalty: &[],
        elapsed: &none,
        earned: &none,
        audit_policy: &[],
        audit_date: &[],
        audit_amount: &[],
    };
    let policies = policies(
        &effective,
        &expiration,
        amount,
        &[],
        change_policy,
        &change_date,
        change_amount,
        &cancellation,
        &extras,
    )?;
    Ok(dates(&at)?
        .into_iter()
        .map(|date| in_force(&policies, date))
        .collect())
}

/// Checks a short-rate table for R's `short_rate_table()`.
#[extendr]
fn short_rate_table_rust(elapsed: &[f64], earned: &[f64]) -> Result<List> {
    let table = table_of(elapsed, earned)?;
    let knots = table.knots();
    Ok(list!(
        elapsed = knots.iter().map(|k| k.0).collect::<Vec<f64>>(),
        earned = knots.iter().map(|k| k.1).collect::<Vec<f64>>()
    ))
}

/// The table's earned share at each of `at`, for R's
/// `short_rate_earned_share()`.
#[extendr]
fn short_rate_earned_share_rust(elapsed: &[f64], earned: &[f64], at: &[f64]) -> Result<Vec<f64>> {
    let table = table_of(elapsed, earned)?;
    Ok(at.iter().map(|&t| table.earned_share(t)).collect())
}

/// The share of the pro-rata unearned premium kept at each of `at`, for
/// R's `short_rate_retained()`: a penalty, or a table when its knots are
/// given.
#[extendr]
fn short_rate_retained_rust(
    penalty: f64,
    elapsed: &[f64],
    earned: &[f64],
    at: &[f64],
) -> Result<Vec<f64>> {
    let rate = if elapsed.is_empty() && earned.is_empty() {
        ShortRate::Penalty(penalty)
    } else {
        ShortRate::Table(table_of(elapsed, earned)?)
    };
    at.iter()
        .map(|&t| rate.retained_share(t).map_err(to_r))
        .collect()
}

extendr_module! {
    mod earned;
    fn short_rate_table_rust;
    fn short_rate_earned_share_rust;
    fn short_rate_retained_rust;
    fn earned_exposure_rust;
    fn calendar_windows_rust;
    fn in_force_amount_rust;
}
