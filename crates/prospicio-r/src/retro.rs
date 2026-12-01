//! Aggregate lane: retrospective rating for the R `retro.R` API
//! (`docs/design/primary-rating.md`): the insurance charge and savings
//! (Table M, Table L), the basic premium that balances a plan, and large
//! deductible and dividend plans read from the same table.

use extendr_api::prelude::*;
use extendr_api::{Error, Result};
use prospicio_pricing::retro::{
    DeductiblePlan, DeductibleQuote, DividendPlan, DividendResult, InsuranceCharge, RetroPlan,
};

use crate::distributions::Grid;
use crate::to_r;

/// The table of `aggregate`, a `grid_distribution`'s pointer or a numeric
/// vector of totals; a Table L on `unlimited_expected` unless that is NaN.
fn table_of(aggregate: &Robj, unlimited_expected: f64) -> Result<InsuranceCharge> {
    let table = if let Ok(grid) = <&Grid>::try_from(aggregate) {
        InsuranceCharge::from_severity(grid.inner.clone())
    } else if let Some(losses) = aggregate.as_real_slice() {
        InsuranceCharge::from_sample(losses)
    } else {
        return Err(Error::Other(
            "the aggregate must be a grid_distribution or a numeric vector of losses".into(),
        ));
    }
    .map_err(to_r)?;
    if unlimited_expected.is_nan() {
        Ok(table)
    } else {
        table.table_l(unlimited_expected).map_err(to_r)
    }
}

/// The charge and savings at `entry_ratios` for R's `insurance_charge()`.
#[extendr]
fn insurance_charge_rust(
    aggregate: Robj,
    entry_ratios: &[f64],
    unlimited_expected: f64,
) -> Result<List> {
    let table = table_of(&aggregate, unlimited_expected)?;
    let rows = table.table(entry_ratios);
    Ok(list!(
        entry_ratio = entry_ratios.to_vec(),
        charge = rows.iter().map(|r| r.charge).collect::<Vec<f64>>(),
        savings = rows.iter().map(|r| r.savings).collect::<Vec<f64>>(),
        expected = table.expected(),
        loss_elimination = table.loss_elimination()
    ))
}

/// The balanced plan for R's `retro_balance()`.
#[extendr]
#[allow(clippy::too_many_arguments)]
fn retro_balance_rust(
    aggregate: Robj,
    unlimited_expected: f64,
    expected_loss: f64,
    expense: f64,
    loss_conversion: f64,
    tax_multiplier: f64,
    minimum: f64,
    maximum: f64,
) -> Result<List> {
    let table = table_of(&aggregate, unlimited_expected)?;
    let plan = RetroPlan::new(
        expected_loss,
        expense,
        loss_conversion,
        tax_multiplier,
        minimum,
        maximum,
    )
    .map_err(to_r)?;
    let b = plan.balance(&table).map_err(to_r)?;
    Ok(list!(
        basic = b.basic,
        entry_ratio_minimum = b.entry_ratio_minimum,
        entry_ratio_maximum = b.entry_ratio_maximum,
        net_insurance_charge = b.net_insurance_charge,
        expected_premium = b.expected_premium
    ))
}

/// The expected amounts of a large deductible plan for R's
/// `deductible_quote()`.
#[extendr]
#[allow(clippy::too_many_arguments)]
fn deductible_quote_rust(
    aggregate: Robj,
    unlimited_expected: f64,
    expected_loss: f64,
    aggregate_limit: f64,
    expense: f64,
    loss_conversion: f64,
    tax_multiplier: f64,
    uncollectible: f64,
) -> Result<List> {
    let table = table_of(&aggregate, unlimited_expected)?;
    let plan = DeductiblePlan::new(
        expected_loss,
        aggregate_limit,
        expense,
        loss_conversion,
        tax_multiplier,
    )
    .and_then(|plan| plan.with_uncollectible(uncollectible))
    .map_err(to_r)?;
    let q = plan.quote(&table).map_err(to_r)?;
    Ok(quote_list(q, plan.guaranteed_cost()))
}

fn quote_list(q: DeductibleQuote, guaranteed_cost: f64) -> List {
    list!(
        entry_ratio = q.entry_ratio,
        per_occurrence_excess = q.per_occurrence_excess,
        aggregate_excess = q.aggregate_excess,
        insurer_loss = q.insurer_loss,
        reimbursement = q.reimbursement,
        billed = q.billed,
        uncollectible = q.uncollectible,
        premium = q.premium,
        insured_cost = q.insured_cost,
        guaranteed_cost = guaranteed_cost
    )
}

fn dividend_list(r: DividendResult) -> List {
    list!(
        threshold = r.threshold,
        entry_ratio = r.entry_ratio,
        entry_ratio_cap = r.entry_ratio_cap,
        expected_dividend = r.expected_dividend,
        net_premium = r.net_premium,
        dividend_ratio = r.dividend_ratio
    )
}

/// The expected dividend at a threshold for R's `dividend_evaluate()`.
#[extendr]
#[allow(clippy::too_many_arguments)]
fn dividend_evaluate_rust(
    aggregate: Robj,
    unlimited_expected: f64,
    premium: f64,
    share: f64,
    flat: f64,
    maximum: f64,
    threshold: f64,
) -> Result<List> {
    let table = table_of(&aggregate, unlimited_expected)?;
    let plan = DividendPlan::new(premium, share, flat, maximum).map_err(to_r)?;
    plan.evaluate(&table, threshold)
        .map(dividend_list)
        .map_err(to_r)
}

/// The threshold that leaves a net premium, for R's `dividend_balance()`.
#[extendr]
#[allow(clippy::too_many_arguments)]
fn dividend_balance_rust(
    aggregate: Robj,
    unlimited_expected: f64,
    premium: f64,
    share: f64,
    flat: f64,
    maximum: f64,
    net_premium: f64,
) -> Result<List> {
    let table = table_of(&aggregate, unlimited_expected)?;
    let plan = DividendPlan::new(premium, share, flat, maximum).map_err(to_r)?;
    plan.balance(&table, net_premium)
        .map(dividend_list)
        .map_err(to_r)
}

/// The dividend paid on each of `loss` at a threshold, for R's
/// `dividend_paid()`.
#[extendr]
fn dividend_paid_rust(
    premium: f64,
    share: f64,
    flat: f64,
    maximum: f64,
    threshold: f64,
    loss: &[f64],
) -> Result<Vec<f64>> {
    let plan = DividendPlan::new(premium, share, flat, maximum).map_err(to_r)?;
    if !threshold.is_finite() {
        return Err(Error::Other(format!(
            "threshold must be finite, got {threshold}"
        )));
    }
    if let Some(bad) = loss.iter().find(|l| !l.is_finite()) {
        return Err(Error::Other(format!(
            "every loss must be finite (not NA), got {bad}"
        )));
    }
    Ok(loss.iter().map(|&l| plan.dividend(threshold, l)).collect())
}

extendr_module! {
    mod retro;
    fn insurance_charge_rust;
    fn retro_balance_rust;
    fn deductible_quote_rust;
    fn dividend_evaluate_rust;
    fn dividend_balance_rust;
    fn dividend_paid_rust;
}
