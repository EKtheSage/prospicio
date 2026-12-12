//! A collateralised deal's monthly cash flows (Aggregate lane) over
//! `prospicio_pricing::cashflow` (`docs/design/time-value.md`, decisions
//! 13 to 20), and the deal valued after binding (decision 34).
//! `R/cashflow.R` builds the arguments.

use extendr_api::prelude::*;
use extendr_api::{Error, Result};
use prospicio_pricing::cashflow::{
    ActualState, Adjustment, AdjustmentBase, Base, Buffer, CashflowTerms, Cashflows, Conditioning,
    Dates, FeeBasis, Funding, FundingRule, FundingSource, Interest, InterestBasis, MonthlyPatterns,
    ObligationReference, Operating, PatternDraws, PerformanceFee, PremiumFlow, Requirement, Term,
    Timing, Trace, Valuation, condition_on_paid, deal_ave, option_key,
};
use prospicio_pricing::returns::TieredFee;

use crate::book::BookDeal;
use crate::{row_major, to_r, whole};

fn flow_list(out: &Cashflows) -> List {
    list!(
        flows = row_major(out.flows(), out.months()),
        months = out.months() as i32,
        funded = out.funded().to_vec(),
        opening = out.opening().to_vec(),
        released = out.released().to_vec(),
        distributed = out.distributed().to_vec(),
        fee = out.fee().to_vec(),
        commutation = out.commutation().to_vec(),
        paid_first = out.paid_first()
    )
}

fn bad(what: &str, value: &str, choices: &str) -> Error {
    Error::Other(format!("unknown {what} {value:?}; use {choices}"))
}

fn requirement(bases: &[String], loads: &[f64], floor: f64, limit: &[f64]) -> Result<Requirement> {
    if bases.len() != loads.len() {
        return Err(Error::Other(format!(
            "{} bases for {} loads",
            bases.len(),
            loads.len()
        )));
    }
    let terms = bases
        .iter()
        .zip(loads)
        .map(|(b, &l)| {
            let base =
                Base::from_name(b).ok_or_else(|| crate::unknown_name("base", b, Base::NAMES))?;
            Ok(Term::new(base, l))
        })
        .collect::<Result<_>>()?;
    let r = Requirement::new(terms).with_floor(floor);
    match limit {
        [] => Ok(r),
        [trigger, cap] => Ok(r.with_limit(*trigger, *cap)),
        _ => Err(Error::Other("limit is c(trigger, cap)".into())),
    }
}

/// Months from `R/cashflow.R`'s `cashflow_dates()`: a kind and its values.
fn dates(kind: &str, values: &[f64], name: &str) -> Result<Dates> {
    match (kind, values) {
        ("monthly", _) => Ok(Dates::monthly()),
        ("quarterly", _) => Ok(Dates::quarterly()),
        ("every", [months, first]) => Ok(Dates::Every {
            months: whole(*months, name)? as usize,
            first: whole(*first, name)? as usize,
        }),
        ("months", m) => Ok(Dates::Months(
            m.iter()
                .map(|&x| whole(x, name).map(|v| v as usize))
                .collect::<Result<_>>()?,
        )),
        (other, _) => Err(Error::Other(format!("{name}: unknown dates {other:?}"))),
    }
}

fn conditioning(name: &str) -> Result<Conditioning> {
    match name {
        "bornhuetter-ferguson" => Ok(Conditioning::BornhuetterFerguson),
        "truncation" => Ok(Conditioning::Truncation),
        other => Err(bad(
            "conditioning",
            other,
            "\"bornhuetter-ferguson\" or \"truncation\"",
        )),
    }
}

/// An actual state from `R/cashflow.R`'s `cashflow_valuation()`: the six
/// amounts `c(premium_collected, paid, collateral, funded, released,
/// operating)`, the flows when `has_flows`, and the funding reference
/// (empty for none).
fn actual_state(
    month: f64,
    amounts: &[f64],
    flows: &[f64],
    has_flows: bool,
    reference: &[f64],
) -> Result<ActualState> {
    let [
        premium_collected,
        paid,
        collateral,
        funded,
        released,
        operating,
    ] = amounts
    else {
        return Err(Error::Other("an actual state has six amounts".into()));
    };
    Ok(ActualState {
        month: whole(month, "month")? as usize,
        premium_collected: *premium_collected,
        paid: *paid,
        collateral: *collateral,
        funded: *funded,
        released: *released,
        operating: *operating,
        flows: has_flows.then(|| flows.to_vec()),
        funding_reference: reference.first().copied(),
    })
}

fn patterns(paid: &[f64], n_patterns: f64, index: &[f64]) -> Result<Option<PatternDraws>> {
    if paid.is_empty() {
        if !index.is_empty() {
            return Err(Error::Other("pattern_index needs paid_patterns".into()));
        }
        return Ok(None);
    }
    let k = whole(n_patterns, "the number of paid patterns")? as usize;
    if k == 0 || !paid.len().is_multiple_of(k) {
        return Err(Error::Other(format!(
            "{} paid values do not split into {k} patterns",
            paid.len()
        )));
    }
    let patterns: Vec<Vec<f64>> = paid.chunks(paid.len() / k).map(<[f64]>::to_vec).collect();
    let draws = if index.is_empty() {
        PatternDraws::new(patterns)
    } else {
        let index = index
            .iter()
            .map(|&i| whole(i, "pattern_index").map(|i| i as usize))
            .collect::<Result<Vec<_>>>()?;
        PatternDraws::indexed(patterns, index)
    }
    .map_err(to_r)?;
    Ok(Some(draws))
}

fn trace_list(t: Trace) -> List {
    let error = t.conservation_error();
    list!(
        requirement = t.requirement,
        premium = t.premium,
        adjustment = t.adjustment,
        paid = t.paid,
        funding_investor = t.funding_investor,
        funding_operating = t.funding_operating,
        interest = t.interest,
        collateral_release = t.collateral_release,
        collateral_balance = t.collateral_balance,
        expenses = t.expenses,
        equity_release = t.equity_release,
        operating_balance = t.operating_balance,
        investor = t.investor,
        funding_reference = t.funding_reference,
        opening_balance = t.opening_balance,
        commutation_paid = t.commutation_paid,
        fee = t.fee,
        conservation_error = error
    )
}

/// Each simulation's ultimate loss ratio conditioned on the loss paid to
/// date; `R/cashflow.R`'s `condition_on_paid()` documents the arguments.
#[extendr]
fn cashflow_condition_on_paid(
    u: &[f64],
    premium: f64,
    paid: f64,
    share_paid: f64,
    conditioning: &str,
) -> Result<List> {
    let how = self::conditioning(conditioning)?;
    let c = condition_on_paid(u, premium, paid, share_paid, how).map_err(to_r)?;
    let kept: Vec<f64> = c.kept.iter().map(|&j| j as f64).collect();
    Ok(list!(kept = kept, ultimate = c.ultimate))
}

fn class_slices<'a>(
    names: &'a [String],
    values: &'a [f64],
    kind: &str,
) -> Result<Vec<(&'a str, &'a [f64])>> {
    let k = names.len();
    if k == 0 || values.is_empty() || !values.len().is_multiple_of(k) {
        return Err(Error::Other(format!(
            "{} {kind} values do not split into {k} class patterns",
            values.len()
        )));
    }
    Ok(names
        .iter()
        .map(String::as_str)
        .zip(values.chunks(values.len() / k))
        .collect())
}

/// Weight the written and earned shares by premium. Each schedule
/// is row-major and has its own vector of class labels.
#[allow(clippy::too_many_arguments)]
#[extendr]
fn cashflow_premium_patterns_by_class(
    names: Vec<String>,
    premiums: &[f64],
    written_names: Vec<String>,
    written: &[f64],
    earned_names: Vec<String>,
    earned: &[f64],
    paid: Vec<f64>,
    incremental: bool,
) -> Result<List> {
    if names.len() != premiums.len() {
        return Err(Error::Other(
            "one name per class premium is required".into(),
        ));
    }
    let weights: Vec<_> = names
        .iter()
        .map(String::as_str)
        .zip(premiums.iter().copied())
        .collect();
    let p = MonthlyPatterns::from_classes(
        &weights,
        &class_slices(&written_names, written, "written")?,
        &class_slices(&earned_names, earned, "earned")?,
        paid,
        incremental,
    )
    .map_err(to_r)?;
    Ok(list!(written = p.written, earned = p.earned, paid = p.paid))
}

/// Each simulation's paid pattern from patterns by class (#1344), a row a
/// simulation: `paid` holds the class patterns row-major, a row a class in
/// the order of `names`. `R/cashflow.R`'s `paid_patterns_by_class()`
/// documents the arguments.
#[extendr]
fn cashflow_paid_patterns_by_class(
    losses: Robj,
    dim: &str,
    names: Vec<String>,
    paid: &[f64],
    weights: &[f64],
    incremental: bool,
) -> Result<RMatrix<f64>> {
    let losses = <&crate::distributions::PredictiveDistribution>::try_from(&losses)
        .map_err(|_| Error::Other("losses must be a predictive_distribution".into()))?;
    let classes = class_slices(&names, paid, "paid")?;
    let months = paid.len() / names.len();
    let draws = if incremental {
        PatternDraws::from_classes_incremental(&losses.inner, dim, &classes, weights)
    } else {
        PatternDraws::from_classes(&losses.inner, dim, &classes, weights)
    }
    .map_err(to_r)?;
    let rows: Vec<f64> = (0..draws.len())
        .flat_map(|j| draws.pattern(j).iter().copied())
        .collect();
    Ok(row_major(&rows, months))
}

fn timing(kind: &str, values: &[f64], name: &str) -> Result<Timing> {
    match kind {
        "monthly" => Ok(Timing::Monthly),
        "at-commutation" => Ok(Timing::AtCommutation),
        _ => Ok(Timing::At(dates(kind, values, name)?)),
    }
}

/// A collateralised deal's terms; `R/cashflow.R`'s `cashflow_terms()`
/// documents the arguments.
#[extendr]
pub(crate) struct Cashflow {
    pub(crate) inner: CashflowTerms,
}

#[extendr]
impl Cashflow {
    #[allow(clippy::too_many_arguments)]
    fn new(
        premium: f64,
        commutation_month: f64,
        written: Vec<f64>,
        earned: Vec<f64>,
        paid: Vec<f64>,
        bases: Vec<String>,
        loads: &[f64],
        floor: f64,
        limit: &[f64],
        commutation_bases: Vec<String>,
        commutation_loads: &[f64],
        commutation_floor: f64,
        commutation_limit: &[f64],
        collected_rate: f64,
        deduct_commission: bool,
        lag: f64,
        adjustment_month: &[f64],
        adjustment_rate: &[f64],
        adjustment_less_commission: &[f64],
        adjustment_base: Vec<String>,
        funding_kind: &str,
        funding_values: &[f64],
        funding_rule: &str,
        premium_offset: f64,
        reference: &str,
        funding_source: &str,
        release_kind: &str,
        release_values: &[f64],
        annual_yield: f64,
        interest_basis: &str,
        opening_fixed: f64,
        opening_share: f64,
        expense_rate: f64,
        buffer_months: f64,
        buffer_paid: bool,
        buffer_expenses: bool,
        equity_kind: &str,
        equity_values: &[f64],
        fee_breakpoints: Vec<f64>,
        fee_slopes: Vec<f64>,
        fee_basis: &str,
    ) -> Result<Self> {
        let patterns = MonthlyPatterns::new(written, earned, paid).map_err(to_r)?;
        let mut t = CashflowTerms::new(
            premium,
            whole(commutation_month, "commutation_month")? as usize,
            patterns,
            requirement(&bases, loads, floor, limit)?,
        )
        .map_err(to_r)?;
        t.commutation_requirement = requirement(
            &commutation_bases,
            commutation_loads,
            commutation_floor,
            commutation_limit,
        )?;
        let n = adjustment_month.len();
        if [
            adjustment_rate.len(),
            adjustment_less_commission.len(),
            adjustment_base.len(),
        ]
        .iter()
        .any(|&k| k != n)
        {
            return Err(Error::Other(
                "the adjustments' columns differ in length".into(),
            ));
        }
        let adjustments = (0..n)
            .map(|i| {
                Ok(Adjustment {
                    month: whole(adjustment_month[i], "an adjustment's month")? as usize,
                    written_rate: adjustment_rate[i],
                    less_commission: adjustment_less_commission[i] != 0.0,
                    base: AdjustmentBase::from_name(&adjustment_base[i]).ok_or_else(|| {
                        crate::unknown_name("base", &adjustment_base[i], AdjustmentBase::NAMES)
                    })?,
                })
            })
            .collect::<Result<_>>()?;
        t.premium_flow = PremiumFlow {
            collected_rate,
            deduct_commission,
            lag: whole(lag, "lag")? as usize,
            adjustments,
        };
        let rule = match option_key(funding_rule).as_str() {
            "shortfall" => FundingRule::Shortfall,
            "obligation-increase" => FundingRule::ObligationIncrease {
                premium_offset,
                reference: ObligationReference::from_name(reference).ok_or_else(|| {
                    crate::unknown_name("reference", reference, ObligationReference::NAMES)
                })?,
            },
            _ => {
                return Err(bad(
                    "funding rule",
                    funding_rule,
                    "\"shortfall\" or \"obligation-increase\"",
                ));
            }
        };
        let source = FundingSource::from_name(funding_source).ok_or_else(|| {
            crate::unknown_name("funding source", funding_source, FundingSource::NAMES)
        })?;
        t.funding = Funding {
            dates: dates(funding_kind, funding_values, "funding_dates")?,
            rule,
            source,
        };
        t.collateral_release = timing(release_kind, release_values, "collateral_release")?;
        t.interest = Interest {
            annual_yield,
            basis: InterestBasis::from_name(interest_basis).ok_or_else(|| {
                crate::unknown_name("interest basis", interest_basis, InterestBasis::NAMES)
            })?,
        };
        let fee = if fee_breakpoints.is_empty() && fee_slopes.is_empty() {
            None
        } else {
            Some(PerformanceFee {
                tiers: TieredFee::new(fee_breakpoints, fee_slopes).map_err(to_r)?,
                basis: FeeBasis::from_name(fee_basis)
                    .ok_or_else(|| crate::unknown_name("fee basis", fee_basis, FeeBasis::NAMES))?,
            })
        };
        t.operating = Operating {
            opening_fixed,
            opening_share,
            expense_rate,
            buffer: Buffer {
                months: whole(buffer_months, "buffer_months")? as usize,
                paid: buffer_paid,
                expenses: buffer_expenses,
            },
            release: timing(equity_kind, equity_values, "equity_release")?,
            fee,
        };
        // A trace runs the terms' checks, so a bad rule is reported here.
        t.trace(0.0, 0.0).map_err(to_r)?;
        Ok(Cashflow { inner: t })
    }

    /// Each simulation's flows (row-major, one row a simulation) and its
    /// totals; `requirement` empty for the terms' own requirement, or
    /// row-major with `commutation_month + buffer_months` columns. `paid`
    /// empty for the terms' own paid pattern, or `n_patterns` patterns
    /// row-major, each simulation's `index` from 0 (empty for one pattern a
    /// simulation, in order).
    fn run(
        &self,
        u: &[f64],
        commission: &[f64],
        requirement: &[f64],
        paid: &[f64],
        n_patterns: f64,
        index: &[f64],
    ) -> Result<List> {
        let out = crate::progress::with_progress(|obs| {
            if let Some(draws) = patterns(paid, n_patterns, index)? {
                if !requirement.is_empty() {
                    return Err(Error::Other(
                        "give paid patterns or a months requirement, not both".into(),
                    ));
                }
                self.inner
                    .run_with_patterns_observed(u, commission, &draws, obs)
            } else if requirement.is_empty() {
                self.inner.run_observed(u, commission, obs)
            } else {
                self.inner
                    .run_with_requirement_observed(u, commission, requirement, obs)
            }
            .map_err(to_r)
        })?;
        Ok(flow_list(&out))
    }

    fn run_deal(&self, deal: Robj) -> Result<List> {
        let deal = <&BookDeal>::try_from(&deal)
            .map_err(|_| Error::Other("deal must be a deal_run".into()))?;
        let out = crate::progress::with_progress(|obs| {
            self.inner.run_deal_observed(&deal.inner, obs).map_err(to_r)
        })?;
        Ok(flow_list(&out))
    }

    /// Every account line of one simulation, month by month; `paid` empty
    /// for the terms' own paid pattern.
    fn trace(&self, u: f64, commission: f64, paid: &[f64]) -> Result<List> {
        let t = if paid.is_empty() {
            self.inner.trace(u, commission)
        } else {
            self.inner.trace_with_pattern(u, commission, paid)
        }
        .map_err(to_r)?;
        Ok(trace_list(t))
    }

    /// The actual state of one simulated path at the start of `month`:
    /// `amounts` as `cashflow_valuation()` passes them, the flows and the
    /// funding reference.
    fn actual_state(&self, u: f64, month: f64, commission: f64, paid: &[f64]) -> Result<List> {
        let t = if paid.is_empty() {
            self.inner.trace(u, commission)
        } else {
            self.inner.trace_with_pattern(u, commission, paid)
        }
        .map_err(to_r)?;
        let s = ActualState::from_trace(&t, whole(month, "month")? as usize).map_err(to_r)?;
        Ok(list!(
            premium_collected = s.premium_collected,
            paid = s.paid,
            collateral = s.collateral,
            funded = s.funded,
            released = s.released,
            operating = s.operating,
            flows = s.flows.unwrap_or_default(),
            funding_reference = s.funding_reference.unwrap_or(0.0)
        ))
    }

    /// The valuation's share paid and net asset value, checking the state.
    fn valuation(
        &self,
        month: f64,
        amounts: &[f64],
        flows: &[f64],
        has_flows: bool,
        reference: &[f64],
    ) -> Result<List> {
        let v = self.valued(month, amounts, flows, has_flows, reference)?;
        Ok(list!(share_paid = v.share_paid(), nav = v.nav()))
    }

    /// Each simulation's flows from the valuation month, conditioned on
    /// the actual paid; `kept` from 0.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        month: f64,
        amounts: &[f64],
        flows: &[f64],
        has_flows: bool,
        reference: &[f64],
        u: &[f64],
        commission: &[f64],
        conditioning: &str,
    ) -> Result<List> {
        let v = self.valued(month, amounts, flows, has_flows, reference)?;
        let f = v
            .run(u, commission, self::conditioning(conditioning)?)
            .map_err(to_r)?;
        let rows = f.kept().len();
        let since = if has_flows {
            let v = f.since_inception_rows().map_err(to_r)?;
            Robj::from(row_major(&v, v.len().checked_div(rows).unwrap_or(0)))
        } else {
            Robj::from(())
        };
        let since_moic = if has_flows {
            Robj::from(f.since_inception_moic().map_err(to_r)?)
        } else {
            Robj::from(())
        };
        let out = f.flows();
        let kept: Vec<f64> = f.kept().iter().map(|&j| j as f64).collect();
        Ok(list!(
            kept = kept,
            ultimate = f.ultimate().to_vec(),
            nav = f.nav(),
            flows = row_major(out.flows(), out.months()),
            months = out.months() as i32,
            forward_rows = row_major(&f.forward_rows(), out.months()),
            since_inception_rows = since,
            forward_moic = f.forward_moic().map_err(to_r)?,
            since_inception_moic = since_moic,
            funded = out.funded().to_vec(),
            released = out.released().to_vec(),
            distributed = out.distributed().to_vec(),
            fee = out.fee().to_vec(),
            commutation = out.commutation().to_vec()
        ))
    }

    /// Every account line of one simulation from the valuation month.
    #[allow(clippy::too_many_arguments)]
    fn valuation_trace(
        &self,
        month: f64,
        amounts: &[f64],
        flows: &[f64],
        has_flows: bool,
        reference: &[f64],
        u: f64,
        commission: f64,
        conditioning: &str,
    ) -> Result<List> {
        let v = self.valued(month, amounts, flows, has_flows, reference)?;
        let t = v
            .trace(u, commission, self::conditioning(conditioning)?)
            .map_err(to_r)?;
        Ok(trace_list(t))
    }

    /// Actual against expected paid by month; `paid`, `n_patterns` and
    /// `index` as `run`'s.
    fn deal_ave(
        &self,
        actual: &[f64],
        u: &[f64],
        paid: &[f64],
        n_patterns: f64,
        index: &[f64],
        levels: &[f64],
    ) -> Result<List> {
        let draws = patterns(paid, n_patterns, index)?;
        let r = deal_ave(actual, &self.inner, u, draws.as_ref(), levels).map_err(to_r)?;
        let month: Vec<f64> = r.month.iter().map(|&m| m as f64).collect();
        Ok(list!(
            month = month,
            actual = r.actual,
            expected = r.expected,
            ratio = r.ratio,
            percentile = r.percentile,
            quantiles = row_major(&r.quantiles, levels.len())
        ))
    }

    fn buffer_months(&self) -> i32 {
        self.inner.operating.buffer.months as i32
    }

    fn commutation_month(&self) -> i32 {
        self.inner.commutation_month as i32
    }

    fn premium(&self) -> f64 {
        self.inner.premium
    }

    /// The terms as a `risk_rs.cashflow_terms` document.
    fn to_json(&self) -> String {
        self.inner.to_json()
    }

    /// Terms read from a `risk_rs.cashflow_terms` document.
    fn from_json(text: &str) -> Result<Self> {
        let inner = CashflowTerms::from_json(text).map_err(to_r)?;
        Ok(Self { inner })
    }
}

impl Cashflow {
    fn valued(
        &self,
        month: f64,
        amounts: &[f64],
        flows: &[f64],
        has_flows: bool,
        reference: &[f64],
    ) -> Result<Valuation> {
        let state = actual_state(month, amounts, flows, has_flows, reference)?;
        self.inner.valuation(state).map_err(to_r)
    }
}

extendr_module! {
    mod cashflow;
    fn cashflow_condition_on_paid;
    fn cashflow_paid_patterns_by_class;
    fn cashflow_premium_patterns_by_class;
    impl Cashflow;
}
