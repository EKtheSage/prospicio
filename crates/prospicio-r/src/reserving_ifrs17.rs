//! Reserving lane: R bindings for `prospicio_reserving::ifrs17`, the IFRS 17
//! measurement of a group of contracts under the general model, the
//! premium allocation approach, and reinsurance contracts held
//! (`reserving-ifrs17-measurement.md`, PR 5), for R's `reserving_ifrs17.R`.
//! They mirror the Python bindings (`crates/prospicio-python/src/reserving_ifrs17.rs`):
//! each group is rolled forward in place, a period at a time, and saved
//! as the same versioned JSON.
//!
//! Cash flows arrive as named lists of double vectors (and timing names);
//! the R side coerces them. A period comes back as a named list whose
//! reconciliations are lists of columns, which the R side turns into data
//! frames. A curve arrives as its maturities and rates.

use extendr_api::prelude::*;
use extendr_api::{Error, Result};
use prospicio_reserving::discount::DiscountCurve;
use prospicio_reserving::ifrs17::paa::{
    Lic, PaaBalances, PaaGroup, PaaInputs, PaaOptions, PaaPeriod,
};
use prospicio_reserving::ifrs17::reinsurance::{
    Allocation, CededActual, CededCashFlows, CededLine, CededRow, LossRecoveryMovement,
    NonPerformance, Recovered, ReinsuranceBalances, ReinsuranceHeld, ReinsuranceInputs,
    ReinsuranceOptions, ReinsurancePeriod,
};
use prospicio_reserving::ifrs17::{
    ActualCashFlows, Balances, CashFlowTiming, ComponentLine, ComponentRow, CoverageLine,
    CoverageRow, ExpectedCashFlows, FinanceAllocation, Group, GroupOptions, GroupPeriod,
    PeriodInputs, Revenue,
};

fn err(e: prospicio_reserving::Error) -> Error {
    Error::Other(e.to_string())
}

const TIMINGS: &[(&str, CashFlowTiming)] = &[
    ("start", CashFlowTiming::StartOfPeriod),
    ("mid", CashFlowTiming::MidPeriod),
    ("end", CashFlowTiming::EndOfPeriod),
];

fn timing(arg: &str, name: &str) -> Result<CashFlowTiming> {
    TIMINGS
        .iter()
        .find(|(n, _)| *n == name)
        .map(|&(_, t)| t)
        .ok_or_else(|| crate::unknown_name(arg, name, TIMINGS))
}

fn curve(maturities: &[f64], rates: &[f64]) -> Result<DiscountCurve> {
    DiscountCurve::spot(maturities, rates).map_err(err)
}

/// An optional curve: `NULL`, or `list(maturities, rates)`.
fn optional_curve(c: &Robj) -> Result<Option<DiscountCurve>> {
    if c.is_null() {
        return Ok(None);
    }
    let l = List::try_from(c.clone())?;
    let m =
        entry(&l, "maturities").ok_or_else(|| Error::Other("a curve needs maturities".into()))?;
    let r = entry(&l, "rates").ok_or_else(|| Error::Other("a curve needs rates".into()))?;
    Ok(Some(curve(
        &doubles(&m, "maturities")?,
        &doubles(&r, "rates")?,
    )?))
}

fn entry(l: &List, key: &str) -> Option<Robj> {
    l.iter().find(|(n, _)| *n == key).map(|(_, v)| v)
}

fn doubles(v: &Robj, key: &str) -> Result<Vec<f64>> {
    v.as_real_vector()
        .ok_or_else(|| Error::Other(format!("{key} must be numeric")))
}

fn number(l: &List, key: &str) -> Result<f64> {
    match entry(l, key) {
        None => Ok(0.0),
        Some(v) => match doubles(&v, key)?.as_slice() {
            [x] => Ok(*x),
            _ => Err(Error::Other(format!("{key} must be one number"))),
        },
    }
}

fn check_keys(l: &List, what: &str, allowed: &[&str]) -> Result<()> {
    for (k, _) in l.iter() {
        if !allowed.contains(&k) {
            return Err(Error::Other(format!(
                "{what} has an unknown key {k:?}; the keys are {}",
                allowed.join(", ")
            )));
        }
    }
    Ok(())
}

fn timing_entry(l: &List, key: &str, default: CashFlowTiming) -> Result<CashFlowTiming> {
    match entry(l, key) {
        None => Ok(default),
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| Error::Other(format!("{key} must be a name")))?;
            timing(key, s)
        }
    }
}

/// Expected cash flows from a list of vectors by future period.
fn expected(l: &List) -> Result<ExpectedCashFlows> {
    check_keys(
        l,
        "the expected cash flows",
        &[
            "premiums",
            "claims",
            "expenses",
            "acquisition",
            "investment_component",
            "premium_timing",
            "claim_timing",
            "acquisition_timing",
        ],
    )?;
    let streams = [
        "premiums",
        "claims",
        "expenses",
        "acquisition",
        "investment_component",
    ];
    let mut lists = Vec::with_capacity(streams.len());
    for s in streams {
        lists.push(match entry(l, s) {
            Some(v) => Some(doubles(&v, s)?),
            None => None,
        });
    }
    let n = lists.iter().flatten().map(Vec::len).max().unwrap_or(0);
    let mut it = lists.into_iter().map(|l| l.unwrap_or_else(|| vec![0.0; n]));
    let mut next = || it.next().unwrap_or_default();
    let mut cash = ExpectedCashFlows::new(n)
        .with_premiums(next())
        .with_claims(next())
        .with_expenses(next())
        .with_acquisition(next())
        .with_investment_component(next());
    let (p, c, a) = (
        timing_entry(l, "premium_timing", cash.premium_timing)?,
        timing_entry(l, "claim_timing", cash.claim_timing)?,
        timing_entry(l, "acquisition_timing", cash.acquisition_timing)?,
    );
    cash = cash.with_timing(p, c, a);
    Ok(cash)
}

fn actual(l: &List) -> Result<ActualCashFlows> {
    check_keys(
        l,
        "the actual cash flows",
        &[
            "premiums",
            "premiums_for_future_service",
            "claims",
            "expenses",
            "acquisition",
            "investment_component",
        ],
    )?;
    Ok(ActualCashFlows {
        premiums: number(l, "premiums")?,
        premiums_for_future_service: number(l, "premiums_for_future_service")?,
        claims: number(l, "claims")?,
        expenses: number(l, "expenses")?,
        acquisition: number(l, "acquisition")?,
        investment_component: number(l, "investment_component")?,
    })
}

fn named(pairs: Vec<(&str, Robj)>) -> List {
    List::from_pairs(pairs)
}

fn actual_list(a: ActualCashFlows) -> List {
    named(vec![
        ("premiums", a.premiums.into()),
        (
            "premiums_for_future_service",
            a.premiums_for_future_service.into(),
        ),
        ("claims", a.claims.into()),
        ("expenses", a.expenses.into()),
        ("acquisition", a.acquisition.into()),
        ("investment_component", a.investment_component.into()),
    ])
}

fn balances_list(b: Balances) -> List {
    named(vec![
        ("present_value", b.present_value.into()),
        ("present_value_locked_in", b.present_value_locked_in.into()),
        ("present_value_allocated", b.present_value_allocated.into()),
        ("risk_adjustment", b.risk_adjustment.into()),
        ("csm", b.csm.into()),
        ("loss_component", b.loss_component.into()),
        ("liability", b.liability().into()),
        ("accumulated_oci", b.accumulated_oci().into()),
    ])
}

fn components(rows: &[ComponentRow]) -> List {
    let line: fn(&ComponentRow) -> ComponentLine = |r| r.line;
    named(vec![
        (
            "line",
            rows.iter()
                .map(|r| line(r).name())
                .collect::<Vec<_>>()
                .into(),
        ),
        (
            "present_value",
            rows.iter()
                .map(|r| r.present_value)
                .collect::<Vec<_>>()
                .into(),
        ),
        (
            "risk_adjustment",
            rows.iter()
                .map(|r| r.risk_adjustment)
                .collect::<Vec<_>>()
                .into(),
        ),
        ("csm", rows.iter().map(|r| r.csm).collect::<Vec<_>>().into()),
    ])
}

fn coverage(rows: &[CoverageRow]) -> List {
    let line: fn(&CoverageRow) -> CoverageLine = |r| r.line;
    named(vec![
        (
            "line",
            rows.iter()
                .map(|r| line(r).name())
                .collect::<Vec<_>>()
                .into(),
        ),
        (
            "excluding_loss_component",
            rows.iter()
                .map(|r| r.excluding_loss_component)
                .collect::<Vec<_>>()
                .into(),
        ),
        (
            "loss_component",
            rows.iter()
                .map(|r| r.loss_component)
                .collect::<Vec<_>>()
                .into(),
        ),
        (
            "incurred_claims",
            rows.iter()
                .map(|r| r.incurred_claims)
                .collect::<Vec<_>>()
                .into(),
        ),
    ])
}

fn group_period_list(p: &GroupPeriod) -> List {
    let r: Revenue = p.revenue;
    named(vec![
        ("period", (p.period as f64).into()),
        ("insurance_revenue", p.insurance_revenue().into()),
        (
            "expected_claims_and_expenses",
            r.expected_claims_and_expenses.into(),
        ),
        (
            "risk_adjustment_released",
            r.risk_adjustment_released.into(),
        ),
        ("csm_released", r.csm_released.into()),
        ("acquisition_recovered", r.acquisition_recovered.into()),
        ("premium_experience", r.premium_experience.into()),
        (
            "insurance_service_expenses",
            p.insurance_service_expenses().into(),
        ),
        ("incurred_claims", p.incurred_claims.into()),
        (
            "acquisition_amortisation",
            p.acquisition_amortisation.into(),
        ),
        ("onerous_losses", p.onerous_losses.into()),
        ("loss_reversals", p.loss_reversals.into()),
        (
            "insurance_service_result",
            p.insurance_service_result().into(),
        ),
        ("finance_expenses", p.finance_expenses.into()),
        (
            "finance_expenses_in_profit",
            p.finance_expenses_in_profit().into(),
        ),
        ("finance_expenses_in_oci", p.finance_expenses_in_oci.into()),
        ("profit", p.profit().into()),
        (
            "other_comprehensive_income",
            p.other_comprehensive_income().into(),
        ),
        ("loss_component_share", p.loss_component_share.into()),
        ("by_component", components(&p.by_component).into()),
        ("by_coverage", coverage(&p.by_coverage).into()),
        ("closing", balances_list(p.closing).into()),
    ])
}

fn some(x: f64) -> Option<f64> {
    (!x.is_nan()).then_some(x)
}

fn some_vec(v: Vec<f64>) -> Option<Vec<f64>> {
    (!v.is_empty()).then_some(v)
}

/// A group of insurance contracts under the general measurement model.
#[extendr]
pub(crate) struct Ifrs17GroupR {
    inner: Group,
    last: Option<GroupPeriod>,
}

#[extendr]
impl Ifrs17GroupR {
    /// `coverage_units` empty for equal units; `accretion_curve` `NULL` or
    /// `list(maturities, rates)`; `crediting_rates` empty when not given.
    #[allow(clippy::too_many_arguments)]
    fn new(
        expected: List,
        risk_adjustment: f64,
        maturities: Vec<f64>,
        rates: Vec<f64>,
        coverage_units: Vec<f64>,
        discount_coverage_units: bool,
        period_years: f64,
        oci: bool,
        accretion_curve: Robj,
        allocation: &str,
        crediting_rates: Vec<f64>,
    ) -> Result<Self> {
        let allocation = FinanceAllocation::from_name(allocation).ok_or_else(|| {
            crate::unknown_name("allocation", allocation, FinanceAllocation::NAMES)
        })?;
        let options = GroupOptions {
            coverage_units: some_vec(coverage_units),
            discount_coverage_units,
            period_years,
            oci,
            accretion_curve: optional_curve(&accretion_curve)?,
            allocation,
            crediting_rates: some_vec(crediting_rates),
        };
        Ok(Self {
            inner: Group::recognise(
                self::expected(&expected)?,
                risk_adjustment,
                curve(&maturities, &rates)?,
                options,
            )
            .map_err(err)?,
            last: None,
        })
    }

    fn balances(&self) -> List {
        balances_list(self.inner.balances())
    }

    fn period(&self) -> f64 {
        self.inner.period() as f64
    }

    fn allocation_rates(&self) -> Vec<f64> {
        self.inner.allocation_rates()
    }

    fn as_expected(&self) -> List {
        actual_list(self.inner.as_expected())
    }

    /// `NaN` and empty vectors stand for absent options, `NULL` for an
    /// absent curve or revision.
    #[allow(clippy::too_many_arguments)]
    fn roll_forward(
        &mut self,
        actual: List,
        expected: List,
        risk_adjustment: f64,
        risk_adjustment_released: f64,
        acquisition_recovered: f64,
        future_coverage_units: Vec<f64>,
        current_curve: Robj,
        financial_revision: Robj,
        crediting_rates: Vec<f64>,
    ) -> Result<List> {
        let mut inputs = PeriodInputs::new(
            self::actual(&actual)?,
            self::expected(&expected)?,
            risk_adjustment,
        );
        if let Some(r) = some(risk_adjustment_released) {
            inputs = inputs.with_risk_adjustment_released(r);
        }
        if let Some(a) = some(acquisition_recovered) {
            inputs = inputs.with_acquisition_recovered(a);
        }
        if let Some(u) = some_vec(future_coverage_units) {
            inputs = inputs.with_future_coverage_units(u);
        }
        if let Some(c) = optional_curve(&current_curve)? {
            inputs = inputs.with_current_curve(c);
        }
        if !financial_revision.is_null() {
            let l = List::try_from(financial_revision)?;
            inputs = inputs.with_financial_revision(self::expected(&l)?);
        }
        if let Some(r) = some_vec(crediting_rates) {
            inputs = inputs.with_crediting_rates(r);
        }
        let p = self.inner.roll_forward(&inputs).map_err(err)?;
        let out = group_period_list(&p);
        self.last = Some(p);
        Ok(out)
    }

    fn add_contracts(
        &mut self,
        expected: List,
        risk_adjustment: f64,
        maturities: Vec<f64>,
        rates: Vec<f64>,
        coverage_units: Vec<f64>,
    ) -> Result<()> {
        self.inner
            .add_contracts(
                self::expected(&expected)?,
                risk_adjustment,
                &curve(&maturities, &rates)?,
                coverage_units,
            )
            .map_err(err)
    }

    fn locked_in_curve(&self) -> List {
        let c = self.inner.locked_in_curve();
        named(vec![
            ("maturities", c.maturities().to_vec().into()),
            ("rates", c.rates().to_vec().into()),
        ])
    }

    fn to_json(&self) -> String {
        self.inner.to_json()
    }

    fn from_json(text: &str) -> Result<Self> {
        Ok(Self {
            inner: Group::from_json(text).map_err(err)?,
            last: None,
        })
    }
}

fn paa_balances_list(b: PaaBalances) -> List {
    named(vec![
        (
            "lrc_excluding_loss_component",
            b.lrc_excluding_loss_component.into(),
        ),
        ("loss_component", b.loss_component.into()),
        ("lrc", b.lrc().into()),
        ("lic_present_value", b.lic.present_value.into()),
        ("lic_risk_adjustment", b.lic.risk_adjustment.into()),
        ("liability", b.liability().into()),
    ])
}

fn paa_period_list(p: &PaaPeriod) -> List {
    named(vec![
        ("period", (p.period as f64).into()),
        ("insurance_revenue", p.insurance_revenue.into()),
        ("incurred_claims", p.incurred_claims.into()),
        ("past_service", p.past_service.into()),
        ("acquisition_expense", p.acquisition_expense.into()),
        ("onerous_losses", p.onerous_losses.into()),
        ("loss_reversals", p.loss_reversals.into()),
        (
            "insurance_service_expenses",
            p.insurance_service_expenses().into(),
        ),
        (
            "insurance_service_result",
            p.insurance_service_result().into(),
        ),
        ("finance_expenses", p.finance_expenses.into()),
        ("profit", p.profit().into()),
        ("by_coverage", coverage(&p.by_coverage).into()),
        ("closing", paa_balances_list(p.closing).into()),
    ])
}

/// A group of insurance contracts under the premium allocation approach.
#[extendr]
pub(crate) struct PaaGroupR {
    inner: PaaGroup,
}

#[extendr]
impl PaaGroupR {
    fn new(
        expected_premiums: f64,
        acquisition: f64,
        revenue_pattern: Vec<f64>,
        expense_acquisition: bool,
        lic_curve: Robj,
        period_years: f64,
    ) -> Result<Self> {
        let options = PaaOptions {
            revenue_pattern,
            expense_acquisition,
            lic_curve: optional_curve(&lic_curve)?,
            period_years,
        };
        Ok(Self {
            inner: PaaGroup::recognise(expected_premiums, acquisition, options).map_err(err)?,
        })
    }

    fn balances(&self) -> List {
        paa_balances_list(self.inner.balances())
    }

    #[allow(clippy::too_many_arguments)]
    fn roll_forward(
        &mut self,
        premiums_received: f64,
        acquisition_paid: f64,
        claims_incurred: f64,
        claims_paid: f64,
        lic_present_value: f64,
        lic_risk_adjustment: f64,
        expected_premiums: f64,
        remaining_fulfilment: f64,
    ) -> Result<List> {
        let mut inputs = PaaInputs::new(
            premiums_received,
            acquisition_paid,
            claims_incurred,
            claims_paid,
            Lic::new(lic_present_value, lic_risk_adjustment),
        );
        if let Some(p) = some(expected_premiums) {
            inputs = inputs.with_expected_premiums(p);
        }
        if let Some(f) = some(remaining_fulfilment) {
            inputs = inputs.with_remaining_fulfilment(f);
        }
        let p = self.inner.roll_forward(&inputs).map_err(err)?;
        Ok(paa_period_list(&p))
    }

    fn to_json(&self) -> String {
        self.inner.to_json()
    }

    fn from_json(text: &str) -> Result<Self> {
        Ok(Self {
            inner: PaaGroup::from_json(text).map_err(err)?,
        })
    }
}

fn ceded(l: &List) -> Result<CededCashFlows> {
    check_keys(
        l,
        "the expected ceded cash flows",
        &[
            "premiums",
            "recoveries",
            "premium_timing",
            "recovery_timing",
        ],
    )?;
    let premiums = match entry(l, "premiums") {
        Some(v) => Some(doubles(&v, "premiums")?),
        None => None,
    };
    let recoveries = match entry(l, "recoveries") {
        Some(v) => Some(doubles(&v, "recoveries")?),
        None => None,
    };
    let n = premiums
        .iter()
        .chain(&recoveries)
        .map(Vec::len)
        .max()
        .unwrap_or(0);
    let mut c = CededCashFlows::new(
        premiums.unwrap_or_else(|| vec![0.0; n]),
        recoveries.unwrap_or_else(|| vec![0.0; n]),
    );
    let (p, r) = (
        timing_entry(l, "premium_timing", c.premium_timing)?,
        timing_entry(l, "recovery_timing", c.recovery_timing)?,
    );
    c = c.with_timing(p, r);
    Ok(c)
}

fn ceded_balances_list(b: ReinsuranceBalances) -> List {
    named(vec![
        ("present_value", b.present_value.into()),
        ("present_value_locked_in", b.present_value_locked_in.into()),
        ("non_performance", b.non_performance.into()),
        ("risk_adjustment", b.risk_adjustment.into()),
        ("csm", b.csm.into()),
        ("loss_recovery", b.loss_recovery.into()),
        ("asset", b.asset().into()),
    ])
}

fn ceded_period_list(p: &ReinsurancePeriod) -> List {
    let a: Allocation = p.allocation;
    let r: Recovered = p.recovered;
    let lr: LossRecoveryMovement = p.loss_recovery;
    let rows: &[CededRow] = &p.by_component;
    let line: fn(&CededRow) -> CededLine = |r| r.line;
    let col = |f: fn(&CededRow) -> f64| -> Robj { rows.iter().map(f).collect::<Vec<_>>().into() };
    let by_component = named(vec![
        (
            "line",
            rows.iter()
                .map(|r| line(r).name())
                .collect::<Vec<_>>()
                .into(),
        ),
        ("present_value", col(|r| r.present_value)),
        ("non_performance", col(|r| r.non_performance)),
        ("risk_adjustment", col(|r| r.risk_adjustment)),
        ("csm", col(|r| r.csm)),
    ]);
    let movement = named(vec![
        ("opening", lr.opening.into()),
        ("losses", lr.losses.into()),
        ("reversals", lr.reversals.into()),
        ("finance", lr.finance.into()),
        ("released", lr.released.into()),
        ("closing", lr.closing.into()),
    ]);
    named(vec![
        ("period", (p.period as f64).into()),
        ("allocation", a.total().into()),
        ("expected_recoveries", a.expected_recoveries.into()),
        (
            "risk_adjustment_released",
            a.risk_adjustment_released.into(),
        ),
        ("csm_released", a.csm_released.into()),
        ("premium_experience", a.premium_experience.into()),
        ("recovered", r.total().into()),
        ("claims_recovered", r.claims.into()),
        ("loss_recoveries", r.losses.into()),
        ("loss_recovery_reversals", r.loss_reversals.into()),
        ("non_performance", r.non_performance.into()),
        ("past_events_cost", p.past_events_cost.into()),
        ("net_expense", p.net_expense().into()),
        ("finance_income", p.finance_income.into()),
        ("profit", p.profit().into()),
        ("loss_recovery", movement.into()),
        ("by_component", by_component.into()),
        ("closing", ceded_balances_list(p.closing).into()),
    ])
}

fn non_performance(p: f64, lgd: f64) -> Result<Option<NonPerformance>> {
    match (some(p), some(lgd)) {
        (None, None) => Ok(None),
        (p, lgd) => Ok(Some(
            NonPerformance::new(p.unwrap_or(0.0), lgd.unwrap_or(1.0)).map_err(err)?,
        )),
    }
}

fn group_of(g: &Robj, k: usize) -> Result<&Ifrs17GroupR> {
    <&Ifrs17GroupR>::try_from(g)
        .map_err(|_| Error::Other(format!("underlying group {k} is not an ifrs17_group")))
}

/// A group of reinsurance contracts held, measured as an asset.
#[extendr]
pub(crate) struct ReinsuranceHeldR {
    inner: ReinsuranceHeld,
}

#[extendr]
impl ReinsuranceHeldR {
    /// `underlying` is a list of group pointers with their `shares`.
    #[allow(clippy::too_many_arguments)]
    fn new(
        expected: List,
        risk_adjustment: f64,
        maturities: Vec<f64>,
        rates: Vec<f64>,
        underlying: List,
        shares: Vec<f64>,
        coverage_units: Vec<f64>,
        period_years: f64,
        retroactive: bool,
        default_probability: f64,
        loss_given_default: f64,
    ) -> Result<Self> {
        if underlying.len() != shares.len() {
            return Err(Error::Other("give one share per underlying group".into()));
        }
        let options = ReinsuranceOptions {
            coverage_units: some_vec(coverage_units),
            period_years,
            retroactive,
            non_performance: non_performance(default_probability, loss_given_default)?,
        };
        let robjs: Vec<Robj> = underlying.values().collect();
        let mut pairs: Vec<(&Group, f64)> = Vec::with_capacity(robjs.len());
        for (k, (g, s)) in robjs.iter().zip(&shares).enumerate() {
            pairs.push((&group_of(g, k + 1)?.inner, *s));
        }
        Ok(Self {
            inner: ReinsuranceHeld::recognise(
                ceded(&expected)?,
                risk_adjustment,
                curve(&maturities, &rates)?,
                options,
                &pairs,
            )
            .map_err(err)?,
        })
    }

    fn balances(&self) -> List {
        ceded_balances_list(self.inner.balances())
    }

    fn period(&self) -> f64 {
        self.inner.period() as f64
    }

    fn as_expected(&self) -> List {
        let a = self.inner.as_expected();
        named(vec![
            ("premiums", a.premiums.into()),
            (
                "premiums_for_future_service",
                a.premiums_for_future_service.into(),
            ),
            ("recoveries", a.recoveries.into()),
        ])
    }

    #[allow(clippy::too_many_arguments)]
    fn roll_forward(
        &mut self,
        actual: List,
        expected: List,
        risk_adjustment: f64,
        underlying: List,
        risk_adjustment_released: f64,
        future_coverage_units: Vec<f64>,
        current_curve: Robj,
        default_probability: f64,
        loss_given_default: f64,
    ) -> Result<List> {
        check_keys(
            &actual,
            "the actual ceded cash flows",
            &["premiums", "premiums_for_future_service", "recoveries"],
        )?;
        let a = CededActual {
            premiums: number(&actual, "premiums")?,
            premiums_for_future_service: number(&actual, "premiums_for_future_service")?,
            recoveries: number(&actual, "recoveries")?,
        };
        let mut inputs = ReinsuranceInputs::new(a, ceded(&expected)?, risk_adjustment);
        if let Some(r) = some(risk_adjustment_released) {
            inputs = inputs.with_risk_adjustment_released(r);
        }
        if let Some(u) = some_vec(future_coverage_units) {
            inputs = inputs.with_future_coverage_units(u);
        }
        if let Some(c) = optional_curve(&current_curve)? {
            inputs = inputs.with_current_curve(c);
        }
        if let Some(np) = non_performance(default_probability, loss_given_default)? {
            inputs = inputs.with_non_performance(np);
        }
        let next = self.inner.period() + 1;
        let robjs: Vec<Robj> = underlying.values().collect();
        let mut periods = Vec::with_capacity(robjs.len());
        for (k, g) in robjs.iter().enumerate() {
            match &group_of(g, k + 1)?.last {
                Some(p) if p.period == next => periods.push(p),
                _ => {
                    return Err(Error::Other(format!(
                        "underlying group {} has not been rolled forward over period {next}",
                        k + 1
                    )));
                }
            }
        }
        let p = self.inner.roll_forward(&inputs, &periods).map_err(err)?;
        Ok(ceded_period_list(&p))
    }

    fn to_json(&self) -> String {
        self.inner.to_json()
    }

    fn from_json(text: &str) -> Result<Self> {
        Ok(Self {
            inner: ReinsuranceHeld::from_json(text).map_err(err)?,
        })
    }
}

extendr_module! {
    mod reserving_ifrs17;
    impl Ifrs17GroupR;
    impl PaaGroupR;
    impl ReinsuranceHeldR;
}
