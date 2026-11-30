//! IFRS 17 measurement of a group of insurance contracts
//! (`docs/design/reserving-ifrs17-measurement.md`).
//!
//! This first part is the general measurement model (GMM, paragraphs 32 to
//! 52): a [`Group`] is recognised from its expected cash flows, its risk
//! adjustment for non-financial risk (RA) and a locked-in discount curve,
//! then rolled forward one reporting period at a time from what happened in
//! the period and the expected cash flows as at its end. Each period gives a
//! [`GroupPeriod`]: the contractual service margin (CSM) and the loss
//! component, the two reconciliations of paragraphs 100 and 101, and the
//! profit or loss lines (insurance revenue, insurance service expenses,
//! insurance finance expenses).
//!
//! The library does the accounting, not the projection (decision 2): the
//! expected cash flows are the user's, by future period. Within a period:
//!
//! 1. the CSM accretes at the locked-in rate (paragraph 44(b));
//! 2. the loss component takes its share of the period's release of
//!    expected claims and expenses, of the RA released and of the finance
//!    expense: the loss component over the present value of the future
//!    claims and expenses (investment components excluded) plus the RA at
//!    the start of the period (paragraphs 50(a) and 51, IFRS 17 Example 8,
//!    decision 5);
//! 3. the changes that relate to future service (B96: the revised present
//!    value at the locked-in curve, the RA for future service, experience
//!    adjustments of premiums for future service and of acquisition cash
//!    flows) adjust the CSM; an unfavourable change beyond the CSM is a loss
//!    that starts or adds to the loss component (paragraph 48), and a
//!    favourable one reverses the loss component before it rebuilds the CSM
//!    (paragraph 50(b));
//! 4. the CSM is released by coverage units, `cu / (cu + future cu)`, after
//!    steps 1 and 3 (B119; undiscounted unless
//!    [`GroupOptions::discount_coverage_units`]).
//!
//! The present value is measured at the current curve of each period end
//! ([`PeriodInputs::with_current_curve`]; the locked-in curve when none is
//! given), and the changes that adjust the CSM at the locked-in curve: the
//! difference, and the effect of changes in financial assumptions
//! ([`PeriodInputs::with_financial_revision`]), are insurance finance income
//! or expense (B97(a)). With [`GroupOptions::oci`] profit or loss takes the
//! finance expense at the locked-in curve on the cash flows as revised
//! (B131) and OCI the rest, so that the accumulated OCI is the locked-in
//! present value less the current one; for cash flows that vary with
//! financial risk [`GroupOptions::allocation`] takes instead an effective
//! yield or projected crediting rates (B132(a), IFRS 17 Example 15,
//! [`FinanceAllocation`]). The
//! CSM accretes at [`GroupOptions::accretion_curve`] when the rates for
//! nominal cash flows differ (B72(b)). The loss component's share of the
//! finance expense is taken at the locked-in curve.
//!
//! What this part leaves to the later ones (the design note's PRs 3 to 5):
//! the RA's change is all
//! insurance service result (paragraph 81 not disaggregated); claims and
//! expenses are paid in the period they are incurred, so the liability for
//! incurred claims (LIC) is nil at each period end, as in the IASB's
//! examples. Contracts added during the cohort's year join the group at a
//! weighted-average locked-in curve ([`Group::add_contracts`]). The
//! premium allocation approach is [`paa`].
//!
//! Signs: the liability and every reconciliation row are positive when they
//! add to the liability; profit or loss lines are positive amounts with
//! the sign of their name (revenue, expenses, finance expenses).
//!
//! ```
//! use prospicio_reserving::DiscountCurve;
//! use prospicio_reserving::ifrs17::{ExpectedCashFlows, Group, GroupOptions, PeriodInputs};
//!
//! // IFRS 17 Example 1A: premium 900 at once, claims of 200 at the end of
//! // each of three years, RA 120, 5%.
//! let cash = ExpectedCashFlows::new(3)
//!     .with_premiums(vec![900.0, 0.0, 0.0])
//!     .with_claims(vec![200.0; 3]);
//! let curve = DiscountCurve::flat(0.05)?;
//! let mut group = Group::recognise(cash, 120.0, curve, GroupOptions::default())?;
//! assert_eq!(group.balances().csm.round(), 235.0);
//!
//! // Year 1 as expected (Example 2): the CSM accretes 12 and releases 82.
//! let year = group.roll_forward(&PeriodInputs::new(
//!     group.as_expected(),
//!     ExpectedCashFlows::new(2).with_claims(vec![200.0; 2]),
//!     80.0,
//! ))?;
//! assert_eq!(year.closing.csm.round(), 165.0);
//! assert_eq!(year.closing.liability().round(), 617.0);
//! # Ok::<(), prospicio_reserving::Error>(())
//! ```

use crate::discount::DiscountCurve;
use crate::error::{Error, Result};

/// The share of the loss component below which it counts as nil.
const NIL: f64 = 1e-9;

fn invalid(why: impl Into<String>) -> Error {
    Error::Ifrs17(why.into())
}

/// When in a period a stream of cash flows falls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CashFlowTiming {
    /// At the start of the period (premiums received in advance, acquisition
    /// cash flows paid at issue).
    StartOfPeriod,
    /// At the middle of the period.
    MidPeriod,
    /// At the end of the period (the IASB examples' claims).
    EndOfPeriod,
}

impl CashFlowTiming {
    /// The fraction of a period after its start at which the flows fall.
    fn offset(self) -> f64 {
        match self {
            Self::StartOfPeriod => 0.0,
            Self::MidPeriod => 0.5,
            Self::EndOfPeriod => 1.0,
        }
    }
}

/// The expected future cash flows of a group as at one valuation date, by
/// future period: element 0 is the next period.
///
/// Every amount is a probability-weighted expected value, undiscounted.
/// `claims` include any investment component, which `investment_component`
/// then names (paragraph 85: amounts repaid in every circumstance, excluded
/// from insurance revenue and insurance service expenses). The streams must
/// have one length.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpectedCashFlows {
    /// Premiums to be received (inflows).
    pub premiums: Vec<f64>,
    /// Claims to be paid, investment components included.
    pub claims: Vec<f64>,
    /// Other fulfilment expenses to be paid (claims handling, maintenance).
    pub expenses: Vec<f64>,
    /// Insurance acquisition cash flows to be paid.
    pub acquisition: Vec<f64>,
    /// The part of `claims` that is an investment component.
    pub investment_component: Vec<f64>,
    /// When in a period the premiums fall (default: the start).
    pub premium_timing: CashFlowTiming,
    /// When in a period claims and expenses fall (default: the end).
    pub claim_timing: CashFlowTiming,
    /// When in a period acquisition cash flows fall (default: the start).
    pub acquisition_timing: CashFlowTiming,
}

impl ExpectedCashFlows {
    /// `periods` future periods of nil cash flows, premiums and acquisition
    /// cash flows at the start of a period and claims and expenses at its
    /// end, as in the IASB's examples.
    pub fn new(periods: usize) -> Self {
        Self {
            premiums: vec![0.0; periods],
            claims: vec![0.0; periods],
            expenses: vec![0.0; periods],
            acquisition: vec![0.0; periods],
            investment_component: vec![0.0; periods],
            premium_timing: CashFlowTiming::StartOfPeriod,
            claim_timing: CashFlowTiming::EndOfPeriod,
            acquisition_timing: CashFlowTiming::StartOfPeriod,
        }
    }

    /// With these premiums by future period.
    pub fn with_premiums(mut self, premiums: Vec<f64>) -> Self {
        self.premiums = premiums;
        self
    }

    /// With these claims by future period (investment components included).
    pub fn with_claims(mut self, claims: Vec<f64>) -> Self {
        self.claims = claims;
        self
    }

    /// With these other fulfilment expenses by future period.
    pub fn with_expenses(mut self, expenses: Vec<f64>) -> Self {
        self.expenses = expenses;
        self
    }

    /// With these acquisition cash flows by future period.
    pub fn with_acquisition(mut self, acquisition: Vec<f64>) -> Self {
        self.acquisition = acquisition;
        self
    }

    /// With these investment components (parts of `claims`) by future period.
    pub fn with_investment_component(mut self, investment_component: Vec<f64>) -> Self {
        self.investment_component = investment_component;
        self
    }

    /// With these timings of premiums, of claims and expenses, and of
    /// acquisition cash flows.
    pub fn with_timing(
        mut self,
        premiums: CashFlowTiming,
        claims: CashFlowTiming,
        acquisition: CashFlowTiming,
    ) -> Self {
        self.premium_timing = premiums;
        self.claim_timing = claims;
        self.acquisition_timing = acquisition;
        self
    }

    /// The number of future periods.
    pub fn periods(&self) -> usize {
        self.premiums.len()
    }

    fn validate(&self) -> Result<()> {
        let n = self.premiums.len();
        for (name, stream) in [
            ("claims", &self.claims),
            ("expenses", &self.expenses),
            ("acquisition", &self.acquisition),
            ("investment_component", &self.investment_component),
        ] {
            if stream.len() != n {
                return Err(Error::LengthMismatch {
                    column: name.into(),
                    expected: n,
                    found: stream.len(),
                });
            }
        }
        for (name, stream) in [
            ("premiums", &self.premiums),
            ("claims", &self.claims),
            ("expenses", &self.expenses),
            ("acquisition", &self.acquisition),
            ("investment_component", &self.investment_component),
        ] {
            if let Some(k) = stream.iter().position(|v| !v.is_finite()) {
                return Err(invalid(format!(
                    "the expected {name} of future period {} are not finite",
                    k + 1
                )));
            }
        }
        Ok(())
    }

    /// The amount of a stream in future period `k`, nil beyond the horizon.
    fn at(stream: &[f64], k: usize) -> f64 {
        stream.get(k).copied().unwrap_or(0.0)
    }

    /// The view one period on: the periods after the first.
    fn after_first(&self) -> Self {
        let tail = |v: &[f64]| v.get(1..).unwrap_or(&[]).to_vec();
        Self {
            premiums: tail(&self.premiums),
            claims: tail(&self.claims),
            expenses: tail(&self.expenses),
            acquisition: tail(&self.acquisition),
            investment_component: tail(&self.investment_component),
            ..self.clone()
        }
    }

    /// Whether any cash flow is not nil.
    fn has_flows(&self) -> bool {
        [
            &self.premiums,
            &self.claims,
            &self.expenses,
            &self.acquisition,
        ]
        .iter()
        .any(|v| v.iter().any(|&x| x != 0.0))
    }
}

/// The cash flows of one period as they happened.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ActualCashFlows {
    /// Premiums received.
    pub premiums: f64,
    /// The part of the difference between the premiums received and those
    /// expected that relates to future service, which adjusts the CSM (B96(a));
    /// the rest of the difference relates to current or past service and is
    /// insurance revenue (B124(a)(iv)). Nil by default.
    pub premiums_for_future_service: f64,
    /// Claims incurred and paid, investment components included.
    pub claims: f64,
    /// Other fulfilment expenses incurred and paid.
    pub expenses: f64,
    /// Insurance acquisition cash flows paid; a difference from those
    /// expected adjusts the CSM (B96(a)).
    pub acquisition: f64,
    /// The part of `claims` that is an investment component.
    pub investment_component: f64,
}

/// What happened in one period and the view at its end.
#[derive(Debug, Clone, PartialEq)]
pub struct PeriodInputs {
    /// The cash flows of the period.
    pub actual: ActualCashFlows,
    /// The expected future cash flows as at the end of the period, element 0
    /// the next period.
    pub expected: ExpectedCashFlows,
    /// The RA as at the end of the period.
    pub risk_adjustment: f64,
    /// The RA released for the risk that expired in the period (current
    /// service); the rest of the RA's change relates to future service.
    /// `None` releases the opening RA by the period's coverage units,
    /// `RA · cu / (cu + future cu)`, undiscounted.
    pub risk_adjustment_released: Option<f64>,
    /// The coverage units expected in the periods after this one, when they
    /// are revised; `None` keeps those set at recognition.
    pub future_coverage_units: Option<Vec<f64>>,
    /// The acquisition cash flows recovered in the period (B125); `None`
    /// allocates those not yet recovered by the period's coverage units,
    /// undiscounted.
    pub acquisition_recovered: Option<f64>,
    /// The current discount curve at the end of the period, maturities from
    /// that date (paragraph 36, B72(a)); `None` measures at the locked-in
    /// curve.
    pub current_curve: Option<DiscountCurve>,
    /// The view at the start of the period revised for the changes in
    /// financial assumptions made in it (expected returns credited, an
    /// index): the opening view's periods, element 0 this period. Its effect
    /// on the present value is insurance finance income or expense, not a
    /// change for future service (B97(a), B128); the period's expected cash
    /// flows are read from it. `None` keeps the opening view.
    pub financial_revision: Option<ExpectedCashFlows>,
    /// Under [`FinanceAllocation::ProjectedCrediting`], the rate credited in
    /// this period, then those expected for the periods after it as at its
    /// end, as fractions per period: one more than the periods of
    /// `expected`. `None` keeps the rates expected at the start.
    pub crediting_rates: Option<Vec<f64>>,
}

impl PeriodInputs {
    /// The period's cash flows, the expected cash flows and the RA at its end;
    /// the RA released, the coverage units and the recovery of acquisition
    /// cash flows by their defaults.
    pub fn new(actual: ActualCashFlows, expected: ExpectedCashFlows, risk_adjustment: f64) -> Self {
        Self {
            actual,
            expected,
            risk_adjustment,
            risk_adjustment_released: None,
            future_coverage_units: None,
            acquisition_recovered: None,
            current_curve: None,
            financial_revision: None,
            crediting_rates: None,
        }
    }

    /// With the current curve at the end of the period, maturities from it.
    pub fn with_current_curve(mut self, curve: DiscountCurve) -> Self {
        self.current_curve = Some(curve);
        self
    }

    /// With the opening view revised for the period's changes in financial
    /// assumptions.
    pub fn with_financial_revision(mut self, revised: ExpectedCashFlows) -> Self {
        self.financial_revision = Some(revised);
        self
    }

    /// With the rate credited in the period and the rates expected after
    /// it, for the projected crediting allocation (B132(a)(ii)).
    pub fn with_crediting_rates(mut self, rates: Vec<f64>) -> Self {
        self.crediting_rates = Some(rates);
        self
    }

    /// With the RA released for current service given.
    pub fn with_risk_adjustment_released(mut self, released: f64) -> Self {
        self.risk_adjustment_released = Some(released);
        self
    }

    /// With the coverage units of the later periods revised.
    pub fn with_future_coverage_units(mut self, units: Vec<f64>) -> Self {
        self.future_coverage_units = Some(units);
        self
    }

    /// With the acquisition cash flows recovered in the period given.
    pub fn with_acquisition_recovered(mut self, recovered: f64) -> Self {
        self.acquisition_recovered = Some(recovered);
        self
    }
}

/// The settings of a group.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupOptions {
    /// The coverage units provided in each period of the coverage, from the
    /// first; `None` gives one unit to each period of the expected cash
    /// flows at recognition (the passage of time).
    pub coverage_units: Option<Vec<f64>>,
    /// Discount the future coverage units at the locked-in curve when the CSM
    /// is released (B119 allows either; default: undiscounted, decision 5).
    pub discount_coverage_units: bool,
    /// The length of a period in years (1 for annual reporting, 0.25 for
    /// quarterly), the step of the curve between period ends.
    pub period_years: f64,
    /// Disaggregate insurance finance income or expense between profit or
    /// loss and other comprehensive income (paragraph 88(b)): profit or loss
    /// takes the finance expense at the locked-in curve (B131, B72(e)(i)),
    /// OCI the rest, so that the accumulated OCI is the present value at the
    /// locked-in curve less that at the current one. Default: all in profit
    /// or loss (paragraph 88(a)).
    pub oci: bool,
    /// The curve at recognition that accretes the CSM, for cash flows that
    /// do not vary with the returns on underlying items (B72(b)), when it
    /// differs from the locked-in curve that measures the changes adjusting
    /// the CSM (B72(c)); `None` uses the locked-in curve.
    pub accretion_curve: Option<DiscountCurve>,
    /// How profit or loss takes the finance expense under [`oci`](Self::oci):
    /// at the locked-in curve (B131, the default), or for cash flows that
    /// vary with financial risk at an effective yield or at projected
    /// crediting rates (B132(a)). Anything but
    /// [`FinanceAllocation::LockedIn`] needs `oci`.
    pub allocation: FinanceAllocation,
    /// The crediting rates expected at recognition, one per period of the
    /// expected cash flows, as fractions per period, for
    /// [`FinanceAllocation::ProjectedCrediting`] (and only for it).
    pub crediting_rates: Option<Vec<f64>>,
}

impl Default for GroupOptions {
    fn default() -> Self {
        Self {
            coverage_units: None,
            discount_coverage_units: false,
            period_years: 1.0,
            oci: false,
            accretion_curve: None,
            allocation: FinanceAllocation::LockedIn,
            crediting_rates: None,
        }
    }
}

/// The systematic allocation that puts insurance finance income or expense
/// in profit or loss under the OCI option (paragraph 88(b), B130 to B132),
/// the rest going to OCI. Each measures the present value of the future
/// cash flows at its own rates; profit or loss takes that present value's
/// change, and the accumulated OCI is it less the present value at the
/// current curve, nil once the cash flows are paid (B130(b)).
///
/// The two allocations of B132(a), for cash flows that vary with financial
/// risk, set their rates afresh at each period end so that the carrying
/// amount at the old rates accretes to the revised cash flows (IFRS 17
/// Example 15): a change in financial assumptions changes the rates of the
/// periods to come, not the amount in profit or loss of the period it is
/// made in. The rates are per period and fall on a flow within a period
/// by its offset, as the curve does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FinanceAllocation {
    /// The locked-in curve, on the cash flows as revised (B131): for cash
    /// flows that financial risk does not affect.
    #[default]
    LockedIn,
    /// One constant rate over the remaining duration (B132(a)(i), IFRS 17
    /// Example 15A): at recognition the rate whose present value of the
    /// cash flows is that at the locked-in curve, then revised at each
    /// period end to accrete the carrying amount to the revised cash flows.
    EffectiveYield,
    /// The crediting rates of each period times a constant (B132(a)(ii),
    /// IFRS 17 Example 15B): each period accretes at `(1 + c) K - 1`, `c`
    /// its rate credited or expected to be credited
    /// ([`GroupOptions::crediting_rates`],
    /// [`PeriodInputs::with_crediting_rates`]), `K` set as the effective
    /// yield is, from the carrying amount at each period end.
    ProjectedCrediting,
}

impl FinanceAllocation {
    /// Every name the Python, R and Excel front ends accept, with its
    /// allocation, the canonical name of each first.
    pub const NAMES: &'static [(&'static str, Self)] = &[
        ("locked_in", Self::LockedIn),
        ("effective_yield", Self::EffectiveYield),
        ("projected_crediting", Self::ProjectedCrediting),
    ];

    /// The allocation named `name` ([`NAMES`](Self::NAMES)), or `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::NAMES
            .iter()
            .find(|(n, _)| *n == name)
            .map(|&(_, a)| a)
    }

    /// The canonical name: `"locked_in"`, `"effective_yield"` or
    /// `"projected_crediting"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::LockedIn => "locked_in",
            Self::EffectiveYield => "effective_yield",
            Self::ProjectedCrediting => "projected_crediting",
        }
    }
}

/// The balances of a group at a period end (or at recognition).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Balances {
    /// The present value of the future cash flows, outflows less inflows, at
    /// the current curve (the locked-in curve when no current one is given).
    pub present_value: f64,
    /// The same present value at the locked-in curve.
    pub present_value_locked_in: f64,
    /// The same present value at the rates of the group's
    /// [`FinanceAllocation`], whose change profit or loss takes under the
    /// OCI option: `present_value_locked_in` under the locked-in allocation
    /// until [`Group::add_contracts`] adds contracts at another curve. From
    /// then on it is the group's previous value plus the added contracts'
    /// own measurement, accreted at the averaged locked-in curve's rates
    /// times a constant, so that it runs off to nil with the cash flows.
    pub present_value_allocated: f64,
    /// The RA for non-financial risk.
    pub risk_adjustment: f64,
    /// The contractual service margin.
    pub csm: f64,
    /// The loss component of the liability for remaining coverage, a part
    /// of `present_value + risk_adjustment`.
    pub loss_component: f64,
}

impl Balances {
    fn plus(&self, o: &Self) -> Self {
        Self {
            present_value: self.present_value + o.present_value,
            present_value_locked_in: self.present_value_locked_in + o.present_value_locked_in,
            present_value_allocated: self.present_value_allocated + o.present_value_allocated,
            risk_adjustment: self.risk_adjustment + o.risk_adjustment,
            csm: self.csm + o.csm,
            loss_component: self.loss_component + o.loss_component,
        }
    }

    fn less(&self, o: &Self) -> Self {
        Self {
            present_value: self.present_value - o.present_value,
            present_value_locked_in: self.present_value_locked_in - o.present_value_locked_in,
            present_value_allocated: self.present_value_allocated - o.present_value_allocated,
            risk_adjustment: self.risk_adjustment - o.risk_adjustment,
            csm: self.csm - o.csm,
            loss_component: self.loss_component - o.loss_component,
        }
    }

    /// The fulfilment cash flows, `present_value + risk_adjustment`.
    pub fn fulfilment_cash_flows(&self) -> f64 {
        self.present_value + self.risk_adjustment
    }

    /// The liability for remaining coverage, `present_value +
    /// risk_adjustment + csm` (the LIC is nil in this part).
    pub fn liability(&self) -> f64 {
        self.present_value + self.risk_adjustment + self.csm
    }

    /// The liability for remaining coverage excluding the loss component.
    pub fn excluding_loss_component(&self) -> f64 {
        self.liability() - self.loss_component
    }

    /// The effect of the current curve on the present value, the present
    /// value at the allocation's rates (the locked-in curve by default) less
    /// the current one: the accumulated OCI of a group that takes the OCI
    /// option (paragraph 88(b)), with the sign of an expense.
    pub fn accumulated_oci(&self) -> f64 {
        self.present_value_allocated - self.present_value
    }
}

/// A line of the reconciliation by measurement component (paragraph 101).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComponentLine {
    /// The balances at the start of the period.
    Opening,
    /// Contracts recognised in the period (paragraph 104(a)(iii)).
    NewContracts,
    /// Changes that relate to future service: in estimates that adjust the
    /// CSM, and those that do not (losses on onerous groups and their
    /// reversals; paragraph 104(a)(i) and (ii)).
    FutureService,
    /// The CSM recognised in profit or loss (paragraph 104(b)(i)).
    CsmRecognised,
    /// The change in the RA for the risk that expired (paragraph 104(b)(ii)).
    RiskExpired,
    /// Experience adjustments for current service (paragraph 104(b)(iii)).
    ExperienceAdjustments,
    /// Insurance finance expenses: the unwind of the present value and the
    /// accretion of the CSM.
    FinanceExpenses,
    /// Premiums received.
    PremiumsReceived,
    /// Claims and other fulfilment expenses paid, investment components
    /// included.
    ClaimsAndExpensesPaid,
    /// Insurance acquisition cash flows paid.
    AcquisitionPaid,
    /// The balances at the end of the period.
    Closing,
}

impl ComponentLine {
    /// The line's name, as the front ends report it (`"opening"`).
    pub fn name(self) -> &'static str {
        match self {
            Self::Opening => "opening",
            Self::NewContracts => "new_contracts",
            Self::FutureService => "future_service",
            Self::CsmRecognised => "csm_recognised",
            Self::RiskExpired => "risk_expired",
            Self::ExperienceAdjustments => "experience_adjustments",
            Self::FinanceExpenses => "finance_expenses",
            Self::PremiumsReceived => "premiums_received",
            Self::ClaimsAndExpensesPaid => "claims_and_expenses_paid",
            Self::AcquisitionPaid => "acquisition_paid",
            Self::Closing => "closing",
        }
    }
}

/// One row of the reconciliation by measurement component.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComponentRow {
    /// Which line.
    pub line: ComponentLine,
    /// The present value of future cash flows.
    pub present_value: f64,
    /// The RA.
    pub risk_adjustment: f64,
    /// The CSM.
    pub csm: f64,
}

impl ComponentRow {
    /// The row's effect on the liability.
    pub fn total(&self) -> f64 {
        self.present_value + self.risk_adjustment + self.csm
    }
}

/// A line of the reconciliation by remaining coverage and incurred claims
/// (paragraph 100).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoverageLine {
    /// The balances at the start of the period.
    Opening,
    /// Insurance revenue (paragraph 103(a)).
    InsuranceRevenue,
    /// Claims and other expenses incurred, less the loss component's share
    /// of the expected release (paragraph 103(b)(i)).
    IncurredClaims,
    /// Changes that relate to past service, the changes in the fulfilment
    /// cash flows of the liability for incurred claims (paragraph
    /// 103(b)(iii)); under the premium allocation approach only.
    PastService,
    /// Amortisation of insurance acquisition cash flows (paragraph 103(b)(ii)).
    AcquisitionAmortisation,
    /// Losses on onerous groups (paragraph 103(b)(iv)), new contracts
    /// included.
    OnerousLosses,
    /// Reversals of losses on onerous groups.
    LossReversals,
    /// Investment components, moved from the remaining coverage to the
    /// incurred claims (paragraph 103(c)).
    InvestmentComponents,
    /// Insurance finance expenses.
    FinanceExpenses,
    /// Premiums received.
    PremiumsReceived,
    /// Insurance acquisition cash flows paid.
    AcquisitionPaid,
    /// Claims and other fulfilment expenses paid, investment components
    /// included.
    ClaimsAndExpensesPaid,
    /// The balances at the end of the period.
    Closing,
}

impl CoverageLine {
    /// The line's name, as the front ends report it (`"opening"`).
    pub fn name(self) -> &'static str {
        match self {
            Self::Opening => "opening",
            Self::InsuranceRevenue => "insurance_revenue",
            Self::IncurredClaims => "incurred_claims",
            Self::PastService => "past_service",
            Self::AcquisitionAmortisation => "acquisition_amortisation",
            Self::OnerousLosses => "onerous_losses",
            Self::LossReversals => "loss_reversals",
            Self::InvestmentComponents => "investment_components",
            Self::FinanceExpenses => "finance_expenses",
            Self::PremiumsReceived => "premiums_received",
            Self::AcquisitionPaid => "acquisition_paid",
            Self::ClaimsAndExpensesPaid => "claims_and_expenses_paid",
            Self::Closing => "closing",
        }
    }
}

/// One row of the reconciliation by remaining coverage and incurred claims.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoverageRow {
    /// Which line.
    pub line: CoverageLine,
    /// The liability for remaining coverage excluding the loss component.
    pub excluding_loss_component: f64,
    /// The loss component.
    pub loss_component: f64,
    /// The liability for incurred claims.
    pub incurred_claims: f64,
}

impl CoverageRow {
    /// The row's effect on the liability.
    pub fn total(&self) -> f64 {
        self.excluding_loss_component + self.loss_component + self.incurred_claims
    }
}

/// Insurance revenue by what it releases (B121 to B124).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Revenue {
    /// The claims and expenses expected for the period, investment
    /// components excluded, less the loss component's share.
    pub expected_claims_and_expenses: f64,
    /// The RA released for the risk that expired, less the loss component's
    /// share.
    pub risk_adjustment_released: f64,
    /// The CSM recognised for the service of the period.
    pub csm_released: f64,
    /// The recovery of insurance acquisition cash flows (B125).
    pub acquisition_recovered: f64,
    /// Experience adjustments of premiums for current or past service.
    pub premium_experience: f64,
}

impl Revenue {
    /// The insurance revenue of the period.
    pub fn total(&self) -> f64 {
        self.expected_claims_and_expenses
            + self.risk_adjustment_released
            + self.csm_released
            + self.acquisition_recovered
            + self.premium_experience
    }
}

/// One period of a group: its reconciliations and its profit or loss.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupPeriod {
    /// The period, from 1.
    pub period: usize,
    /// The reconciliation by measurement component (paragraph 101), from
    /// `Opening` to `Closing`.
    pub by_component: Vec<ComponentRow>,
    /// The reconciliation by remaining coverage and incurred claims
    /// (paragraph 100), from `Opening` to `Closing`.
    pub by_coverage: Vec<CoverageRow>,
    /// Insurance revenue by what it releases.
    pub revenue: Revenue,
    /// Claims and other expenses incurred, investment components excluded,
    /// less the loss component's share of the expected release.
    pub incurred_claims: f64,
    /// Amortisation of insurance acquisition cash flows, equal to their
    /// recovery in revenue.
    pub acquisition_amortisation: f64,
    /// Losses on onerous groups recognised in the period, at recognition
    /// included.
    pub onerous_losses: f64,
    /// Reversals of such losses.
    pub loss_reversals: f64,
    /// Insurance finance expenses: the unwind of the present value and the
    /// accretion of the CSM, the effect of changes in the current curve and
    /// in financial assumptions included (B97(a)), in profit or loss and OCI
    /// together.
    pub finance_expenses: f64,
    /// The part of `finance_expenses` in other comprehensive income under
    /// the OCI option, nil without it.
    pub finance_expenses_in_oci: f64,
    /// The loss component's share of the period's release, finance expense
    /// included (nil when the group is not onerous at the start of the
    /// period).
    pub loss_component_share: f64,
    /// The balances at the end of the period.
    pub closing: Balances,
}

impl GroupPeriod {
    /// Insurance revenue.
    pub fn insurance_revenue(&self) -> f64 {
        self.revenue.total()
    }

    /// Insurance service expenses: incurred claims, acquisition amortisation,
    /// and losses less reversals.
    pub fn insurance_service_expenses(&self) -> f64 {
        self.incurred_claims + self.acquisition_amortisation + self.onerous_losses
            - self.loss_reversals
    }

    /// Insurance service result, revenue less service expenses.
    pub fn insurance_service_result(&self) -> f64 {
        self.insurance_revenue() - self.insurance_service_expenses()
    }

    /// Insurance finance expenses in profit or loss.
    pub fn finance_expenses_in_profit(&self) -> f64 {
        self.finance_expenses - self.finance_expenses_in_oci
    }

    /// Profit or loss of the group: the service result less the finance
    /// expenses in profit or loss.
    pub fn profit(&self) -> f64 {
        self.insurance_service_result() - self.finance_expenses_in_profit()
    }

    /// Other comprehensive income of the group, the finance expenses in OCI
    /// with their sign turned.
    pub fn other_comprehensive_income(&self) -> f64 {
        -self.finance_expenses_in_oci
    }

    /// The reconciliation row by measurement component of a line.
    pub fn component(&self, line: ComponentLine) -> Option<&ComponentRow> {
        self.by_component.iter().find(|r| r.line == line)
    }

    /// The reconciliation row by remaining coverage of a line.
    pub fn coverage(&self, line: CoverageLine) -> Option<&CoverageRow> {
        self.by_coverage.iter().find(|r| r.line == line)
    }
}

/// A group of insurance contracts under the general measurement model.
#[derive(Debug, Clone, PartialEq)]
pub struct Group {
    curve: DiscountCurve,
    options: GroupOptions,
    /// Periods rolled forward.
    period: usize,
    /// The expected cash flows as at the last period end (or recognition).
    view: ExpectedCashFlows,
    balances: Balances,
    /// The coverage units of the remaining periods, the next first.
    coverage_units: Vec<f64>,
    /// Acquisition cash flows paid to date, and recovered in revenue to date.
    acquisition_paid: f64,
    acquisition_recovered: f64,
    /// The balances recognised, reported in the first period.
    recognised: Option<Balances>,
    /// The allocation's crediting rates of the remaining periods, the next
    /// first (nil under the effective yield, empty under the locked-in
    /// curve), and its constant factor `K`: period `k` accretes at
    /// `(1 + crediting[k]) K - 1`.
    crediting: Vec<f64>,
    allocation_factor: f64,
}

impl Group {
    /// Recognise a group (paragraphs 38 and 47): its expected cash flows from
    /// the first period of coverage, its RA, and the curve at recognition,
    /// which stays the locked-in curve.
    ///
    /// A net inflow gives a CSM; a net outflow is a loss, the loss component.
    /// Fails when the cash flows are not finite or of different lengths,
    /// when the RA is negative, or when the coverage units do not fit.
    pub fn recognise(
        expected: ExpectedCashFlows,
        risk_adjustment: f64,
        curve: DiscountCurve,
        options: GroupOptions,
    ) -> Result<Self> {
        expected.validate()?;
        check_ra(risk_adjustment)?;
        if !(options.period_years.is_finite() && options.period_years > 0.0) {
            return Err(Error::InvalidSetting {
                name: "period_years",
                value: options.period_years,
                expected: "finite and positive",
            });
        }
        let coverage_units = match &options.coverage_units {
            Some(units) => units.clone(),
            None => vec![1.0; expected.periods()],
        };
        check_units(&coverage_units, "coverage_units")?;
        if coverage_units.len() != expected.periods() {
            return Err(Error::LengthMismatch {
                column: "coverage_units".into(),
                expected: expected.periods(),
                found: coverage_units.len(),
            });
        }
        if coverage_units.iter().sum::<f64>() <= 0.0 {
            return Err(invalid("the group provides no coverage units"));
        }
        let crediting = match (options.allocation, &options.crediting_rates) {
            (FinanceAllocation::LockedIn, None) => Vec::new(),
            (FinanceAllocation::EffectiveYield, None) => vec![0.0; expected.periods()],
            (FinanceAllocation::ProjectedCrediting, Some(rates)) => {
                check_crediting(rates, expected.periods())?;
                rates.clone()
            }
            (FinanceAllocation::ProjectedCrediting, None) => {
                return Err(invalid(
                    "the projected crediting allocation needs crediting rates",
                ));
            }
            (_, Some(_)) => {
                return Err(invalid(
                    "crediting rates apply to the projected crediting allocation only",
                ));
            }
        };
        if options.allocation != FinanceAllocation::LockedIn && !options.oci {
            return Err(invalid(format!(
                "the {} allocation applies under the OCI option",
                options.allocation.name()
            )));
        }
        let mut group = Self {
            curve,
            options,
            period: 0,
            view: expected,
            balances: Balances::default(),
            coverage_units,
            acquisition_paid: 0.0,
            acquisition_recovered: 0.0,
            recognised: None,
            crediting,
            allocation_factor: 1.0,
        };
        let pv = group.present_value(&group.view, 0.0);
        if group.options.allocation != FinanceAllocation::LockedIn {
            // The rates whose present value is that at the locked-in curve
            // (IE160, IE169), from the locked-in rate of the first period.
            let guess = group.factor(0.0) / group.factor(group.options.period_years);
            group.allocation_factor = solve_factor(&group.view, &group.crediting, pv, guess)?;
        }
        let fcf = pv + risk_adjustment;
        let balances = Balances {
            present_value: pv,
            present_value_locked_in: pv,
            present_value_allocated: pv,
            risk_adjustment,
            csm: (-fcf).max(0.0),
            loss_component: fcf.max(0.0),
        };
        group.balances = balances;
        group.recognised = Some(balances);
        Ok(group)
    }

    /// The balances after the last period rolled forward (at recognition
    /// before the first).
    pub fn balances(&self) -> Balances {
        self.balances
    }

    /// The periods rolled forward.
    pub fn period(&self) -> usize {
        self.period
    }

    /// The expected cash flows as at the last period end.
    pub fn expected(&self) -> &ExpectedCashFlows {
        &self.view
    }

    /// The next period's cash flows as expected, for a period in which
    /// everything happens as expected.
    pub fn as_expected(&self) -> ActualCashFlows {
        let v = &self.view;
        ActualCashFlows {
            premiums: ExpectedCashFlows::at(&v.premiums, 0),
            premiums_for_future_service: 0.0,
            claims: ExpectedCashFlows::at(&v.claims, 0),
            expenses: ExpectedCashFlows::at(&v.expenses, 0),
            acquisition: ExpectedCashFlows::at(&v.acquisition, 0),
            investment_component: ExpectedCashFlows::at(&v.investment_component, 0),
        }
    }

    /// Add contracts to the group within its cohort's year (paragraph 28,
    /// B73; decision 6), at the current period end (at recognition before
    /// the first period): their expected cash flows from the next period,
    /// their RA, the curve at their recognition (maturities from the period
    /// end) and their coverage units by future period.
    ///
    /// The contracts are measured at their own curve, as at initial
    /// recognition (paragraph 38): a net inflow adds to the CSM, a net
    /// outflow is an onerous loss that adds to the loss component, both
    /// reported on the next period's new-contracts line. The group's
    /// locked-in curve becomes the weighted average of its own and the new
    /// contracts' (B72(b), B73): from the period end on, each step's
    /// log-growth is the average of the two curves', weighted by the
    /// present values of the claims and expenses of the contracts already
    /// in the group and of those added. The group's present value at the
    /// locked-in curve is measured again at the average; the change is
    /// insurance finance income or expense, and the CSM accretes at the
    /// average from then on. The present value at the allocation's rates
    /// ([`Balances::present_value_allocated`]) adds the contracts' own
    /// measurement, as the current one does, so the accumulated OCI does not
    /// move when they join. From then on it accretes at the average curve's
    /// rates times a constant `K`, set so that it is the present value of
    /// the group's cash flows at those rates: under [`GroupOptions::oci`]
    /// the finance expense in profit or loss is the accretion at these
    /// rates, period by period, so the difference between the group's two
    /// measurements runs off over its remaining life rather than in one
    /// period, the rest of the finance expense is in OCI, and the periods'
    /// OCI sums to nil when the group expires (B130(b)).
    ///
    /// Fails when the contracts are added a year or more after the group's
    /// recognition (paragraph 22), when the cash flows' timings differ from
    /// the group's, when the inputs are not finite, the RA negative or the
    /// coverage units of a different length from the cash flows, when no
    /// constant `K` gives the allocated present value for the group's cash
    /// flows, and under the effective yield or projected crediting
    /// allocations. A failed addition leaves the group as it was.
    pub fn add_contracts(
        &mut self,
        expected: ExpectedCashFlows,
        risk_adjustment: f64,
        curve: &DiscountCurve,
        coverage_units: Vec<f64>,
    ) -> Result<()> {
        expected.validate()?;
        check_ra(risk_adjustment)?;
        check_units(&coverage_units, "coverage_units")?;
        if coverage_units.len() != expected.periods() {
            return Err(Error::LengthMismatch {
                column: "coverage_units".into(),
                expected: expected.periods(),
                found: coverage_units.len(),
            });
        }
        if self.options.allocation != FinanceAllocation::LockedIn {
            return Err(invalid(format!(
                "contracts cannot be added under the {} allocation",
                self.options.allocation.name()
            )));
        }
        let v = &self.view;
        if expected.premium_timing != v.premium_timing
            || expected.claim_timing != v.claim_timing
            || expected.acquisition_timing != v.acquisition_timing
        {
            return Err(invalid(
                "the added contracts' cash flow timings differ from the group's",
            ));
        }
        let l = self.options.period_years;
        let s = self.period as f64 * l;
        if s >= 1.0 - 1e-9 {
            return Err(invalid(format!(
                "contracts are added {s} years after the group's recognition, \
                 not within its cohort's year"
            )));
        }

        // The added contracts at their own curve, at the period end.
        let own = |t: f64| curve.factor(t - s);
        let flows: Vec<(f64, f64)> = self.flows(&expected, s).collect();
        let pv_new: f64 = flows.iter().map(|&(u, cf)| cf * own(u)).sum();
        let outflows = |view: &ExpectedCashFlows, factor: &dyn Fn(f64) -> f64| -> f64 {
            (0..view.periods())
                .map(|k| {
                    let u = s + (k as f64 + view.claim_timing.offset()) * l;
                    (view.claims[k] + view.expenses[k]).abs() * factor(u)
                })
                .sum()
        };
        let w_new = outflows(&expected, &own);
        let w_old = outflows(&self.view, &|u| self.factor(u) / self.factor(s));
        let fcf = pv_new + risk_adjustment;
        let added = Balances {
            present_value: pv_new,
            present_value_locked_in: pv_new,
            present_value_allocated: pv_new,
            risk_adjustment,
            csm: (-fcf).max(0.0),
            loss_component: fcf.max(0.0),
        };

        // The weighted-average locked-in curve, on steps of a quarter period
        // to the later of the two horizons and a year beyond.
        let horizon = expected.periods().max(self.view.periods()) as f64 * l + 1.0;
        let step = l / 4.0;
        let weight = if w_old + w_new > 0.0 {
            w_new / (w_old + w_new)
        } else {
            0.5
        };
        let mut maturities = Vec::new();
        let mut rates = Vec::new();
        let steps = ((s + horizon) / step).round() as usize;
        let before = (s / step).round() as usize;
        let mut log_factor_s = 0.0;
        let mut log_factor = 0.0;
        for j in 1..=steps {
            let t = j as f64 * step;
            if j <= before {
                log_factor = self.factor(t).ln();
                log_factor_s = log_factor;
            } else {
                let a = t - step;
                let old = (self.factor(t) / self.factor(a)).ln();
                let new = (own(t) / own(a.max(s))).ln();
                log_factor += (1.0 - weight) * old + weight * new;
            }
            maturities.push(t);
            rates.push((-log_factor / t).exp_m1());
        }
        debug_assert!(s == 0.0 || (self.factor(s).ln() - log_factor_s).abs() < 1e-9);
        let blended = DiscountCurve::spot(&maturities, &rates)?;

        // The group with the contracts, its locked-in present value at the
        // average curve.
        let pad = |a: &[f64], b: &[f64]| -> Vec<f64> {
            (0..a.len().max(b.len()))
                .map(|k| ExpectedCashFlows::at(a, k) + ExpectedCashFlows::at(b, k))
                .collect()
        };
        let view = ExpectedCashFlows {
            premiums: pad(&v.premiums, &expected.premiums),
            claims: pad(&v.claims, &expected.claims),
            expenses: pad(&v.expenses, &expected.expenses),
            acquisition: pad(&v.acquisition, &expected.acquisition),
            investment_component: pad(&v.investment_component, &expected.investment_component),
            ..v.clone()
        };
        let units = pad(&self.coverage_units, &coverage_units);
        let locked_in: f64 = self
            .flows(&view, s)
            .map(|(u, cf)| cf * blended.factor(u) / blended.factor(s))
            .sum();
        // The present value at the allocation's rates adds the contracts at
        // their own curve, as the current one does, so the accumulated OCI
        // does not move when they join. It accretes from then on at the
        // average curve's rates times a constant `K` that makes it the
        // present value of the group's cash flows, so the difference from
        // the locked-in present value runs off in profit or loss over the
        // group's remaining life rather than at once, and the periods' OCI
        // sums to nil (B130(b)).
        let allocated = self.balances.present_value_allocated + added.present_value_allocated;
        let tolerance = 1e-9 * allocated.abs().max(1.0);
        let allocation_factor = if (allocated - locked_in).abs() <= tolerance {
            1.0
        } else {
            let rates = curve_rates(&blended, s, l, view.periods());
            solve_factor(&view, &rates, allocated, self.allocation_factor)?
        };
        self.curve = blended;
        self.view = view;
        self.coverage_units = units;
        self.allocation_factor = allocation_factor;
        let b = &mut self.balances;
        b.present_value += added.present_value;
        b.present_value_locked_in = locked_in;
        b.present_value_allocated = allocated;
        b.risk_adjustment += added.risk_adjustment;
        b.csm += added.csm;
        b.loss_component += added.loss_component;
        self.recognised = Some(match self.recognised {
            Some(r) => r.plus(&added),
            None => added,
        });
        Ok(())
    }

    /// The locked-in curve: the curve at recognition, or the weighted
    /// average after [`Group::add_contracts`].
    pub fn locked_in_curve(&self) -> &DiscountCurve {
        &self.curve
    }

    /// The discount factor at `t` years of the locked-in curve.
    fn factor(&self, t: f64) -> f64 {
        self.curve.factor(t)
    }

    /// The present value at `at` of a view taken at `at`, at a current curve
    /// whose maturities run from `at`.
    fn present_value_at(&self, view: &ExpectedCashFlows, at: f64, curve: &DiscountCurve) -> f64 {
        self.flows(view, at)
            .map(|(u, cf)| cf * curve.factor(u - at))
            .sum()
    }

    /// The present value at time `at` (years) of a view taken at `at`.
    fn present_value(&self, view: &ExpectedCashFlows, at: f64) -> f64 {
        self.flows(view, at)
            .map(|(u, cf)| cf * self.factor(u) / self.factor(at))
            .sum()
    }

    /// The present value at `at` of a view's future claims and expenses,
    /// investment components excluded: the base of the loss component's share.
    fn service_outflows(&self, view: &ExpectedCashFlows, at: f64) -> f64 {
        let l = self.options.period_years;
        (0..view.periods())
            .map(|k| {
                let u = at + (k as f64 + view.claim_timing.offset()) * l;
                (view.claims[k] + view.expenses[k] - view.investment_component[k]) * self.factor(u)
                    / self.factor(at)
            })
            .sum()
    }

    /// A view's net outflows with their times in years, for a view at `at`.
    fn flows<'a>(
        &self,
        view: &'a ExpectedCashFlows,
        at: f64,
    ) -> impl Iterator<Item = (f64, f64)> + 'a {
        let l = self.options.period_years;
        let (tp, tc, ta) = (
            view.premium_timing.offset(),
            view.claim_timing.offset(),
            view.acquisition_timing.offset(),
        );
        (0..view.periods()).flat_map(move |k| {
            let s = at + k as f64 * l;
            [
                (s + tp * l, -view.premiums[k]),
                (s + tc * l, view.claims[k] + view.expenses[k]),
                (s + ta * l, view.acquisition[k]),
            ]
        })
    }

    /// The rates per period at which the allocation of
    /// [`GroupOptions::allocation`] accretes the present value in profit or
    /// loss over the remaining periods, the next first: the effective yield
    /// in each (IFRS 17 Example 15A's 7.42% after the change), or the
    /// crediting rates times the constant, `(1 + c) K - 1`. Empty under the
    /// locked-in allocation, also after [`Group::add_contracts`], whose
    /// constant multiplies the averaged locked-in curve's rates.
    pub fn allocation_rates(&self) -> Vec<f64> {
        self.crediting
            .iter()
            .map(|c| (1.0 + c) * self.allocation_factor - 1.0)
            .collect()
    }

    /// The period's allocation under B132(a): the carrying amount at the
    /// opening rates carried to the period end, the constant set afresh so
    /// that it accretes to the cash flows as revised for the period's
    /// financial assumptions (IE162, IE169), and the closing view's present
    /// value at the new rates; with the new crediting rates and constant.
    fn allocate(
        &self,
        allocation: FinanceAllocation,
        view: &ExpectedCashFlows,
        inputs: &PeriodInputs,
        start: f64,
    ) -> Result<(f64, Vec<f64>, f64)> {
        let rates = match (&inputs.crediting_rates, allocation) {
            (None, _) => self.crediting.clone(),
            (Some(rates), FinanceAllocation::ProjectedCrediting) => {
                check_crediting(rates, inputs.expected.periods() + 1)?;
                rates.clone()
            }
            (Some(_), _) => {
                return Err(invalid(
                    "crediting rates apply to the projected crediting allocation only",
                ));
            }
        };
        let (&now, later) = rates
            .split_first()
            .ok_or_else(|| invalid("the allocation has no rate for the period"))?;
        let mut later = later.to_vec();
        let periods = inputs
            .expected
            .periods()
            .max(view.periods().saturating_sub(1));
        if allocation == FinanceAllocation::EffectiveYield {
            later.resize(periods, 0.0);
        } else if later.len() < periods {
            return Err(invalid(format!(
                "the crediting rates cover {} periods after this one, the cash flows {periods}",
                later.len()
            )));
        }
        let g = (1.0 + now) * self.allocation_factor;
        let carried = start * g
            - self
                .flows(view, 0.0)
                .take(3)
                .map(|(u, cf)| cf * g.powf(1.0 - u / self.options.period_years))
                .sum::<f64>();
        let remaining = view.after_first();
        let factor = if remaining.has_flows() {
            solve_factor(&remaining, &later, carried, self.allocation_factor)?
        } else {
            self.allocation_factor
        };
        let closing = present_value_allocated(&inputs.expected, &later, factor);
        Ok((closing, later, factor))
    }

    /// Roll the group forward over one period: what happened in it and the
    /// view at its end.
    ///
    /// Fails when the inputs are not finite, the RA is negative, the
    /// coverage has ended, or the revised coverage units do not fit.
    pub fn roll_forward(&mut self, inputs: &PeriodInputs) -> Result<GroupPeriod> {
        inputs.expected.validate()?;
        check_ra(inputs.risk_adjustment)?;
        if let Some(revised) = &inputs.financial_revision {
            revised.validate()?;
            if revised.periods() != self.view.periods() {
                return Err(invalid(format!(
                    "the financial revision has {} periods, the opening view {}",
                    revised.periods(),
                    self.view.periods()
                )));
            }
        }
        let actual = inputs.actual;
        for (name, v) in [
            ("premiums", actual.premiums),
            (
                "premiums_for_future_service",
                actual.premiums_for_future_service,
            ),
            ("claims", actual.claims),
            ("expenses", actual.expenses),
            ("acquisition", actual.acquisition),
            ("investment_component", actual.investment_component),
        ] {
            if !v.is_finite() {
                return Err(invalid(format!("the actual {name} are not finite")));
            }
        }
        let Some((&cu, later)) = self.coverage_units.split_first() else {
            return Err(invalid("the group's coverage has ended"));
        };
        let future_units = match &inputs.future_coverage_units {
            Some(units) => {
                check_units(units, "future_coverage_units")?;
                units.clone()
            }
            None => later.to_vec(),
        };
        let later_units: f64 = future_units.iter().sum();
        if cu + later_units <= 0.0 {
            return Err(invalid(
                "no coverage units are left for this period or later ones",
            ));
        }

        let l = self.options.period_years;
        let s = self.period as f64 * l;
        let e = s + l;
        let growth = self.factor(s) / self.factor(e) - 1.0;
        let accretion_growth = match &self.options.accretion_curve {
            Some(c) => c.factor(s) / c.factor(e) - 1.0,
            None => growth,
        };
        // The period's expected flows come from the view revised for
        // financial assumptions, whose effect is a finance effect.
        let view = inputs.financial_revision.as_ref().unwrap_or(&self.view);

        // Opening, and the balances recognised since the last period end:
        // the group's in the first period, contracts added in any
        // (`add_contracts`).
        let start = self.balances;
        let new = self.recognised.take();
        let opening = match new {
            Some(b) => start.less(&b),
            None => start,
        };
        let revision = match &inputs.financial_revision {
            Some(revised) => self.present_value(revised, s) - start.present_value_locked_in,
            None => 0.0,
        };
        let start_locked_in = start.present_value_locked_in + revision;

        // The opening view's flows in this period, and their unwind.
        let l0 = |stream: &[f64]| ExpectedCashFlows::at(stream, 0);
        let exp_premiums = l0(&view.premiums);
        let exp_claims = l0(&view.claims) + l0(&view.expenses);
        let exp_investment = l0(&view.investment_component);
        let in_period: Vec<(f64, f64)> = self
            .flows(view, s)
            .take(3)
            .filter(|&(_, cf)| cf != 0.0)
            .collect();
        let finance_locked_in = start_locked_in * growth
            - in_period
                .iter()
                .map(|&(u, cf)| cf * (self.factor(u) / self.factor(e) - 1.0))
                .sum::<f64>();
        let accretion = start.csm * accretion_growth;

        // The RA released, and the acquisition cash flows recovered.
        let ra_released = inputs
            .risk_adjustment_released
            .unwrap_or(start.risk_adjustment * cu / (cu + later_units));
        if !ra_released.is_finite() {
            return Err(invalid("the RA released is not finite"));
        }
        let acquisition_total = self.acquisition_paid
            + actual.acquisition
            + inputs.expected.acquisition.iter().sum::<f64>();
        let acquisition_recovered = inputs
            .acquisition_recovered
            .unwrap_or((acquisition_total - self.acquisition_recovered) * cu / (cu + later_units));
        if !acquisition_recovered.is_finite() {
            return Err(invalid(
                "the acquisition cash flows recovered are not finite",
            ));
        }

        // The loss component's share of the release (paragraphs 50(a), 51).
        let release = exp_claims - exp_investment;
        let base = self.service_outflows(view, s) + start.risk_adjustment;
        let share = if start.loss_component > NIL && base > 0.0 {
            (start.loss_component / base).min(1.0)
        } else {
            0.0
        };
        // The finance expense allocated is the unwind of the base, so that the
        // loss component runs off with the base by the end of the coverage.
        let base_unwind = self.service_outflows(view, s) * growth
            - (exp_claims - exp_investment)
                * (self.factor(s + view.claim_timing.offset() * l) / self.factor(e) - 1.0);
        let lc_finance = share * base_unwind;
        let mut lc_release = share * (release + ra_released);
        let lc_after = start.loss_component + lc_finance - lc_release;
        if lc_after < 0.0 {
            lc_release += lc_after;
        }
        let lc_after = (start.loss_component + lc_finance - lc_release).max(0.0);

        // Cash flows and experience adjustments.
        let paid = actual.claims + actual.expenses;
        let cash = actual.premiums - paid - actual.acquisition;
        let premium_difference = actual.premiums - exp_premiums;
        let premium_current = premium_difference - actual.premiums_for_future_service;
        let experience = (paid - exp_claims) - premium_current;

        // Changes for future service, at the locked-in curve (B96); the
        // current curve's effect on them, and on everything else, is finance
        // (B97(a)): the finance row is what the current measurement leaves.
        let closing_locked_in = self.present_value(&inputs.expected, e);
        let future_pv =
            closing_locked_in - (start_locked_in + finance_locked_in + cash + experience);
        let closing_pv = match &inputs.current_curve {
            Some(curve) => self.present_value_at(&inputs.expected, e, curve),
            None => closing_locked_in,
        };
        let finance_pv = closing_pv - (start.present_value + future_pv + cash + experience);
        // The present value at the allocation's rates, whose change less
        // the changes for future service and the cash flows is the finance
        // expense in profit or loss (B131, B132(a)).
        let (closing_allocated, crediting, allocation_factor) = match self.options.allocation {
            // After an addition at another curve, the average curve's rates
            // times the constant `K` that `add_contracts` set.
            FinanceAllocation::LockedIn if self.allocation_factor != 1.0 => {
                let rates = curve_rates(&self.curve, e, l, inputs.expected.periods());
                (
                    present_value_allocated(&inputs.expected, &rates, self.allocation_factor),
                    Vec::new(),
                    self.allocation_factor,
                )
            }
            FinanceAllocation::LockedIn => (closing_locked_in, Vec::new(), 1.0),
            allocation => self.allocate(allocation, view, inputs, start.present_value_allocated)?,
        };
        let finance_pv_in_oci = if self.options.oci {
            finance_pv
                - (closing_allocated
                    - start.present_value_allocated
                    - future_pv
                    - cash
                    - experience)
        } else {
            0.0
        };
        let future_ra = inputs.risk_adjustment - (start.risk_adjustment - ra_released);
        let change = future_pv + future_ra;
        let csm_before = start.csm + accretion;
        let (mut csm, mut lc) = (csm_before, lc_after);
        let (mut loss, mut reversal) = (0.0, 0.0);
        if change > 0.0 {
            if lc > NIL {
                lc += change;
                loss = change;
            } else if change > csm {
                loss = change - csm;
                lc = loss;
                csm = 0.0;
            } else {
                csm -= change;
            }
        } else {
            let gain = -change;
            reversal = gain.min(lc);
            lc -= reversal;
            csm += gain - reversal;
        }

        // The CSM released for the service of the period (B119).
        let weights: f64 = if self.options.discount_coverage_units {
            future_units
                .iter()
                .enumerate()
                .map(|(k, u)| u * self.factor(e + (k + 1) as f64 * l) / self.factor(e))
                .sum()
        } else {
            later_units
        };
        let csm_adjustment = csm - csm_before;
        let csm_released = csm * cu / (cu + weights);
        csm -= csm_released;

        // The loss component is a part of the fulfilment cash flows and never
        // exceeds them; what is left beyond them is released with the rest.
        let excess = lc - closing_pv_ra(closing_pv, inputs.risk_adjustment);
        if lc > NIL && excess > 0.0 {
            lc -= excess;
            lc_release += excess;
        }

        let closing = Balances {
            present_value: closing_pv,
            present_value_locked_in: closing_locked_in,
            present_value_allocated: closing_allocated,
            risk_adjustment: inputs.risk_adjustment,
            csm,
            loss_component: if lc > NIL { lc } else { 0.0 },
        };
        let new_loss = new.map_or(0.0, |b| b.loss_component);
        let finance = finance_pv + accretion;
        let revenue = Revenue {
            expected_claims_and_expenses: release - lc_release * release_part(release, ra_released),
            risk_adjustment_released: ra_released
                - lc_release * (1.0 - release_part(release, ra_released)),
            csm_released,
            acquisition_recovered,
            premium_experience: premium_current,
        };
        let incurred = paid - actual.investment_component - lc_release;

        let mut by_component = vec![row(
            ComponentLine::Opening,
            opening.present_value,
            opening.risk_adjustment,
            opening.csm,
        )];
        if let Some(b) = new {
            by_component.push(row(
                ComponentLine::NewContracts,
                b.present_value,
                b.risk_adjustment,
                b.csm,
            ));
        }
        by_component.extend([
            row(
                ComponentLine::FutureService,
                future_pv,
                future_ra,
                csm_adjustment,
            ),
            row(ComponentLine::CsmRecognised, 0.0, 0.0, -csm_released),
            row(ComponentLine::RiskExpired, 0.0, -ra_released, 0.0),
            row(ComponentLine::ExperienceAdjustments, experience, 0.0, 0.0),
            row(ComponentLine::FinanceExpenses, finance_pv, 0.0, accretion),
            row(ComponentLine::PremiumsReceived, actual.premiums, 0.0, 0.0),
            row(ComponentLine::ClaimsAndExpensesPaid, -paid, 0.0, 0.0),
            row(
                ComponentLine::AcquisitionPaid,
                -actual.acquisition,
                0.0,
                0.0,
            ),
            row(
                ComponentLine::Closing,
                closing.present_value,
                closing.risk_adjustment,
                closing.csm,
            ),
        ]);

        let cov = |line, x, lc, lic| CoverageRow {
            line,
            excluding_loss_component: x,
            loss_component: lc,
            incurred_claims: lic,
        };
        let by_coverage = vec![
            cov(
                CoverageLine::Opening,
                opening.excluding_loss_component(),
                opening.loss_component,
                0.0,
            ),
            cov(CoverageLine::InsuranceRevenue, -revenue.total(), 0.0, 0.0),
            cov(
                CoverageLine::IncurredClaims,
                0.0,
                -lc_release,
                paid - actual.investment_component,
            ),
            cov(
                CoverageLine::AcquisitionAmortisation,
                acquisition_recovered,
                0.0,
                0.0,
            ),
            cov(CoverageLine::OnerousLosses, 0.0, new_loss + loss, 0.0),
            cov(CoverageLine::LossReversals, 0.0, -reversal, 0.0),
            cov(
                CoverageLine::InvestmentComponents,
                -actual.investment_component,
                0.0,
                actual.investment_component,
            ),
            cov(
                CoverageLine::FinanceExpenses,
                finance - lc_finance,
                lc_finance,
                0.0,
            ),
            cov(CoverageLine::PremiumsReceived, actual.premiums, 0.0, 0.0),
            cov(CoverageLine::AcquisitionPaid, -actual.acquisition, 0.0, 0.0),
            cov(CoverageLine::ClaimsAndExpensesPaid, 0.0, 0.0, -paid),
            cov(
                CoverageLine::Closing,
                closing.excluding_loss_component(),
                closing.loss_component,
                0.0,
            ),
        ];

        self.period += 1;
        self.view = inputs.expected.clone();
        self.balances = closing;
        self.coverage_units = future_units;
        self.acquisition_paid += actual.acquisition;
        self.acquisition_recovered += acquisition_recovered;
        self.crediting = crediting;
        self.allocation_factor = allocation_factor;

        Ok(GroupPeriod {
            period: self.period,
            by_component,
            by_coverage,
            revenue,
            incurred_claims: incurred,
            acquisition_amortisation: acquisition_recovered,
            onerous_losses: new_loss + loss,
            loss_reversals: reversal,
            finance_expenses: finance,
            finance_expenses_in_oci: finance_pv_in_oci,
            loss_component_share: share,
            closing,
        })
    }
}

/// The part of the loss component's release that falls on the expected
/// claims and expenses rather than on the RA.
fn release_part(release: f64, ra_released: f64) -> f64 {
    let total = release + ra_released;
    if total == 0.0 { 1.0 } else { release / total }
}

fn closing_pv_ra(present_value: f64, risk_adjustment: f64) -> f64 {
    (present_value + risk_adjustment).max(0.0)
}

fn row(line: ComponentLine, present_value: f64, risk_adjustment: f64, csm: f64) -> ComponentRow {
    ComponentRow {
        line,
        present_value,
        risk_adjustment,
        csm,
    }
}

fn check_ra(ra: f64) -> Result<()> {
    if ra.is_finite() && ra >= 0.0 {
        Ok(())
    } else {
        Err(invalid(format!(
            "the RA {ra} is not finite and non-negative"
        )))
    }
}

fn check_units(units: &[f64], name: &str) -> Result<()> {
    if let Some(k) = units.iter().position(|u| !(u.is_finite() && *u >= 0.0)) {
        return Err(invalid(format!(
            "{name}[{k}] is {}, not finite and non-negative",
            units[k]
        )));
    }
    Ok(())
}

mod json;
pub mod paa;
pub mod reinsurance;

#[cfg(test)]
mod tests;

/// The present value of a view at its valuation date at the allocation's
/// rates: period `k` grows by `(1 + crediting[k]) factor`, and a flow
/// within it is discounted by its offset.
fn present_value_allocated(view: &ExpectedCashFlows, crediting: &[f64], factor: f64) -> f64 {
    debug_assert!(crediting.len() >= view.periods());
    let mut accumulated = 1.0;
    let mut pv = 0.0;
    for (k, c) in crediting.iter().enumerate().take(view.periods()) {
        let g = (1.0 + c) * factor;
        let at = |off: f64| accumulated * g.powf(-off);
        pv += -view.premiums[k] * at(view.premium_timing.offset())
            + (view.claims[k] + view.expenses[k]) * at(view.claim_timing.offset())
            + view.acquisition[k] * at(view.acquisition_timing.offset());
        accumulated /= g;
    }
    pv
}

/// The rate of each of `periods` periods of `period_years` from `at` on a
/// curve: `factor(start) / factor(end) - 1`.
fn curve_rates(curve: &DiscountCurve, at: f64, period_years: f64, periods: usize) -> Vec<f64> {
    (0..periods)
        .map(|k| {
            let a = at + k as f64 * period_years;
            curve.factor(a) / curve.factor(a + period_years) - 1.0
        })
        .collect()
}

/// The constant `K` whose present value of a view at the allocation's rates
/// is `target`: the root nearest `guess` on a grid of growth factors from
/// a fall of 90% to a rise of 900% a period, refined by bisection.
fn solve_factor(
    view: &ExpectedCashFlows,
    crediting: &[f64],
    target: f64,
    guess: f64,
) -> Result<f64> {
    let f = |k: f64| present_value_allocated(view, crediting, k) - target;
    let grid: Vec<f64> = (0..=400)
        .map(|i| (0.1f64.ln() + i as f64 * 100f64.ln() / 400.0).exp())
        .collect();
    let mut best: Option<(f64, f64, f64)> = None;
    for w in grid.windows(2) {
        let (a, b) = (w[0], w[1]);
        let (fa, fb) = (f(a), f(b));
        if fa == 0.0 {
            return Ok(a);
        }
        if fa.signum() != fb.signum() {
            let distance = (a.ln() - guess.ln()).abs().min((b.ln() - guess.ln()).abs());
            if best.is_none_or(|(d, _, _)| distance < d) {
                best = Some((distance, a, b));
            }
        }
    }
    let Some((_, a, b)) = best else {
        return Err(invalid(format!(
            "no allocation rate gives the carrying amount {target} for the remaining cash flows"
        )));
    };
    let rising = f(b) > f(a);
    Ok(prospicio_math::roots::bisect(a, b, |k| {
        (f(k) < 0.0) == rising
    }))
}

fn check_crediting(rates: &[f64], periods: usize) -> Result<()> {
    if rates.len() < periods {
        return Err(invalid(format!(
            "the crediting rates cover {} periods, the cash flows {periods}",
            rates.len()
        )));
    }
    if rates.iter().any(|r| !(r.is_finite() && *r > -1.0)) {
        return Err(invalid("the crediting rates must be finite and above -1"));
    }
    Ok(())
}
