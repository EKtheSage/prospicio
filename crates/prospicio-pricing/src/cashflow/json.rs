//! The saved documents of the monthly patterns, `risk_rs.monthly_patterns`,
//! and of a deal's cash flow terms, `risk_rs.cashflow_terms` (#1320).
//!
//! The patterns are `{"written": [...], "earned": [...], "paid": [...]}`,
//! the object the deal run's document nests (`risk_rs.deal_run`), written
//! and read by the same functions. The terms hold every field of
//! [`CashflowTerms`], each rule an object and each option by its canonical
//! name (`Base::NAMES` and the like):
//!
//! ```text
//! {"premium": P, "commutation_month": T, "patterns": {...},
//!  "requirement": R, "commutation_requirement": R,
//!  "premium_flow": {"collected_rate", "deduct_commission", "lag",
//!                   "adjustments": [{"month", "written_rate", "less_commission", "base"}]},
//!  "funding": {"dates": D, "rule": {"kind": "shortfall"}
//!              or {"kind": "obligation-increase", "premium_offset", "reference"},
//!              "source"},
//!  "collateral_release": W, "interest": {"annual_yield", "basis"},
//!  "operating": {"opening_fixed", "opening_share", "expense_rate",
//!                "buffer": {"months", "paid", "expenses"}, "release": W,
//!                "fee": null or {"breakpoints", "slopes", "basis"}}}
//! ```
//!
//! with a requirement `R` = `{"terms": [{"base", "load"}], "floor", "limit":
//! null or {"trigger", "cap"}}`, dates `D` = `{"kind": "every", "months",
//! "first"}` or `{"kind": "months", "months": [...]}`, and a release `W` =
//! `{"kind": "monthly"}`, `{"kind": "at-commutation"}` or `{"kind": "at",
//! "dates": D}`. Reading rebuilds through [`MonthlyPatterns::new`],
//! [`CashflowTerms::new`], [`TieredFee::new`] and the check that
//! [`CashflowTerms::run`] makes, so a document of terms that would not run
//! is refused with that check's error.

use prospicio_core::Result;
use serde_json::{Map, Value, json};

use super::{
    Adjustment, AdjustmentBase, Base, Buffer, CashflowTerms, Dates, FeeBasis, Funding, FundingRule,
    FundingSource, Interest, InterestBasis, MonthlyPatterns, ObligationReference, Operating,
    PerformanceFee, PremiumFlow, Requirement, Term, Timing,
};
use crate::document::{
    body, boolean, child, envelope, field, float, floats, list, nums, object, optional, text,
    to_uint, uint, unknown,
};
use crate::returns::TieredFee;
use prospicio_prob::serial::json::num;

const PATTERNS_FORMAT: &str = "risk_rs.monthly_patterns";
const TERMS_FORMAT: &str = "risk_rs.cashflow_terms";

/// The patterns as the deal run's and the terms' documents nest them.
pub(crate) fn patterns_value(p: &MonthlyPatterns) -> Value {
    json!({
        "written": nums(&p.written),
        "earned": nums(&p.earned),
        "paid": nums(&p.paid),
    })
}

/// Patterns that [`patterns_value`] wrote, through [`MonthlyPatterns::new`].
pub(crate) fn patterns_from(v: &Value) -> Result<MonthlyPatterns> {
    let p = object(v, "patterns")?;
    MonthlyPatterns::new(
        floats(p, "written")?,
        floats(p, "earned")?,
        floats(p, "paid")?,
    )
}

/// The option under `key`, read by its type's `from_name`.
fn option<T: Copy>(
    o: &Map<String, Value>,
    key: &str,
    names: &[(&'static str, T)],
    from_name: fn(&str) -> Option<T>,
) -> Result<T> {
    let name = text(o, key)?;
    from_name(name).ok_or_else(|| {
        unknown(
            key,
            name,
            &names.iter().map(|(n, _)| *n).collect::<Vec<_>>(),
        )
    })
}

fn requirement_value(r: &Requirement) -> Value {
    json!({
        "terms": r.terms.iter().map(|t| json!({
            "base": t.base.name(),
            "load": num(t.load),
        })).collect::<Vec<_>>(),
        "floor": num(r.floor),
        "limit": r.limit.map(|l| json!({"trigger": num(l.trigger), "cap": num(l.cap)})),
    })
}

fn requirement_from(o: &Map<String, Value>) -> Result<Requirement> {
    let terms = list(o, "terms")?
        .iter()
        .map(|t| {
            let t = object(t, "terms")?;
            Ok(Term::new(
                option(t, "base", Base::NAMES, Base::from_name)?,
                float(t, "load")?,
            ))
        })
        .collect::<Result<_>>()?;
    let mut r = Requirement::new(terms).with_floor(float(o, "floor")?);
    if let Some(l) = optional(o, "limit") {
        let l = object(l, "limit")?;
        r = r.with_limit(float(l, "trigger")?, float(l, "cap")?);
    }
    Ok(r)
}

fn dates_value(d: &Dates) -> Value {
    match d {
        Dates::Every { months, first } => {
            json!({"kind": "every", "months": months, "first": first})
        }
        Dates::Months(m) => json!({"kind": "months", "months": m}),
    }
}

fn dates_from(o: &Map<String, Value>) -> Result<Dates> {
    Ok(match text(o, "kind")? {
        "every" => Dates::Every {
            months: uint(o, "months")?,
            first: uint(o, "first")?,
        },
        "months" => Dates::Months(
            list(o, "months")?
                .iter()
                .map(|m| to_uint(m, "months"))
                .collect::<Result<_>>()?,
        ),
        other => return Err(unknown("dates", other, &["every", "months"])),
    })
}

fn timing_value(t: &Timing) -> Value {
    match t {
        Timing::Monthly => json!({"kind": "monthly"}),
        Timing::AtCommutation => json!({"kind": "at-commutation"}),
        Timing::At(d) => json!({"kind": "at", "dates": dates_value(d)}),
    }
}

fn timing_from(o: &Map<String, Value>) -> Result<Timing> {
    Ok(match text(o, "kind")? {
        "monthly" => Timing::Monthly,
        "at-commutation" => Timing::AtCommutation,
        "at" => Timing::At(dates_from(child(o, "dates")?)?),
        other => {
            return Err(unknown(
                "release",
                other,
                &["monthly", "at-commutation", "at"],
            ));
        }
    })
}

fn terms_value(t: &CashflowTerms) -> Value {
    let f = &t.premium_flow;
    let o = &t.operating;
    json!({
        "premium": num(t.premium),
        "commutation_month": t.commutation_month,
        "patterns": patterns_value(&t.patterns),
        "requirement": requirement_value(&t.requirement),
        "commutation_requirement": requirement_value(&t.commutation_requirement),
        "premium_flow": {
            "collected_rate": num(f.collected_rate),
            "deduct_commission": f.deduct_commission,
            "lag": f.lag,
            "adjustments": f.adjustments.iter().map(|a| json!({
                "month": a.month,
                "written_rate": num(a.written_rate),
                "less_commission": a.less_commission,
                "base": a.base.name(),
            })).collect::<Vec<_>>(),
        },
        "funding": {
            "dates": dates_value(&t.funding.dates),
            "rule": match t.funding.rule {
                FundingRule::Shortfall => json!({"kind": "shortfall"}),
                FundingRule::ObligationIncrease { premium_offset, reference } => json!({
                    "kind": "obligation-increase",
                    "premium_offset": num(premium_offset),
                    "reference": reference.name(),
                }),
            },
            "source": t.funding.source.name(),
        },
        "collateral_release": timing_value(&t.collateral_release),
        "interest": {
            "annual_yield": num(t.interest.annual_yield),
            "basis": t.interest.basis.name(),
        },
        "operating": {
            "opening_fixed": num(o.opening_fixed),
            "opening_share": num(o.opening_share),
            "expense_rate": num(o.expense_rate),
            "buffer": {
                "months": o.buffer.months,
                "paid": o.buffer.paid,
                "expenses": o.buffer.expenses,
            },
            "release": timing_value(&o.release),
            "fee": o.fee.as_ref().map(|fee| json!({
                "breakpoints": nums(fee.tiers.breakpoints()),
                "slopes": nums(fee.tiers.slopes()),
                "basis": fee.basis.name(),
            })),
        },
    })
}

fn terms_from(o: &Map<String, Value>) -> Result<CashflowTerms> {
    let mut t = CashflowTerms::new(
        float(o, "premium")?,
        uint(o, "commutation_month")?,
        patterns_from(field(o, "patterns")?)?,
        requirement_from(child(o, "requirement")?)?,
    )?;
    t.commutation_requirement = requirement_from(child(o, "commutation_requirement")?)?;
    let f = child(o, "premium_flow")?;
    t.premium_flow = PremiumFlow {
        collected_rate: float(f, "collected_rate")?,
        deduct_commission: boolean(f, "deduct_commission")?,
        lag: uint(f, "lag")?,
        adjustments: list(f, "adjustments")?
            .iter()
            .map(|a| {
                let a = object(a, "adjustments")?;
                Ok(Adjustment {
                    month: uint(a, "month")?,
                    written_rate: float(a, "written_rate")?,
                    less_commission: boolean(a, "less_commission")?,
                    base: option(a, "base", AdjustmentBase::NAMES, AdjustmentBase::from_name)?,
                })
            })
            .collect::<Result<_>>()?,
    };
    let funding = child(o, "funding")?;
    let rule = child(funding, "rule")?;
    t.funding = Funding {
        dates: dates_from(child(funding, "dates")?)?,
        rule: match text(rule, "kind")? {
            "shortfall" => FundingRule::Shortfall,
            "obligation-increase" => FundingRule::ObligationIncrease {
                premium_offset: float(rule, "premium_offset")?,
                reference: option(
                    rule,
                    "reference",
                    ObligationReference::NAMES,
                    ObligationReference::from_name,
                )?,
            },
            other => {
                return Err(unknown(
                    "funding rule",
                    other,
                    &["shortfall", "obligation-increase"],
                ));
            }
        },
        source: option(
            funding,
            "source",
            FundingSource::NAMES,
            FundingSource::from_name,
        )?,
    };
    t.collateral_release = timing_from(child(o, "collateral_release")?)?;
    let i = child(o, "interest")?;
    t.interest = Interest {
        annual_yield: float(i, "annual_yield")?,
        basis: option(i, "basis", InterestBasis::NAMES, InterestBasis::from_name)?,
    };
    let op = child(o, "operating")?;
    let b = child(op, "buffer")?;
    t.operating = Operating {
        opening_fixed: float(op, "opening_fixed")?,
        opening_share: float(op, "opening_share")?,
        expense_rate: float(op, "expense_rate")?,
        buffer: Buffer {
            months: uint(b, "months")?,
            paid: boolean(b, "paid")?,
            expenses: boolean(b, "expenses")?,
        },
        release: timing_from(child(op, "release")?)?,
        fee: optional(op, "fee")
            .map(|fee| -> Result<PerformanceFee> {
                let fee = object(fee, "fee")?;
                Ok(PerformanceFee {
                    tiers: TieredFee::new(floats(fee, "breakpoints")?, floats(fee, "slopes")?)?,
                    basis: option(fee, "basis", FeeBasis::NAMES, FeeBasis::from_name)?,
                })
            })
            .transpose()?,
    };
    // `new` checked only its own arguments under the default rules; the
    // rules set since are checked as `run` checks them.
    t.check()?;
    Ok(t)
}

impl MonthlyPatterns {
    /// The patterns as a versioned JSON document (format
    /// `risk_rs.monthly_patterns`), numbers bit for bit: the object a deal
    /// run's document nests, under `"patterns"`. [`MonthlyPatterns::from_json`]
    /// reads it back to equal patterns.
    ///
    /// The fields are public, so patterns that [`MonthlyPatterns::new`]
    /// would refuse (empty, of unequal lengths, or not finite) can still
    /// be written; their document is then refused on reading with `new`'s
    /// error.
    ///
    /// ```
    /// use prospicio_pricing::cashflow::MonthlyPatterns;
    ///
    /// let p = MonthlyPatterns::new(vec![1.0; 3], vec![0.5, 1.0, 1.0], vec![0.1, 0.4, 0.7]).unwrap();
    /// assert_eq!(MonthlyPatterns::from_json(&p.to_json()).unwrap(), p);
    /// ```
    pub fn to_json(&self) -> String {
        envelope(PATTERNS_FORMAT, "patterns", patterns_value(self))
    }

    /// Reads patterns that [`MonthlyPatterns::to_json`] wrote. Fails on
    /// text that is not such a document, a `format_version` other than 1,
    /// or patterns that [`MonthlyPatterns::new`] refuses, with its error.
    pub fn from_json(text: &str) -> Result<Self> {
        patterns_from(&body(text, PATTERNS_FORMAT, "patterns")?)
    }
}

impl CashflowTerms {
    /// The terms as a versioned JSON document (format
    /// `risk_rs.cashflow_terms`): every field, its requirements, rules and
    /// fee included, numbers bit for bit, which [`CashflowTerms::from_json`]
    /// reads back to equal terms.
    ///
    /// The fields are public, so terms that [`run`](Self::run) would refuse
    /// (an adjustment at commutation, say) can still be written; their
    /// document is then refused on reading with the same error.
    ///
    /// ```
    /// use prospicio_pricing::cashflow::{Base, CashflowTerms, MonthlyPatterns, Requirement, Term};
    ///
    /// let patterns = MonthlyPatterns::new(vec![1.0; 3], vec![0.5, 1.0, 1.0], vec![0.1, 0.4, 0.7]).unwrap();
    /// let mut terms = CashflowTerms::new(
    ///     100.0, 3, patterns, Requirement::new(vec![Term::new(Base::Outstanding, 1.0)]),
    /// ).unwrap();
    /// terms.interest.annual_yield = 0.04;
    /// assert_eq!(CashflowTerms::from_json(&terms.to_json()).unwrap(), terms);
    /// ```
    pub fn to_json(&self) -> String {
        envelope(TERMS_FORMAT, "terms", terms_value(self))
    }

    /// Reads terms that [`CashflowTerms::to_json`] wrote. Fails on text
    /// that is not such a document, a `format_version` other than 1, an
    /// unknown option name, or terms that [`CashflowTerms::new`],
    /// [`TieredFee::new`] or the check of [`CashflowTerms::run`] refuse,
    /// with their error.
    pub fn from_json(text: &str) -> Result<Self> {
        let v = body(text, TERMS_FORMAT, "terms")?;
        terms_from(object(&v, "terms")?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full() -> CashflowTerms {
        let n = 8;
        let ramp = |m: f64| (1..=n).map(|t| (f64::from(t) / m).min(1.0)).collect();
        let patterns = MonthlyPatterns::new(vec![1.0; n as usize], ramp(3.0), ramp(7.0)).unwrap();
        let mut t = CashflowTerms::new(
            100.1,
            6,
            patterns,
            Requirement::new(vec![
                Term::new(Base::UnearnedPremium, 0.3),
                Term::new(Base::Outstanding, 1.0 / 3.0),
                Term::new(Base::UnearnedPremium, 0.1),
            ])
            .with_floor(2.5)
            .with_limit(1.2, 1.5),
        )
        .unwrap();
        t.commutation_requirement = Requirement::new(vec![Term::new(Base::Fixed, 7.0)]);
        t.premium_flow = PremiumFlow {
            collected_rate: 0.9,
            deduct_commission: true,
            lag: 1,
            adjustments: vec![Adjustment {
                month: 4,
                written_rate: 0.3,
                less_commission: true,
                base: AdjustmentBase::ToDate,
            }],
        };
        t.funding = Funding {
            dates: Dates::Months(vec![0, 2, 5]),
            rule: FundingRule::ObligationIncrease {
                premium_offset: 0.7,
                reference: ObligationReference::RunningMax,
            },
            source: FundingSource::OperatingFirst,
        };
        t.collateral_release = Timing::At(Dates::quarterly());
        t.interest = Interest {
            annual_yield: 0.035,
            basis: InterestBasis::Closing,
        };
        t.operating = Operating {
            opening_fixed: 5.0,
            opening_share: 0.1,
            expense_rate: 0.01,
            buffer: Buffer {
                months: 2,
                paid: true,
                expenses: false,
            },
            release: Timing::AtCommutation,
            fee: Some(PerformanceFee {
                tiers: TieredFee::new(vec![0.0, 0.1], vec![0.1, 0.2]).unwrap(),
                basis: FeeBasis::ProfitOverCapital,
            }),
        };
        t
    }

    #[test]
    fn terms_round_trip_with_every_part_and_with_none() {
        let t = full();
        assert_eq!(CashflowTerms::from_json(&t.to_json()).unwrap(), t);
        let plain = CashflowTerms::new(
            50.0,
            2,
            MonthlyPatterns::new(vec![1.0; 2], vec![0.5, 1.0], vec![0.2, 0.9]).unwrap(),
            Requirement::new(vec![]),
        )
        .unwrap();
        assert_eq!(CashflowTerms::from_json(&plain.to_json()).unwrap(), plain);
        // `Monthly` and `At(every month)` release alike but are not equal.
        let mut at = plain.clone();
        at.collateral_release = Timing::At(Dates::monthly());
        assert_eq!(CashflowTerms::from_json(&at.to_json()).unwrap(), at);
        assert_ne!(at, plain);
    }

    #[test]
    fn patterns_round_trip() {
        let p = full().patterns;
        assert_eq!(MonthlyPatterns::from_json(&p.to_json()).unwrap(), p);
        // The object under "patterns" is the one a deal run's document nests.
        let doc: Value = serde_json::from_str(&p.to_json()).unwrap();
        assert_eq!(doc["patterns"], patterns_value(&p));
    }

    #[test]
    fn terms_that_would_not_run_are_refused_with_the_checks_error() {
        let mut late = full();
        late.premium_flow.adjustments[0].month = 6;
        let refused = late.trace(0.5, 0.0).unwrap_err();
        assert_eq!(
            CashflowTerms::from_json(&late.to_json())
                .unwrap_err()
                .to_string(),
            refused.to_string()
        );
    }
}
