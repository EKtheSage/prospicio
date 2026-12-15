//! The saved documents of pricing inputs (#1320): payment patterns
//! (`risk_rs.payment_pattern`), monthly patterns
//! (`risk_rs.monthly_patterns`), cash flow terms (`risk_rs.cashflow_terms`)
//! and cat bonds (`risk_rs.cat_bond`).
//!
//! Each round-trips to an equal value with its optional parts set and
//! unset, numbers bit for bit; a document holding a value its constructor
//! refuses is refused with the constructor's own error; and a document of
//! a newer version, of version 0 or of another format is refused.

use prospicio_pricing::book::DealRun;
use prospicio_pricing::cashflow::{
    Adjustment, AdjustmentBase, Base, Buffer, CashflowTerms, Dates, FeeBasis, Funding,
    FundingRule, FundingSource, Interest, InterestBasis, MonthlyPatterns, ObligationReference,
    Operating, PerformanceFee, PremiumFlow, Requirement, Term, Timing,
};
use prospicio_pricing::ils::{CatBond, Tranche, TrancheBasis, Trigger};
use prospicio_pricing::payout::PaymentPattern;
use prospicio_pricing::returns::TieredFee;
use serde_json::Value;

/// `text` with `edit` applied to its parsed JSON.
fn edited(text: &str, edit: impl FnOnce(&mut Value)) -> String {
    let mut doc: Value = serde_json::from_str(text).unwrap();
    edit(&mut doc);
    doc.to_string()
}

fn ramp(n: usize, over: f64) -> Vec<f64> {
    (1..=n).map(|t| (t as f64 / over).min(1.0)).collect()
}

fn patterns() -> MonthlyPatterns {
    MonthlyPatterns::new(vec![1.0; 10], ramp(10, 3.0), ramp(10, 7.0)).unwrap()
}

fn plain_terms() -> CashflowTerms {
    CashflowTerms::new(
        100.0,
        6,
        patterns(),
        Requirement::new(vec![Term::new(Base::Outstanding, 1.0)]),
    )
    .unwrap()
}

/// Terms with every optional part set and no field at its default.
fn full_terms() -> CashflowTerms {
    let mut t = CashflowTerms::new(
        123.45,
        6,
        patterns(),
        Requirement::new(vec![
            Term::new(Base::UnearnedPremium, 0.3),
            Term::new(Base::Reserve, 0.1 + 0.2),
        ])
        .with_floor(1.5)
        .with_limit(1.2, 1.5),
    )
    .unwrap();
    t.commutation_requirement = Requirement::new(vec![Term::new(Base::Outstanding, 1.1)]);
    t.premium_flow = PremiumFlow {
        collected_rate: 0.85,
        deduct_commission: true,
        lag: 2,
        adjustments: vec![
            Adjustment {
                month: 3,
                written_rate: 0.25,
                less_commission: true,
                base: AdjustmentBase::ToDate,
            },
            Adjustment {
                month: 5,
                written_rate: -0.1,
                less_commission: false,
                base: AdjustmentBase::Ultimate,
            },
        ],
    };
    t.funding = Funding {
        dates: Dates::Every {
            months: 2,
            first: 1,
        },
        rule: FundingRule::ObligationIncrease {
            premium_offset: 0.9,
            reference: ObligationReference::RunningMax,
        },
        source: FundingSource::OperatingFirst,
    };
    t.collateral_release = Timing::At(Dates::Months(vec![2, 4]));
    t.interest = Interest {
        annual_yield: 0.04,
        basis: InterestBasis::Opening,
    };
    t.operating = Operating {
        opening_fixed: 10.0,
        opening_share: 0.05,
        expense_rate: 0.015,
        buffer: Buffer {
            months: 3,
            paid: true,
            expenses: true,
        },
        release: Timing::AtCommutation,
        fee: Some(PerformanceFee {
            tiers: TieredFee::new(vec![0.0, 0.15], vec![0.1, 0.2]).unwrap(),
            basis: FeeBasis::ProfitOverPremium,
        }),
    };
    t
}

fn index_bond() -> CatBond {
    CatBond::new(
        Trigger::IndustryIndex {
            weights: vec![0.1, 0.05],
        },
        Tranche {
            attachment: 50.0,
            exhaustion: 150.0,
            basis: TrancheBasis::PerOccurrence,
        },
    )
    .unwrap()
}

fn parametric_bond() -> CatBond {
    CatBond::new(
        Trigger::Parametric {
            weights: vec![2.0, 1.0 / 3.0],
            payout: vec![(30.0, 0.0), (45.0, 0.4), (60.0, 1.0)],
        },
        Tranche {
            attachment: 0.1,
            exhaustion: 1.7,
            basis: TrancheBasis::AnnualAggregate,
        },
    )
    .unwrap()
    .principal(250.0)
    .unwrap()
    .term_years(3)
    .unwrap()
}

#[test]
fn a_payment_pattern_reloads_bit_for_bit() {
    // The shares sum to 0.9999999999999999: divided by that sum again on
    // reading, they would move in the last bit.
    let p = PaymentPattern::new(vec![1.0, 2.0, 3.0, 4.0], vec![0.3, 0.3, 0.3, 0.1]).unwrap();
    let back = PaymentPattern::from_json(&p.to_json()).unwrap();
    assert_eq!(back, p);
    assert_eq!(back.times(), p.times());
    for (a, b) in back.shares().iter().zip(p.shares()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    let dev = PaymentPattern::from_development(&[1.0, 2.0, 3.0], &[4.0, 1.25, 1.0]).unwrap();
    assert_eq!(PaymentPattern::from_json(&dev.to_json()).unwrap(), dev);
}

#[test]
fn monthly_patterns_reload_as_the_deal_run_nests_them() {
    let p = patterns();
    assert_eq!(MonthlyPatterns::from_json(&p.to_json()).unwrap(), p);
    let run = DealRun::new("a", vec![1.0], vec![0.5])
        .unwrap()
        .patterns(p.clone())
        .unwrap();
    let run_doc: Value = serde_json::from_str(&run.to_json()).unwrap();
    let doc: Value = serde_json::from_str(&p.to_json()).unwrap();
    assert_eq!(run_doc["deal"]["patterns"], doc["patterns"]);
    assert_eq!(DealRun::from_json(&run.to_json()).unwrap(), run);
}

#[test]
fn cashflow_terms_reload_with_every_part_and_with_none() {
    for t in [plain_terms(), full_terms()] {
        let back = CashflowTerms::from_json(&t.to_json()).unwrap();
        assert_eq!(back, t);
        assert_eq!(back.to_json(), t.to_json());
        let (a, b) = (back.run(&[0.7, 1.4], &[0.1, 0.2]).unwrap(), t.run(&[0.7, 1.4], &[0.1, 0.2]).unwrap());
        assert_eq!(a.flows(), b.flows());
    }
}

#[test]
fn an_absent_limit_or_fee_reads_from_null_or_a_missing_key() {
    let t = plain_terms();
    let text = t.to_json();
    let doc: Value = serde_json::from_str(&text).unwrap();
    assert!(doc["terms"]["requirement"]["limit"].is_null());
    assert!(doc["terms"]["operating"]["fee"].is_null());
    let missing = edited(&text, |d| {
        d["terms"]["requirement"]
            .as_object_mut()
            .unwrap()
            .remove("limit");
        d["terms"]["operating"].as_object_mut().unwrap().remove("fee");
    });
    assert_eq!(CashflowTerms::from_json(&missing).unwrap(), t);
    // A required key is not optional.
    let no_floor = edited(&text, |d| {
        d["terms"]["requirement"]
            .as_object_mut()
            .unwrap()
            .remove("floor");
    });
    assert!(CashflowTerms::from_json(&no_floor).is_err());
}

#[test]
fn cat_bonds_reload_with_every_trigger() {
    let tranche = Tranche {
        attachment: 0.0,
        exhaustion: 1.0,
        basis: TrancheBasis::PerOccurrence,
    };
    for bond in [
        CatBond::new(Trigger::Indemnity, tranche).unwrap(),
        CatBond::new(Trigger::ModelledLoss, tranche).unwrap(),
        index_bond(),
        parametric_bond(),
    ] {
        assert_eq!(CatBond::from_json(&bond.to_json()).unwrap(), bond);
    }
    // Three years of events of two values each: one term of the parametric
    // bond, three of the index bond.
    let years = vec![
        vec![vec![50.0, 40.0], vec![900.0, 20.0]],
        vec![],
        vec![vec![55.0, 1.0]],
    ];
    for bond in [index_bond(), parametric_bond()] {
        let back = CatBond::from_json(&bond.to_json()).unwrap();
        assert_eq!(back.apply(&years).unwrap(), bond.apply(&years).unwrap());
    }
}

#[test]
fn a_value_the_constructor_refuses_is_refused_with_its_error() {
    let message = |e: prospicio_core::Error| e.to_string();

    let p = PaymentPattern::new(vec![1.0, 2.0], vec![0.5, 0.5]).unwrap();
    let negative = edited(&p.to_json(), |d| d["pattern"]["shares"][0] = (-0.5).into());
    assert_eq!(
        message(PaymentPattern::from_json(&negative).unwrap_err()),
        message(PaymentPattern::new(vec![1.0, 2.0], vec![-0.5, 0.5]).unwrap_err())
    );

    let short = edited(&patterns().to_json(), |d| {
        d["patterns"]["paid"].as_array_mut().unwrap().pop();
    });
    let mut paid = ramp(10, 7.0);
    paid.pop();
    assert_eq!(
        message(MonthlyPatterns::from_json(&short).unwrap_err()),
        message(MonthlyPatterns::new(vec![1.0; 10], ramp(10, 3.0), paid).unwrap_err())
    );

    // A premium of 0, which `CashflowTerms::new` refuses.
    let zero = edited(&plain_terms().to_json(), |d| d["terms"]["premium"] = 0.0.into());
    assert_eq!(
        message(CashflowTerms::from_json(&zero).unwrap_err()),
        message(
            CashflowTerms::new(
                0.0,
                6,
                patterns(),
                Requirement::new(vec![Term::new(Base::Outstanding, 1.0)])
            )
            .unwrap_err()
        )
    );
    // An adjustment at commutation: `new` takes no adjustments, and the
    // check that `run` makes refuses it.
    let mut late = full_terms();
    late.premium_flow.adjustments[1].month = 6;
    assert_eq!(
        message(CashflowTerms::from_json(&late.to_json()).unwrap_err()),
        message(late.run(&[0.5], &[0.0]).unwrap_err())
    );
    // A buffer that runs past the patterns.
    let mut long = full_terms();
    long.operating.buffer.months = 5;
    assert_eq!(
        message(CashflowTerms::from_json(&long.to_json()).unwrap_err()),
        message(long.run(&[0.5], &[0.0]).unwrap_err())
    );
    // A fee's breakpoints out of order, which `TieredFee::new` refuses.
    let unsorted = edited(&full_terms().to_json(), |d| {
        d["terms"]["operating"]["fee"]["breakpoints"] = serde_json::json!([0.15, 0.0]);
    });
    assert_eq!(
        message(CashflowTerms::from_json(&unsorted).unwrap_err()),
        message(TieredFee::new(vec![0.15, 0.0], vec![0.1, 0.2]).unwrap_err())
    );

    let inverted = edited(&index_bond().to_json(), |d| {
        d["bond"]["tranche"]["exhaustion"] = 40.0.into();
    });
    let refused = CatBond::new(
        Trigger::IndustryIndex {
            weights: vec![0.1, 0.05],
        },
        Tranche {
            attachment: 50.0,
            exhaustion: 40.0,
            basis: TrancheBasis::PerOccurrence,
        },
    )
    .unwrap_err();
    assert_eq!(
        message(CatBond::from_json(&inverted).unwrap_err()),
        message(refused)
    );
    let no_principal = edited(&index_bond().to_json(), |d| d["bond"]["principal"] = 0.0.into());
    assert_eq!(
        message(CatBond::from_json(&no_principal).unwrap_err()),
        message(index_bond().principal(0.0).unwrap_err())
    );
}

#[test]
fn newer_older_and_foreign_documents_are_refused() {
    let docs = [
        PaymentPattern::new(vec![1.0], vec![1.0]).unwrap().to_json(),
        patterns().to_json(),
        full_terms().to_json(),
        parametric_bond().to_json(),
    ];
    let read = |text: &str| -> [bool; 4] {
        [
            PaymentPattern::from_json(text).is_ok(),
            MonthlyPatterns::from_json(text).is_ok(),
            CashflowTerms::from_json(text).is_ok(),
            CatBond::from_json(text).is_ok(),
        ]
    };
    for (k, text) in docs.iter().enumerate() {
        // Each reader takes its own format and no other.
        let mut want = [false; 4];
        want[k] = true;
        assert_eq!(read(text), want, "document {k}");
        for version in [Value::from(0), Value::from(2), Value::Null] {
            let other = edited(text, |d| d["format_version"] = version.clone());
            assert_eq!(read(&other), [false; 4], "document {k} at {version}");
        }
        let unversioned = edited(text, |d| {
            d.as_object_mut().unwrap().remove("format_version");
        });
        assert_eq!(read(&unversioned), [false; 4], "document {k} unversioned");
        // The body keys differ, so the `format` tag is tested on its own:
        // the right body under another tag, or under none, is refused.
        let foreign = edited(text, |d| d["format"] = "risk_rs.other".into());
        assert_eq!(read(&foreign), [false; 4], "document {k} foreign");
        let untagged = edited(text, |d| {
            d.as_object_mut().unwrap().remove("format");
        });
        assert_eq!(read(&untagged), [false; 4], "document {k} untagged");
    }
    let newer = edited(&docs[2], |d| d["format_version"] = 2.into());
    let e = CashflowTerms::from_json(&newer).unwrap_err().to_string();
    assert!(e.contains("format_version 2"), "{e}");
}
