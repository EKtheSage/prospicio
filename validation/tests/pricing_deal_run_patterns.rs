//! `DealRun::patterns` checks the patterns where they are set (#1328), as
//! `MonthlyPatterns::new` does: patterns built as a struct literal with
//! unequal lengths or a value that is not finite are refused, so a run
//! cannot write a document that `DealRun::from_json` refuses. Valid
//! patterns still round trip through the document.

use prospicio_pricing::book::DealRun;
use prospicio_pricing::cashflow::MonthlyPatterns;

fn run() -> DealRun {
    DealRun::new("a", vec![100.0, 120.0], vec![60.0, 90.0]).unwrap()
}

#[test]
fn patterns_of_unequal_lengths_are_refused() {
    let p = MonthlyPatterns {
        written: vec![1.0],
        earned: vec![],
        paid: vec![],
    };
    assert!(run().patterns(p).is_err());
}

#[test]
fn empty_patterns_are_refused() {
    let p = MonthlyPatterns {
        written: vec![],
        earned: vec![],
        paid: vec![],
    };
    assert!(run().patterns(p).is_err());
}

#[test]
fn patterns_holding_a_nan_are_refused() {
    let p = MonthlyPatterns {
        written: vec![1.0, 1.0],
        earned: vec![0.5, f64::NAN],
        paid: vec![0.1, 0.4],
    };
    assert!(run().patterns(p).is_err());
}

#[test]
fn valid_patterns_round_trip_through_the_document() {
    let p = MonthlyPatterns {
        written: vec![1.0, 1.0, 1.0],
        earned: vec![0.4, 0.9, 1.0],
        paid: vec![0.1, 0.35, 0.7],
    };
    let r = run().patterns(p).unwrap();
    let back = DealRun::from_json(&r.to_json()).unwrap();
    assert_eq!(back, r);
}
