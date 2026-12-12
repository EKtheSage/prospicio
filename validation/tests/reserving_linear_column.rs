//! Derive incurred and recover case without inventing observations.
use prospicio_reserving::{DevelopmentColumn, Error, Grain, Long, Month, Triangle};

fn balances() -> Triangle {
    Triangle::from_long(&Long {
        keys: &[("lob", &["A", "A", "A", "B"])],
        origin: &[2020, 2020, 2021, 2021].map(Month::january),
        development: DevelopmentColumn::Age(&[12, 24, 12, 12]),
        values: &[("paid", &[10.0, 25.0, 5.0, 11.0]),
                  ("case", &[30.0, 0.0, f64::NAN, 3.0])],
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative: true,
    }).unwrap()
}

#[test]
fn incurred_less_paid_recovers_case_where_both_are_observed() {
    let tri = balances();
    let both = tri.with_linear_column("incurred", &[("paid", 1.0), ("case", 1.0)]).unwrap();
    assert_eq!(both.columns(), ["paid", "case", "incurred"]);
    assert_eq!(both.select_columns(&["paid", "case"]).unwrap(), tri);
    assert_eq!(both.get(0, 2, 0, 0), Some(40.0));
    assert_eq!(both.get(0, 2, 0, 1), Some(25.0));
    assert_eq!(both.get(0, 2, 1, 0), None);
    assert_eq!(both.get(1, 2, 1, 0), Some(14.0));
    assert_eq!(both.get(1, 2, 0, 0), None);
    let out = both.with_linear_column("back", &[("incurred", 1.0), ("paid", -1.0)]).unwrap();
    for i in 0..2 {
        for o in 0..2 {
            for d in 0..2 {
                assert_eq!(out.get(i, 3, o, d), tri.get(i, 1, o, d));
            }
        }
    }
}

#[test]
fn incremental_cells_stay_incremental_and_every_term_must_be_observed() {
    let tri = balances().to_incremental();
    let out = tri.with_linear_column("half", &[("paid", 0.5), ("case", 0.0)]).unwrap();
    assert!(!out.is_cumulative());
    assert_eq!(out.get(0, 2, 0, 1), Some(7.5));
    assert_eq!(out.get(0, 2, 1, 0), None);
    assert_eq!(out.valuation(), tri.valuation());
}

#[test]
fn invalid_columns_and_nonfinite_amounts_are_reported() {
    let tri = balances();
    for name in ["paid", "lob"] {
        assert!(tri.with_linear_column(name, &[("case", 1.0)]).is_err());
    }
    assert!(tri.with_linear_column("x", &[]).is_err());
    assert!(tri.with_linear_column("x", &[("missing", 1.0)]).is_err());
    assert!(tri.with_linear_column("x", &[("case", f64::NAN)]).is_err());
    assert!(matches!(tri.with_linear_column("x", &[("paid", f64::MAX)]), Err(Error::NonFinite{..})));
}
