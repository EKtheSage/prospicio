//! The last row checks the same probabilities as the worksheet.
use crate::common::{n, t};
use prospicio_xll::{
    call,
    sheet::{Grid, Value},
};

#[test]
fn stats_shows_both_passing_and_failing_checks() {
    for (h, k, verdict) in [
        (0.5, 2048.0, "not unreasonable"),
        (
            4.0,
            512.0,
            "fails SEV_MEAN, SEV_CV, SEV_SKEW, AGG_MEAN, AGG_CV",
        ),
    ] {
        let out = call(
            "pro_cap_agg_stats",
            vec![
                n(50.0),
                Grid::missing(),
                t("gamma_cv"),
                n(10.0),
                n(0.5),
                Grid::missing(),
                Grid::missing(),
                Grid::missing(),
                n(0.95),
                n(h),
                n(k),
            ],
        );
        assert_eq!((out.rows, out.columns), (12, 2));
        assert_eq!(out.get(out.rows - 1, 0), &Value::from("Validation"));
        assert_eq!(out.get(out.rows - 1, 1), &Value::from(verdict));
    }
}

#[test]
fn elt_validation_uses_the_original_layer_amounts_and_keeps_the_spill_order() {
    // The original layer pays 6 and 18. Bucketing to tens first gives
    // 5 and 15, so a check against the bucketed payments would miss it.
    for (step, pass) in [(10.0, false), (1.0, true)] {
        let out = call(
            "pro_cap_elt_agg",
            vec![
                Grid::column(&[0.5, 0.25]),
                Grid::column(&[11.0, 23.0]),
                Grid::missing(),
                Grid::missing(),
                Grid::column(&[100.0, 100.0]),
                n(50.0),
                n(5.0),
                Grid::missing(),
                t("nearest"),
                n(step),
                n(512.0),
            ],
        );
        assert_eq!((out.rows, out.columns), (21, 2), "{:?}", out.as_scalar());
        assert_eq!(out.get(19, 0), &Value::from("Aliasing error"));
        assert_eq!(out.get(20, 0), &Value::from("Validation"));
        let Value::Text(message) = out.get(20, 1) else {
            panic!("expected validation text");
        };
        if pass {
            assert_eq!(message, "not unreasonable");
        } else {
            assert!(message.contains("SEV_MEAN"), "{message}");
        }
    }
}

#[test]
fn stats_checks_layer_payments_before_rounding() {
    // Many values between 2 and 7 collapse to either 0 or 5 on a step of 8.
    let out = call(
        "pro_cap_agg_stats",
        vec![
            n(1.0),
            Grid::missing(),
            t("gamma_cv"),
            n(10.0),
            n(0.5),
            Grid::missing(),
            n(5.0),
            n(2.0),
            Grid::missing(),
            n(8.0),
            n(512.0),
        ],
    );
    assert_eq!((out.rows, out.columns), (16, 2), "{:?}", out.as_scalar());
    assert_eq!(out.get(14, 0), &Value::from("Aliasing error"));
    assert_eq!(out.get(15, 0), &Value::from("Validation"));
    let Value::Text(message) = out.get(15, 1) else {
        panic!("expected validation text");
    };
    assert!(message.contains("SEV_MEAN"), "{message}");
}
