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
        assert_eq!(out.get(out.rows - 1, 0), &Value::from("Validation"));
        assert_eq!(out.get(out.rows - 1, 1), &Value::from(verdict));
    }
}
